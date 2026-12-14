"""Prepare dataset CSV files and split them into the parquet partitions of the clients.

Usage:
    python -m sklearnexample.preprocess \\
        --dataset sklearnexample/GenIDS-UNSW15.csv 2 \\
        --dataset sklearnexample/GenIDS-CIC17.csv 2

Each --dataset takes a CSV file and the number of partitions to create from it.
The metadata columns are dropped, the categorical columns and the target are
encoded with a mapping shared by all the datasets, and the partitions are written
as client_<id>.parquet, numbered across all datasets in the order given, together
with a partitions.json describing each of them.

The CSV files are never loaded whole. A first pass reads only the target and the
categorical columns; a second pass streams each file in blocks, prepares each block
and appends its rows to the parquet file of their partition.

PCA of existing partitions (same rows and splits, fewer features):
    python -m sklearnexample.preprocess --pca 25 \\
        --input-dir sklearnexample/partitions-alpha0.1 \\
        --output-dir sklearnexample/partitions-pca25-alpha0.1

The features get log1p and a standardization with the global statistics, and are
projected on the first principal components, whitened. Means, variances and the
covariance are computed over the train split (see task.split_indices) of all
partitions together: the sufficient statistics n, sum(x) and sum(x x^T) that each
client could send in one federated round, so pooling them here gives the same
PCA. The test rows never enter the fit. Each output file is marked in its parquet
metadata, so the clients use its features without scaling them again.
"""

import argparse
import json
import math
import sys
import warnings
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv
import pyarrow.parquet as pq
from pathlib import Path
from datasets import Dataset
from flwr_datasets.partitioner import DirichletPartitioner

from sklearnexample.task import PREPARED_METADATA_KEY, split_indices

TARGET_COLUMN = "binary"

OUTPUT_DIR = Path("sklearnexample/partitions")

METADATA_COLUMNS = {
    "binary",
    "multiclass",
    "date",
    "hours",
    "expiration_id",
    "label",
    "mapped_label",
    "Timestamp",
    "src_ip",
    "src_mac",
    "src_oui",
    "dst_ip",
    "dst_mac",
    "dst_oui",
    "ip_version",
    "vlan_id",
    "tunnel_id",
}
CATEGORICAL_COLUMNS = ["application_name", "application_category_name"]

# Size of the blocks in which the CSV files are streamed. The reader keeps several
# parsed blocks in memory at once, so this is what bounds the memory used.
CSV_BLOCK_SIZE = 4 * 1024 * 1024
# Rows gathered for a partition before they are written as one parquet row group
ROW_GROUP_SIZE = 100_000


def is_numeric(data_type):
    return pa.types.is_integer(data_type) or pa.types.is_floating(data_type)


def as_strings(column):
    """Return the column as strings, with the missing values as "nan"."""
    return pc.fill_null(pc.cast(column, pa.string()), "nan")


def scan_dataset(file_path, target_column):
    """First pass over a dataset CSV: read its header, target and categories.

    The file is streamed in blocks and only the target and the distinct values of
    the categorical columns are kept, so this stays small however large it is.
    """
    schema = pa.csv.open_csv(file_path).schema

    source_target = target_column
    if target_column not in schema.names:
        if "label" not in schema.names:
            raise ValueError(
                f"{file_path}: target column '{target_column}' not found. "
                f"Columns: {schema.names}"
            )
        source_target = "label"

    feature_names = [
        name for name in schema.names
        if name not in METADATA_COLUMNS and name != target_column
    ]
    # Categorical columns that are already numeric were encoded before
    categorical = [
        name for name in CATEGORICAL_COLUMNS
        if name in feature_names and not is_numeric(schema.field(name).type)
    ]
    non_numeric = [
        name for name in feature_names
        if name not in categorical and not is_numeric(schema.field(name).type)
    ]
    if non_numeric:
        raise ValueError(
            f"{file_path}: non-numeric feature columns {non_numeric}. Add them to "
            "METADATA_COLUMNS to drop them or to CATEGORICAL_COLUMNS to encode them."
        )

    reader = pa.csv.open_csv(
        file_path,
        read_options=pa.csv.ReadOptions(block_size=CSV_BLOCK_SIZE),
        convert_options=pa.csv.ConvertOptions(
            include_columns=[source_target] + categorical,
            column_types={name: pa.string() for name in categorical},
            strings_can_be_null=True,
        ),
    )
    target_chunks = []
    categories = {name: set() for name in categorical}
    for batch in reader:
        target_chunks.append(batch[source_target])
        for name in categorical:
            categories[name].update(pc.unique(as_strings(batch[name])).to_pylist())
    return {
        "file_path": file_path,
        "feature_names": feature_names,
        "target": pa.chunked_array(target_chunks),
        "categories": categories,
    }


def encode_shared_categories(scans, columns):
    """Map the values of each categorical column to an index shared by all datasets."""
    mappings = {}
    for column in columns:
        categories = set().union(*(scan["categories"].get(column, ()) for scan in scans))
        if categories:
            mappings[column] = pa.array(sorted(categories), type=pa.string())
    return mappings


def encode_target(scans):
    """Map the target values to integers, with a mapping shared by all datasets.

    A numeric target keeps its values; otherwise the classes are numbered in
    alphabetical order. Sets `target` of each scan to the encoded numpy array and
    returns the classes when they were numbered, or None.
    """
    classes = None
    if all(is_numeric(scan["target"].type) for scan in scans):
        for scan in scans:
            if scan["target"].null_count:
                raise ValueError(f"{scan['file_path']}: missing target values.")
            scan["target"] = scan["target"].to_numpy().astype(np.int64)
    else:
        values = [pc.cast(scan["target"], pa.string()) for scan in scans]
        classes = pa.array(
            sorted(set().union(*(pc.unique(column).drop_null().to_pylist()
                                 for column in values))),
            type=pa.string(),
        )
        for scan, column in zip(scans, values):
            if column.null_count:
                raise ValueError(f"{scan['file_path']}: missing target values.")
            scan["target"] = pc.index_in(column, value_set=classes).to_numpy().astype(np.int64)

    for scan in scans:
        if not np.isin(scan["target"], [0, 1]).all():
            raise ValueError(
                f"{scan['file_path']}: the target must have two classes, encoded as "
                f"0 and 1. Found: {np.unique(scan['target']).tolist()}"
                + (f" for classes {classes.to_pylist()}" if classes is not None else "")
            )
    return classes


def iter_prepared_batches(scan, feature_names, category_mappings, target_column):
    """Second pass over a dataset CSV: yield it prepared, one block at a time.

    Each batch has the features in float64, in the order of `feature_names`
    because the clients take them by position, followed by the target in int64.
    The metadata columns are not even parsed.
    """
    file_path = scan["file_path"]
    column_types = {
        name: pa.string() if name in scan["categories"] else pa.float64()
        for name in feature_names
    }
    reader = pa.csv.open_csv(
        file_path,
        read_options=pa.csv.ReadOptions(block_size=CSV_BLOCK_SIZE),
        convert_options=pa.csv.ConvertOptions(
            include_columns=feature_names,
            column_types=column_types,
            strings_can_be_null=True,
        ),
    )
    offset = 0
    for batch in reader:
        columns = []
        for name in feature_names:
            column = batch[name]
            if name in scan["categories"]:
                column = pc.cast(
                    pc.index_in(as_strings(column), value_set=category_mappings[name]),
                    pa.float64(),
                )
            if not np.isfinite(column.to_numpy(zero_copy_only=False)).all():
                raise ValueError(f"{file_path}: column '{name}' has NaN or infinite values.")
            columns.append(column)
        columns.append(pa.array(scan["target"][offset:offset + len(batch)]))
        offset += len(batch)
        yield pa.table(columns, names=feature_names + [target_column])

    if offset != len(scan["target"]):
        raise ValueError(f"{file_path}: changed while it was being read.")


# Partitioners tried before giving up on the minimum partition size; each one
# already redraws the Dirichlet proportions up to 11 times
MAX_PARTITIONER_ATTEMPTS = 100


def partition_indices(target, num_partitions, alpha, seed, min_partition_size=10):
    """Split the rows by the target with Dirichlet: (row indices of each partition, attempt).

    Every partition gets at least `min_partition_size` rows: the proportions are
    redrawn until that holds, i.e. the split is the Dirichlet one conditioned on
    the minimum size. Flower's partitioner gives up after 11 draws, which is too few
    for 4 partitions at a low alpha, so on failure a new one is tried with seed
    `seed + 1000 * attempt`. When the first draw already meets the minimum, the
    result is the same as Flower's with `seed`.
    """
    if num_partitions == 1:
        return [np.arange(len(target))], 0

    # The partitioner only needs the target, so the features stay out of it
    dataset = Dataset.from_dict({"target": target, "row": np.arange(len(target))})
    for attempt in range(MAX_PARTITIONER_ATTEMPTS):
        partitioner = DirichletPartitioner(num_partitions=num_partitions,
                                           partition_by="target",
                                           alpha=alpha,
                                           min_partition_size=min_partition_size,
                                           seed=seed + 1000 * attempt)
        partitioner.dataset = dataset
        try:
            with warnings.catch_warnings():
                # One warning per rejected draw; the attempt is recorded instead
                warnings.filterwarnings("ignore", message="The specified min_partition_size")
                partitions = [
                    np.asarray(partitioner.load_partition(partition_id)["row"])
                    for partition_id in range(num_partitions)
                ]
        except ValueError as error:
            if "max number of attempts" not in str(error):
                raise
            continue
        return partitions, attempt
    raise ValueError(f"no Dirichlet split with every partition >= {min_partition_size} "
                     f"rows after {MAX_PARTITIONER_ATTEMPTS} partitioners")


# Draws of the per-class split before giving up on the minimum partition size
MAX_CLASS_SPLIT_DRAWS = 100_000


def class_split_sizes(rows_by_class, num_partitions, class_alphas, seed, min_partition_size=10):
    """Rows of each class in each partition: (array partitions x classes, draws used).

    Class c is split among the partitions with proportions drawn from a symmetric
    Dirichlet with concentration `class_alphas[c]`, one draw per class in class
    order, cut as Flower's DirichletPartitioner cuts them. The whole draw is
    repeated until every partition has at least `min_partition_size` rows. Only
    the counts depend on `seed`, so `experiments/main/check_splits.py` can show a
    split without the data.
    """
    rng = np.random.default_rng(seed)
    for draw in range(1, MAX_CLASS_SPLIT_DRAWS + 1):
        sizes = np.zeros((num_partitions, len(rows_by_class)), dtype=np.int64)
        for c, (rows, alpha) in enumerate(zip(rows_by_class, class_alphas)):
            proportions = rng.dirichlet([alpha] * num_partitions)
            cuts = (np.cumsum(proportions) * rows).astype(np.int64)[:-1]
            sizes[:, c] = np.diff(np.concatenate([[0], cuts, [rows]]))
        if sizes.sum(axis=1).min() >= min_partition_size:
            return sizes, draw
    raise ValueError(f"no split with every partition >= {min_partition_size} rows "
                     f"after {MAX_CLASS_SPLIT_DRAWS} draws")


def class_dirichlet_indices(target, num_partitions, class_alphas, seed, min_partition_size=10):
    """Split the rows with one Dirichlet concentration per class: (indices, draws used).

    `class_alphas[c]` is the concentration of class c (classes in sorted order), so
    e.g. benign rows can be spread evenly while the attacks follow the experimental
    alpha. The rows of each class are assigned at random (a separate generator,
    so the counts stay those of `class_split_sizes`), not in file order.
    """
    classes = np.unique(target)
    if len(classes) != len(class_alphas):
        raise ValueError(f"{len(class_alphas)} concentrations for {len(classes)} classes")
    rows_of_class = [np.flatnonzero(target == c) for c in classes]
    sizes, draws = class_split_sizes([len(rows) for rows in rows_of_class], num_partitions,
                                     class_alphas, seed, min_partition_size)
    assign_rng = np.random.default_rng([seed, 1])
    partitions = [[] for _ in range(num_partitions)]
    for c, rows in enumerate(rows_of_class):
        bounds = np.cumsum(sizes[:, c])[:-1]
        for partition, chunk in zip(partitions, np.split(assign_rng.permutation(rows), bounds)):
            partition.append(chunk)
    return [np.sort(np.concatenate(chunks)) for chunks in partitions], draws


def generate_partitions(datasets, output_dir=OUTPUT_DIR, target_column=TARGET_COLUMN,
                        alpha=0.5, seed=42, overwrite=False, shared_seed=False,
                        min_partition_fraction=0.0, benign_alpha=None):
    """Prepare each (csv file, number of partitions) and write the parquet files.

    Dataset i is split with Dirichlet seed `seed + i`, so each organization gets its
    own class split; with the same seed for all of them, at a low alpha every
    organization would get the same pattern (e.g. its first silo with no attacks).
    `shared_seed` uses `seed` for every dataset, as the screening partitions did.
    Each partition gets at least `min_partition_fraction` of its dataset's rows
    (and never fewer than 10, Flower's default); see `partition_indices`.

    With `benign_alpha`, the benign rows (class 0) are split with that concentration
    and the attacks (class 1) with `alpha`, see `class_dirichlet_indices`; without
    it both classes use `alpha` with Flower's partitioner, as in the screening.
    """
    output_dir = Path(output_dir)

    # Scan and check every dataset before touching the output directory
    scans = [scan_dataset(file_path, target_column) for file_path, _ in datasets]
    feature_names = scans[0]["feature_names"]
    for scan in scans[1:]:
        missing = sorted(set(feature_names) - set(scan["feature_names"]))
        extra = sorted(set(scan["feature_names"]) - set(feature_names))
        if missing or extra:
            raise ValueError(
                f"{scan['file_path']}: features differ from the first dataset. "
                f"Missing: {missing}; extra: {extra}"
            )
    category_mappings = encode_shared_categories(scans, CATEGORICAL_COLUMNS)
    target_classes = encode_target(scans)

    existing = sorted(output_dir.glob("client_*.parquet"))
    if existing and not overwrite:
        raise ValueError(
            f"{output_dir} already has {len(existing)} partitions; "
            "use --overwrite to replace them or another --output-dir"
        )
    for file in existing:
        file.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    schema = pa.schema(
        [(name, pa.float64()) for name in feature_names] + [(target_column, pa.int64())]
    )
    manifest = []
    for dataset_index, (scan, (file_path, num_partitions)) in enumerate(zip(scans, datasets)):
        target = scan["target"]
        dataset_seed = seed if shared_seed else seed + dataset_index
        min_partition_size = max(10, math.ceil(min_partition_fraction * len(target)))
        if benign_alpha is None:
            indices_of_partitions, attempt = partition_indices(
                target, num_partitions, alpha, dataset_seed, min_partition_size)
            partition_seed, draws = dataset_seed + 1000 * attempt, None
        elif num_partitions == 1:
            indices_of_partitions, partition_seed, draws = [np.arange(len(target))], dataset_seed, 0
        else:
            indices_of_partitions, draws = class_dirichlet_indices(
                target, num_partitions, [benign_alpha, alpha], dataset_seed, min_partition_size)
            partition_seed = dataset_seed

        # Partition of each row, and one parquet file per partition
        assignment = np.empty(len(target), dtype=np.int32)
        writers = []
        for local_id, indices in enumerate(indices_of_partitions):
            assignment[indices] = local_id
            output_file = output_dir / f"client_{len(manifest)}.parquet"
            writers.append(pq.ParquetWriter(output_file, schema))
            entry = {
                "file": output_file.name,
                "dataset": str(file_path),
                "partition": local_id,
                "seed": partition_seed,
                "draws": draws,
                "min_partition_size": min_partition_size,
                "rows": len(indices),
                "class_counts": {
                    str(value): int(count)
                    for value, count in zip(*np.unique(target[indices], return_counts=True))
                },
            }
            manifest.append(entry)
            print(f"{output_file}: {entry['rows']} rows, classes {entry['class_counts']}")

        # Rows of each partition waiting to be written
        pending = [[] for _ in writers]

        def flush(local_id):
            if pending[local_id]:
                writers[local_id].write_table(pa.concat_tables(pending[local_id]))
                pending[local_id].clear()

        try:
            offset = 0
            for batch in iter_prepared_batches(
                scan, feature_names, category_mappings, target_column
            ):
                batch_assignment = assignment[offset:offset + len(batch)]
                offset += len(batch)
                for local_id in range(num_partitions):
                    rows = batch.filter(pa.array(batch_assignment == local_id))
                    if len(rows):
                        pending[local_id].append(rows)
                    if sum(len(table) for table in pending[local_id]) >= ROW_GROUP_SIZE:
                        flush(local_id)
            for local_id in range(num_partitions):
                flush(local_id)
        finally:
            for writer in writers:
                writer.close()
        scan["target"] = None

    (output_dir / "partitions.json").write_text(json.dumps({
        "target_column": target_column,
        "target_classes": target_classes.to_pylist() if target_classes is not None else None,
        "categories": {name: values.to_pylist() for name, values in category_mappings.items()},
        "alpha": alpha,
        "seed": seed,
        "seed_per_dataset": not shared_seed,
        "min_partition_fraction": min_partition_fraction,
        "benign_alpha": benign_alpha,
        "features": feature_names,
        "partitions": manifest,
    }, indent=2))


# Rows read at a time when computing and applying the PCA
PCA_BATCH_ROWS = 500_000


def _iter_log_features(parquet_file, feature_names, target_column):
    """Yield (first row, log1p features in float64, target) of each block."""
    offset = 0
    for batch in parquet_file.iter_batches(batch_size=PCA_BATCH_ROWS,
                                           columns=feature_names + [target_column]):
        features = np.column_stack([
            batch.column(name).to_numpy() for name in feature_names
        ]).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            features = np.log1p(features)
        if not np.isfinite(features).all():
            raise ValueError(f"{parquet_file}: features below -1, log1p is not finite")
        yield offset, features, batch.column(target_column).to_numpy()
        offset += len(batch)


def _train_mask(num_rows):
    mask = np.zeros(num_rows, dtype=bool)
    mask[split_indices(num_rows)[0]] = True
    return mask


def fit_pca(files, feature_names, target_column, n_components):
    """Global mean, std and whitened principal components of the train rows.

    Two passes: the mean first, then the centered cross products, so that features
    with a large mean and a small spread (log of timestamps) lose no precision.
    """
    count = 0
    total = np.zeros(len(feature_names))
    for file in files:
        parquet_file = pq.ParquetFile(file)
        mask = _train_mask(parquet_file.metadata.num_rows)
        for offset, features, _ in _iter_log_features(parquet_file, feature_names,
                                                      target_column):
            train = features[mask[offset:offset + len(features)]]
            count += len(train)
            total += train.sum(axis=0)
    mean = total / count

    cross = np.zeros((len(feature_names), len(feature_names)))
    for file in files:
        parquet_file = pq.ParquetFile(file)
        mask = _train_mask(parquet_file.metadata.num_rows)
        for offset, features, _ in _iter_log_features(parquet_file, feature_names,
                                                      target_column):
            centered = features[mask[offset:offset + len(features)]] - mean
            cross += centered.T @ centered
    covariance = cross / count
    std = np.sqrt(np.diag(covariance))
    std[std == 0] = 1.0  # constant feature: it stays 0 after centering
    correlation = covariance / np.outer(std, std)

    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    components = eigenvectors[:, :n_components]
    # The sign of an eigenvector is arbitrary: fix it, largest loading positive
    signs = np.sign(components[np.abs(components).argmax(axis=0),
                               np.arange(n_components)])
    components = components * signs
    if eigenvalues[n_components - 1] <= 0:
        raise ValueError(f"only {np.sum(eigenvalues > 0)} components have variance")
    return {
        "rows": count,
        "mean": mean,
        "std": std,
        "eigenvalues": eigenvalues,
        "components": components,
        "explained_variance_ratio": eigenvalues / eigenvalues.sum(),
    }


def project_partitions(input_dir, output_dir, n_components, overwrite=False):
    """Write the partitions of `input_dir` projected on their first PCA components."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    manifest = json.loads((input_dir / "partitions.json").read_text())
    target_column = manifest["target_column"]
    feature_names = manifest["features"]
    files = [input_dir / entry["file"] for entry in manifest["partitions"]]
    if not 0 < n_components <= len(feature_names):
        raise ValueError(f"--pca must be between 1 and {len(feature_names)}")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("--output-dir must differ from --input-dir")
    existing = sorted(output_dir.glob("client_*.parquet"))
    if existing and not overwrite:
        raise ValueError(
            f"{output_dir} already has {len(existing)} partitions; "
            "use --overwrite to replace them or another --output-dir"
        )

    pca = fit_pca(files, feature_names, target_column, n_components)
    # z = ((x - mean) / std) @ components / sqrt(eigenvalue): unit variance each
    projection = (pca["components"] / pca["std"][:, None]
                  / np.sqrt(pca["eigenvalues"][:n_components]))
    kept = pca["explained_variance_ratio"][:n_components].sum()
    print(f"PCA fitted on {pca['rows']} train rows: {n_components} components "
          f"explain {kept:.1%} of the variance")

    for file in existing:
        file.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)
    pc_names = [f"pc{i + 1:02d}" for i in range(n_components)]
    schema = pa.schema(
        [(name, pa.float32()) for name in pc_names] + [(target_column, pa.int64())],
        metadata={PREPARED_METADATA_KEY: b"pca"},
    )
    for file in files:
        parquet_file = pq.ParquetFile(file)
        with pq.ParquetWriter(output_dir / file.name, schema) as writer:
            for _, features, target in _iter_log_features(parquet_file, feature_names,
                                                          target_column):
                projected = ((features - pca["mean"]) @ projection).astype(np.float32)
                writer.write_table(pa.table(
                    [pa.array(projected[:, i]) for i in range(n_components)]
                    + [pa.array(target)],
                    schema=schema,
                ))
        print(f"{output_dir / file.name}: {parquet_file.metadata.num_rows} rows")

    np.savez(output_dir / "pca.npz", mean=pca["mean"], std=pca["std"],
             eigenvalues=pca["eigenvalues"], components=pca["components"],
             feature_names=np.array(feature_names))
    (output_dir / "partitions.json").write_text(json.dumps({
        **manifest,
        "features": pc_names,
        "pca": {
            "source": str(input_dir),
            "source_features": feature_names,
            "components": n_components,
            "whiten": True,
            "transform": "log1p, global standardization, PCA (whitened)",
            "fitted_on": "train split (task.split_indices) of every partition",
            "train_rows": pca["rows"],
            "explained_variance_ratio": pca["explained_variance_ratio"][:n_components].tolist(),
            "explained_variance_total": float(kept),
            "parameters": "pca.npz",
        },
    }, indent=2))


# for col in df.columns:
#     if col == "binary" or col == "multiclass":
#         continue
#     df[col] = pd.to_numeric(df[col], errors='coerce')


# print("DTypes finais:\n", df.dtypes.value_counts())

# y = df['binary'].astype(str)  # string para o label encoder
# X = df.drop(columns=['binary'])

# numeric_cols     = X.select_dtypes(include=[np.number]).columns.tolist()
# categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
#
# print(f"{len(numeric_cols)} colunas numéricas e {len(categorical_cols)} colunas categóricas")

# features, targets, target_mapping = prepare_datasets(datasets, TARGET_COLUMN)

# df = prepare_datasets(datasets, TARGET_COLUMN)

# pd.concat


def main():
    parser = argparse.ArgumentParser(
        description="Split dataset CSV files into the parquet partitions of the clients."
    )
    parser.add_argument("--dataset", nargs=2, action="append",
                        metavar=("CSV", "PARTITIONS"),
                        help="CSV file and number of partitions to create from it "
                             "(repeat for each dataset)")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, type=Path)
    parser.add_argument("--target", default=TARGET_COLUMN,
                        help="name of the 0/1 target column")
    parser.add_argument("--alpha", default=0.5, type=float,
                        help="Dirichlet concentration; lower is more non-IID")
    parser.add_argument("--seed", default=42, type=int,
                        help="Dirichlet seed of the first dataset; dataset i uses seed + i")
    parser.add_argument("--shared-seed", action="store_true",
                        help="use --seed for every dataset (how the screening "
                             "partitions were made)")
    parser.add_argument("--benign-alpha", type=float,
                        help="Dirichlet concentration of the benign rows (class 0); "
                             "--alpha is then used for the attacks only. Without it "
                             "both classes use --alpha (Flower's partitioner)")
    parser.add_argument("--min-partition-fraction", default=0.0, type=float,
                        help="every partition gets at least this fraction of its "
                             "dataset's rows (Dirichlet redrawn until it holds)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the partitions already in the output directory")
    parser.add_argument("--pca", type=int, metavar="COMPONENTS",
                        help="instead of reading CSVs, project the partitions of "
                             "--input-dir on this many principal components")
    parser.add_argument("--input-dir", type=Path,
                        help="partitions to project, with --pca")
    args = parser.parse_args()

    if args.pca is not None:
        if args.dataset or args.input_dir is None:
            parser.error("--pca takes --input-dir and no --dataset")
        if args.output_dir == OUTPUT_DIR:
            parser.error("--pca needs an explicit --output-dir")
        try:
            project_partitions(args.input_dir, args.output_dir, args.pca, args.overwrite)
        except (ValueError, OSError, pa.ArrowInvalid) as error:
            sys.exit(f"error: {error}")
        return
    if not args.dataset:
        parser.error("--dataset is required (or --pca with --input-dir)")

    datasets = []
    for file_path, num_partitions in args.dataset:
        if not Path(file_path).is_file():
            parser.error(f"dataset not found: {file_path}")
        if not num_partitions.isdigit() or int(num_partitions) < 1:
            parser.error(f"invalid number of partitions for {file_path}: {num_partitions}")
        datasets.append((file_path, int(num_partitions)))

    try:
        generate_partitions(datasets, args.output_dir, args.target, args.alpha,
                            args.seed, args.overwrite, args.shared_seed,
                            args.min_partition_fraction, args.benign_alpha)
    except (ValueError, pa.ArrowInvalid) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
