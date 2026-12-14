"""sklearnexample: A Flower / PyTorch app."""

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, TensorDataset

# Mapeamento direto e leve dos arquivos por cliente
CLIENT_DATASETS = { 0: "sklearnexample/partitions/client_0.parquet",
                    1: "sklearnexample/partitions/client_1.parquet",
                    2: "sklearnexample/partitions/client_2.parquet",
                    3: "sklearnexample/partitions/client_3.parquet",}

TARGET_COLUMN = "binary"


def get_data_path(node_config) -> str:
    """Return the parquet file of the node.

    In deployment each node sets `data-path` in its node config. In simulation it
    is not set, so the file is looked up by `partition-id` in CLIENT_DATASETS.
    """
    file_path = node_config.get("data-path")
    if file_path is not None:
        return file_path

    partition_id = node_config["partition-id"]
    file_path = CLIENT_DATASETS.get(partition_id)
    if file_path is None: raise ValueError(
        f"O partition_id {partition_id} não possui um dataset associado em CLIENT_DATASETS.")
    return file_path


def limit_threads(node_config) -> None:
    """Use the number of threads the node was given, if any.

    PyTorch starts one thread per core of the host, so clients sharing a machine
    slow each other down unless each one is told how many threads it may use.
    """
    num_threads = node_config.get("num-threads")
    if num_threads:
        torch.set_num_threads(num_threads)


# Where the prepared arrays of each client are cached. With process isolation every
# message runs in a new process, so the cache lives on disk; it is inside the
# container, so it is gone when the deployment of the run is torn down.
CACHE_DIR = Path(os.environ.get("SKLEARNEXAMPLE_CACHE_DIR",
                                Path(tempfile.gettempdir()) / "sklearnexample-cache"))
SPLIT_SEED = 42
# Parquet metadata key set by `preprocess --pca`: the features of such a file are
# already transformed and scaled globally, so the client uses them as they are
PREPARED_METADATA_KEY = b"sklearnexample.prepared"


def split_indices(num_rows: int, rng=None):
    """Row indices of the train (80%) and test (20%) splits of a client's file.

    Fixed seed, so that train, evaluate and the preprocessing (which fits the PCA
    on the train rows only) always see the same split. Pass `rng` to keep using
    the generator afterwards.
    """
    if rng is None:
        rng = np.random.default_rng(SPLIT_SEED)
    indices = rng.permutation(num_rows)
    split = int(0.8 * len(indices))
    return indices[:split], indices[split:]


def load_data(file_path: str, batch_size: int, train_fraction: float = 1.0):
    """Load the data from the given parquet file.

    `train_fraction` keeps that fraction of the train split, stratified by class;
    the test split is always complete. The arrays are prepared once per file and
    fraction and cached in CACHE_DIR, so that the following calls only read them.
    """
    arrays = _load_cached(file_path, train_fraction)
    if arrays is None:
        arrays = _prepare_arrays(file_path, train_fraction)
        _save_cached(file_path, train_fraction, arrays)
    X_train, y_train, X_test, y_test = (torch.from_numpy(a) for a in arrays)

    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    trainloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=batch_size)
    return trainloader, testloader


def _cache_file(file_path: str, train_fraction: float) -> Path:
    """Cache file of a data file, keyed by its path, size, mtime and the fraction."""
    stat = Path(file_path).stat()
    key = f"{Path(file_path).resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{train_fraction}"
    return CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.npz"


def _load_cached(file_path: str, train_fraction: float):
    cache_file = _cache_file(file_path, train_fraction)
    if not cache_file.is_file():
        return None
    with np.load(cache_file) as data:
        return data["X_train"], data["y_train"], data["X_test"], data["y_test"]


def _save_cached(file_path: str, train_fraction: float, arrays) -> None:
    """Write the cache atomically, so that a concurrent reader never sees half a file."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = _cache_file(file_path, train_fraction)
        with tempfile.NamedTemporaryFile(dir=CACHE_DIR, suffix=".npz",
                                         delete=False) as tmp:
            X_train, y_train, X_test, y_test = arrays
            np.savez(tmp, X_train=X_train, y_train=y_train, X_test=X_test,
                     y_test=y_test)
        os.replace(tmp.name, cache_file)
    except OSError as error:  # the cache is an optimization; never fail on it
        print(f"Could not cache the data of {file_path}: {error}")


def _prepare_arrays(file_path: str, train_fraction: float):
    """Split, subsample and scale the data of the parquet file."""
    if not 0 < train_fraction <= 1:
        raise ValueError(f"train-fraction must be in (0, 1], got {train_fraction}")
    parquet_file = pq.ParquetFile(file_path)
    feature_names = [
        name for name in parquet_file.schema_arrow.names if name != TARGET_COLUMN
    ]

    metadata = parquet_file.schema_arrow.metadata or {}
    prepared = PREPARED_METADATA_KEY in metadata

    # Split the on-edge data: 80% train, 20% test. The subsample below continues
    # the same generator, so it picks the same rows in every run.
    rng = np.random.default_rng(SPLIT_SEED)
    train_idx, test_idx = split_indices(parquet_file.metadata.num_rows, rng)

    y = parquet_file.read(columns=[TARGET_COLUMN]).column(0).to_numpy()

    # Each feature is scaled with the statistics of the whole local train split,
    # so the scaling does not depend on the fraction kept for training
    scale_idx = train_idx
    if train_fraction < 1:
        # Stratified: the same fraction of every class, so the class balance of
        # the client is kept
        kept = [
            class_idx[: max(1, round(train_fraction * len(class_idx)))]
            for class_idx in (train_idx[y[train_idx] == label]
                              for label in np.unique(y[train_idx]))
        ]
        train_idx = rng.permutation(np.concatenate(kept))

    y_train = y[train_idx].astype(np.int64)
    y_test = y[test_idx].astype(np.int64)

    # Read, scale and store one feature at a time, so that the only large arrays
    # ever allocated are the final float32 ones. The statistics are computed in
    # float64 because the timestamp features (~1e12) do not fit the precision of
    # float32.
    X_train = np.empty((len(train_idx), len(feature_names)), dtype=np.float32)
    X_test = np.empty((len(test_idx), len(feature_names)), dtype=np.float32)
    for i, name in enumerate(feature_names):
        column = parquet_file.read(columns=[name]).column(0).to_numpy()
        if prepared:
            X_train[:, i] = column[train_idx]
            X_test[:, i] = column[test_idx]
            continue
        column = np.log1p(column)
        scale_column = column[scale_idx]
        mean = scale_column.mean()
        std = scale_column.std()
        if std == 0:
            std = 1.0
        X_train[:, i] = (column[train_idx] - mean) / std
        X_test[:, i] = (column[test_idx] - mean) / std
    parquet_file.close()
    # Arrow keeps freed decode buffers cached in its memory pool
    pa.default_memory_pool().release_unused()
    return X_train, y_train, X_test, y_test


def class_weights(labels: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """Return the weight of each class, the inverse of its frequency in `labels`.

    Same as scikit-learn's class_weight="balanced": n_samples / (n_classes * count).
    A class absent from `labels` gets weight 1, it does not contribute to the loss.
    """
    counts = torch.bincount(labels, minlength=num_classes).double()
    weights = torch.where(counts > 0, len(labels) / (num_classes * counts), 1.0)
    return weights.float()


def train(net, criterion, trainloader, epochs, lr, device, weight_decay=0.0,
          proximal_mu=0.0):
    """Train the model on the training set.

    With `proximal_mu` greater than zero the FedProx proximal term is added to the
    loss: (mu / 2) * ||w - w_t||^2, where w_t are the weights received from the
    server. The loss returned is the one of the criterion alone, so that it stays
    comparable between strategies.
    """
    net.to(device)  # move model to GPU if available
    criterion = criterion.to(device)
    optimizer = torch.optim.SGD(
        net.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay
    )
    # The weights as received from the server, which the proximal term pulls towards
    global_params = [param.detach().clone() for param in net.parameters()]
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for features, labels in trainloader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(net(features), labels)
            running_loss += loss.item()
            if proximal_mu > 0:
                proximal_term = sum(
                    ((param - global_param) ** 2).sum()
                    for param, global_param in zip(net.parameters(), global_params)
                )
                loss = loss + (proximal_mu / 2) * proximal_term
            loss.backward()
            optimizer.step()
    avg_trainloss = running_loss / (epochs * len(trainloader))
    return avg_trainloss


def test(net, criterion, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    net.eval()
    loss = 0.0
    # Confusion matrix counts, where the positive class is the attack (label 1)
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    with torch.no_grad():
        for features, labels in testloader:
            features = features.to(device)
            labels = labels.to(device)
            outputs = net(features)
            loss += criterion(outputs, labels).item()
            predictions = torch.max(outputs.data, 1)[1]
            counts["tp"] += ((predictions == 1) & (labels == 1)).sum().item()
            counts["fp"] += ((predictions == 1) & (labels == 0)).sum().item()
            counts["tn"] += ((predictions == 0) & (labels == 0)).sum().item()
            counts["fn"] += ((predictions == 0) & (labels == 1)).sum().item()
    loss = loss / len(testloader)
    return loss, counts
