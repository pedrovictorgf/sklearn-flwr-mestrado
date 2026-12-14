"""sklearnexample: aggregation strategies and the registry that selects them."""

from dataclasses import dataclass, field
from typing import Callable

from flwr.serverapp.strategy import FedAvg, FedProx, Strategy


@dataclass(frozen=True)
class StrategySpec:
    """How to build a strategy and which run config keys hold its own parameters."""

    build: Callable[..., Strategy]
    # Constructor argument -> run config key
    params: dict[str, str] = field(default_factory=dict)


STRATEGIES = {
    "fedavg": StrategySpec(FedAvg),
    # On the server FedProx is FedAvg: it only sends `proximal-mu` to the clients,
    # which add the proximal term to their loss (see `train` in task.py)
    "fedprox": StrategySpec(FedProx, {"proximal_mu": "proximal-mu"}),
}


def build_strategy(run_config, **common) -> Strategy:
    """Build the strategy named in the run config.

    `common` are the arguments every strategy takes; the parameters of the strategy
    itself are read from the run config.
    """
    name = run_config["strategy"]
    if name not in STRATEGIES:
        raise ValueError(
            f"Unknown strategy '{name}'. Available strategies: {sorted(STRATEGIES)}"
        )
    spec = STRATEGIES[name]
    params = {argument: run_config[key] for argument, key in spec.params.items()}
    return spec.build(**common, **params)
