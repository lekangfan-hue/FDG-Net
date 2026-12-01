"""Generator registry and data utilities for FDG-Net."""

from __future__ import annotations

from typing import Any, Dict, Type

from fdgnet.data.base_generator import BaseOracleGenerator, ContextBatch
from fdgnet.data.dataset import FDGDataset
from fdgnet.data.gaussian_var import GaussianVARGenerator
from fdgnet.data.mixture_var import MixtureVARGenerator
from fdgnet.data.preprocessing import DescriptorStandardizer, TimeSeriesStandardizer
from fdgnet.data.regime_switching_var import RegimeSwitchingVARGenerator
from fdgnet.data.student_var import StudentTVARGenerator
from fdgnet.data.var_garch import VARGARCHGenerator


GENERATOR_REGISTRY: Dict[str, Type[BaseOracleGenerator]] = {
    "gaussian_var": GaussianVARGenerator,
    "student_var": StudentTVARGenerator,
    "mixture_var": MixtureVARGenerator,
    "var_garch": VARGARCHGenerator,
    "regime_switching_var": RegimeSwitchingVARGenerator,
}


def build_generator(cfg: Dict[str, Any]) -> BaseOracleGenerator:
    """Instantiate an Oracle generator from a merged FDG-Net config dictionary."""
    data_cfg = cfg["data"]
    gen_name = data_cfg["generator"]
    if gen_name not in GENERATOR_REGISTRY:
        raise ValueError(
            f"Unknown generator '{gen_name}'. Available: {sorted(GENERATOR_REGISTRY.keys())}"
        )
    gen_cls = GENERATOR_REGISTRY[gen_name]
    gen_params = dict(cfg.get("generator_params", {}))
    return gen_cls(
        history_length=data_cfg["history_length"],
        prediction_length=data_cfg["prediction_length"],
        num_variables=data_cfg["num_variables"],
        condition_dim=data_cfg["condition_dim"],
        burn_in=data_cfg.get("burn_in", 120),
        base_seed=cfg.get("oracle", {}).get("random_seed", 42),
        **gen_params,
    )


__all__ = [
    "BaseOracleGenerator",
    "ContextBatch",
    "FDGDataset",
    "DescriptorStandardizer",
    "TimeSeriesStandardizer",
    "GaussianVARGenerator",
    "StudentTVARGenerator",
    "MixtureVARGenerator",
    "VARGARCHGenerator",
    "RegimeSwitchingVARGenerator",
    "GENERATOR_REGISTRY",
    "build_generator",
]
