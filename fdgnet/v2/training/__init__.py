"""V2 training package exports."""

from fdgnet.v2.training.evaluation import encode_v2_dataset, evaluate_v2_embeddings
from fdgnet.v2.training.experiment_runner import (
    METHOD_DISPATCH,
    aggregate_seed_runs,
    compute_paired_ablation_comparison,
    load_v2_config,
    run_single_v2_experiment,
)
from fdgnet.v2.training.fdar_trainer import (
    evaluate_v2_raw_euclidean,
    train_v2_fdar_dgce,
    train_v2_mse_encoder,
    train_v2_ssl_encoder,
)

__all__ = [
    "encode_v2_dataset",
    "evaluate_v2_embeddings",
    "METHOD_DISPATCH",
    "aggregate_seed_runs",
    "compute_paired_ablation_comparison",
    "load_v2_config",
    "run_single_v2_experiment",
    "evaluate_v2_raw_euclidean",
    "train_v2_fdar_dgce",
    "train_v2_mse_encoder",
    "train_v2_ssl_encoder",
]
