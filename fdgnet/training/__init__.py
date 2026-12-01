"""Training and evaluation package exports."""

from fdgnet.training.baseline_trainer import (
    evaluate_raw_euclidean,
    train_mse_encoder,
    train_ssl_encoder,
)
from fdgnet.training.checkpoint import load_checkpoint, save_checkpoint, save_json
from fdgnet.training.evaluator import encode_split, evaluate_embeddings, evaluate_model
from fdgnet.training.trainer import build_dgce_from_bundle, resolve_device, train_fdar_dgce

__all__ = [
    "evaluate_raw_euclidean",
    "train_mse_encoder",
    "train_ssl_encoder",
    "load_checkpoint",
    "save_checkpoint",
    "save_json",
    "encode_split",
    "evaluate_embeddings",
    "evaluate_model",
    "build_dgce_from_bundle",
    "resolve_device",
    "train_fdar_dgce",
]
