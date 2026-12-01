"""YAML configuration loading, recursive merging, and hashing."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into a deep copy of base."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a single YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_config(
    generator: Optional[str] = None,
    model: Optional[str] = None,
    experiment: Optional[str] = None,
    extra_paths: Optional[Iterable[Union[str, Path]]] = None,
    overrides: Optional[Dict[str, Any]] = None,
    config_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Compose configuration from default + generator + model + experiment + overrides."""
    root = Path(config_root) if config_root is not None else PROJECT_ROOT / "configs"
    cfg = load_yaml(root / "default.yaml")

    if generator is not None:
        gen_path = root / "generators" / f"{generator}.yaml"
        if gen_path.exists():
            cfg = merge_configs(cfg, load_yaml(gen_path))
        cfg.setdefault("data", {})["generator"] = generator

    if model is not None:
        model_path = root / "models" / f"{model}.yaml"
        if model_path.exists():
            cfg = merge_configs(cfg, load_yaml(model_path))

    if experiment is not None:
        exp_path = root / "experiments" / f"{experiment}.yaml"
        if exp_path.exists():
            cfg = merge_configs(cfg, load_yaml(exp_path))

    if extra_paths is not None:
        for p in extra_paths:
            cfg = merge_configs(cfg, load_yaml(p))

    if overrides is not None:
        cfg = merge_configs(cfg, overrides)

    # Ensure generator params loaded if experiment/override changed data.generator
    gen_name = cfg.get("data", {}).get("generator")
    if gen_name and "generator_params" not in cfg:
        gen_path = root / "generators" / f"{gen_name}.yaml"
        if gen_path.exists():
            gen_cfg = load_yaml(gen_path)
            cfg = merge_configs({"generator_params": gen_cfg.get("generator_params", {})}, cfg)

    return cfg


def save_config(cfg: Dict[str, Any], path: Union[str, Path]) -> None:
    """Save configuration dictionary to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def config_hash(payload: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-serializable dict."""
    canonical = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
