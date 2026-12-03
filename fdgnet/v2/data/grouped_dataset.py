"""Condition-Group structured dataset with 3 independent MC streams (MC-A, MC-B, MC-C) and isolated V2 cache."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from fdgnet.data.preprocessing import DescriptorStandardizer
from fdgnet.oracle.descriptors import compute_batch_oracle_descriptors
from fdgnet.oracle.empirical_w1 import compute_pairwise_w1_matrix
from fdgnet.oracle.path_metric import compute_variable_scales
from fdgnet.utils.config import PROJECT_ROOT, config_hash
from fdgnet.v2.data.input_ablation import apply_input_ablation
from fdgnet.v2.data.preprocessing import V2Standardizer
from fdgnet.v2.oracle.conditional_sampler import sample_batch_conditional_futures
from fdgnet.v2.oracle.history_state_oracle import HistoryStateOracle, OracleSpec
from fdgnet.v2.oracle.oracle_metrics import compute_posterior_diagnostics
from fdgnet.v2.oracle.state_posterior import compute_state_posterior


@dataclass
class V2SplitData:
    """All arrays for a single Condition-Group split (train, validation, or test)."""

    history_raw: np.ndarray  # [N, H, D]
    condition_raw: np.ndarray  # [N, q]
    time_position: np.ndarray  # [N, 1]
    future_observed_raw: np.ndarray  # [N, T, D]
    history_norm: np.ndarray  # [N, H, D]
    condition_norm: np.ndarray  # [N, q]
    future_observed_norm: np.ndarray  # [N, T, D]
    true_state: np.ndarray  # [N] eval-only metadata, NEVER passed to models
    state_posterior: np.ndarray  # [N, 3]
    group_id: np.ndarray  # [N]
    anchor_id: np.ndarray  # [N]
    mc_futures_eval: np.ndarray  # [N, M_eval, T, D] independent MC-B for Local W1 evaluation
    descriptors_raw: Dict[str, np.ndarray]  # from independent MC-C
    descriptors_norm: Dict[str, np.ndarray]
    w1_matrix: np.ndarray  # [N, N] from independent MC-A
    posterior_diagnostics: Dict[str, Any]
    mc_seeds: Dict[str, int]


@dataclass
class V2GroupedBundle:
    """Complete Train/Validation/Test grouped Oracle bundle with full provenance."""

    cache_key: str
    cache_path: Path
    spec: OracleSpec
    metadata: Dict[str, Any]
    w1_scales: np.ndarray
    w1_norm_factor: float
    standardizer: V2Standardizer
    desc_standardizer: DescriptorStandardizer
    train: V2SplitData
    validation: V2SplitData
    test: V2SplitData


class V2TorchDataset(Dataset):
    """PyTorch Dataset yielding ablated observable inputs and Oracle training targets (never true_state)."""

    def __init__(
        self,
        split: V2SplitData,
        ablation: str = "full",
        ablation_seed: int = 42,
    ) -> None:
        h_abl, c_abl = apply_input_ablation(
            split.history_norm,
            split.condition_norm,
            split.group_id,
            ablation=ablation,
            seed=ablation_seed,
        )
        self.ablation = ablation
        self.history_np = h_abl
        self.condition_np = c_abl
        self.history = torch.as_tensor(h_abl, dtype=torch.float32)
        self.condition = torch.as_tensor(c_abl, dtype=torch.float32)
        self.time_position = torch.as_tensor(split.time_position, dtype=torch.float32)
        self.future = torch.as_tensor(split.future_observed_norm, dtype=torch.float32)
        self.descriptors = {
            k: torch.as_tensor(v, dtype=torch.float32) for k, v in split.descriptors_norm.items()
        }
        self.n_samples = self.history.shape[0]

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Explicitly NEVER returns true_state
        return {
            "index": idx,
            "history": self.history[idx],
            "condition": self.condition[idx],
            "time_position": self.time_position[idx],
            "future": self.future[idx],
            "descriptors": {k: v[idx] for k, v in self.descriptors.items()},
        }


def _generate_grouped_raw_split(
    oracle: HistoryStateOracle,
    n_groups: int,
    trajectories_per_state: int,
    group_id_offset: int,
    anchor_id_offset: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Generate n_groups Condition Groups with strictly balanced latent states (3 x trajectories_per_state)."""
    rng = np.random.default_rng(int(seed))
    per_group = oracle.K * trajectories_per_state
    total = n_groups * per_group

    histories = np.zeros((total, oracle.H, oracle.D), dtype=np.float32)
    conditions = np.zeros((total, oracle.q), dtype=np.float32)
    time_pos = np.full((total, 1), oracle.spec.constant_time_position, dtype=np.float32)
    futures_obs = np.zeros((total, oracle.T, oracle.D), dtype=np.float32)
    true_states = np.zeros((total,), dtype=np.int64)
    group_ids = np.zeros((total,), dtype=np.int64)
    anchor_ids = np.arange(anchor_id_offset, anchor_id_offset + total, dtype=np.int64)

    for g in range(n_groups):
        c1 = float(rng.uniform(-1.0, 1.0))
        cond_vec = np.zeros((oracle.q,), dtype=np.float32)
        cond_vec[0] = c1  # Remaining dimensions stay constant 0.0

        # Build 3 * trajectories_per_state balanced anchors and randomly order within group
        g_states = np.repeat(np.arange(oracle.K, dtype=np.int64), trajectories_per_state)
        perm = rng.permutation(per_group)
        g_states = g_states[perm]

        base_idx = g * per_group
        for local_j in range(per_group):
            idx = base_idx + local_j
            s = int(g_states[local_j])
            hist_i = oracle.sample_history(state=s, n_trajectories=1, rng=rng)[0]
            fut_i = oracle.sample_observed_future(hist_i, cond_vec, true_state=s, rng=rng)
            histories[idx] = hist_i
            conditions[idx] = cond_vec
            futures_obs[idx] = fut_i
            true_states[idx] = s
            group_ids[idx] = group_id_offset + g

    # Compute exact Bayesian posterior strictly from observable histories
    posteriors = compute_state_posterior(oracle, histories).astype(np.float32)

    return {
        "history_raw": histories,
        "condition_raw": conditions,
        "time_position": time_pos,
        "future_observed_raw": futures_obs,
        "true_state": true_states,
        "state_posterior": posteriors,
        "group_id": group_ids,
        "anchor_id": anchor_ids,
    }


def build_v2_cache_signature(cfg: Dict[str, Any], spec: OracleSpec, seed: int) -> Dict[str, Any]:
    data_cfg = cfg["data"]
    oracle_cfg = cfg["oracle"]
    return {
        "v2_schema_version": "v2.0",
        "spec": spec.to_dict(),
        "seed": int(seed),
        "train_groups": int(data_cfg["train_groups"]),
        "validation_groups": int(data_cfg["validation_groups"]),
        "test_groups": int(data_cfg["test_groups"]),
        "trajectories_per_state": int(data_cfg.get("trajectories_per_state", 4)),
        "mc_samples_w1": int(oracle_cfg.get("mc_samples_w1", 32)),
        "mc_samples_eval": int(oracle_cfg.get("mc_samples_eval", 64)),
        "mc_samples_descriptor": int(oracle_cfg.get("mc_samples_descriptor", 64)),
        "w1_method": str(oracle_cfg.get("w1_method", "exact_lsa")),
        "random_projections": int(oracle_cfg.get("random_projections", 8)),
        "histogram_bins": int(oracle_cfg.get("histogram_bins", 6)),
    }


def _pack_v2_split(prefix: str, split: V2SplitData, store: Dict[str, np.ndarray]) -> None:
    store[f"{prefix}_history_raw"] = split.history_raw
    store[f"{prefix}_condition_raw"] = split.condition_raw
    store[f"{prefix}_time_position"] = split.time_position
    store[f"{prefix}_future_observed_raw"] = split.future_observed_raw
    store[f"{prefix}_history_norm"] = split.history_norm
    store[f"{prefix}_condition_norm"] = split.condition_norm
    store[f"{prefix}_future_observed_norm"] = split.future_observed_norm
    store[f"{prefix}_true_state"] = split.true_state
    store[f"{prefix}_state_posterior"] = split.state_posterior
    store[f"{prefix}_group_id"] = split.group_id
    store[f"{prefix}_anchor_id"] = split.anchor_id
    store[f"{prefix}_mc_futures_eval"] = split.mc_futures_eval
    store[f"{prefix}_w1_matrix"] = split.w1_matrix
    for k, v in split.descriptors_raw.items():
        store[f"{prefix}_desc_raw_{k}"] = v
    for k, v in split.descriptors_norm.items():
        store[f"{prefix}_desc_norm_{k}"] = v


def _unpack_v2_split(
    prefix: str, npz: Any, post_diag: Dict[str, Any], mc_seeds: Dict[str, int]
) -> V2SplitData:
    keys = ["location", "temporal", "coupling", "tail_mode"]
    return V2SplitData(
        history_raw=npz[f"{prefix}_history_raw"],
        condition_raw=npz[f"{prefix}_condition_raw"],
        time_position=npz[f"{prefix}_time_position"],
        future_observed_raw=npz[f"{prefix}_future_observed_raw"],
        history_norm=npz[f"{prefix}_history_norm"],
        condition_norm=npz[f"{prefix}_condition_norm"],
        future_observed_norm=npz[f"{prefix}_future_observed_norm"],
        true_state=npz[f"{prefix}_true_state"],
        state_posterior=npz[f"{prefix}_state_posterior"],
        group_id=npz[f"{prefix}_group_id"],
        anchor_id=npz[f"{prefix}_anchor_id"],
        mc_futures_eval=npz[f"{prefix}_mc_futures_eval"],
        descriptors_raw={k: npz[f"{prefix}_desc_raw_{k}"] for k in keys},
        descriptors_norm={k: npz[f"{prefix}_desc_norm_{k}"] for k in keys},
        w1_matrix=npz[f"{prefix}_w1_matrix"],
        posterior_diagnostics=post_diag,
        mc_seeds=mc_seeds,
    )


def get_or_build_v2_bundle(
    cfg: Dict[str, Any],
    mechanism: str,
    dependency_mode: str,
    seed: int,
    cache_dir: Optional[Union[str, Path]] = None,
    force_rebuild: bool = False,
) -> V2GroupedBundle:
    """Build or load a V2 Condition-Group Oracle bundle from isolated V2 cache."""
    data_cfg = cfg["data"]
    oracle_cfg = cfg["oracle"]

    spec = OracleSpec(
        mechanism=mechanism,
        dependency_mode=dependency_mode,
        history_length=int(data_cfg.get("history_length", 48)),
        prediction_length=int(data_cfg.get("prediction_length", 24)),
        num_variables=int(data_cfg.get("num_variables", 5)),
        condition_dim=int(data_cfg.get("condition_dim", 4)),
        condition_beta=float(oracle_cfg.get("condition_beta", 0.5)),
        condition_only_phi=float(oracle_cfg.get("condition_only_phi", 0.50)),
        base_phi=float(oracle_cfg.get("base_phi", 0.50)),
        temporal_phis=tuple(oracle_cfg.get("temporal_phis", [0.15, 0.50, 0.82])),
        coupling_rhos=tuple(oracle_cfg.get("coupling_rhos", [-0.18, 0.10, 0.65])),
        heavy_tail_dfs=tuple(oracle_cfg.get("heavy_tail_dfs", [4.5, 8.0, 25.0])),
        multimodal_alphas=tuple(oracle_cfg.get("multimodal_alphas", [0.0, 0.65, 0.85])),
        constant_time_position=float(oracle_cfg.get("constant_time_position", 0.5)),
    )

    sig = build_v2_cache_signature(cfg, spec, seed)
    key = config_hash(sig)

    root = (
        Path(cache_dir)
        if cache_dir is not None
        else PROJECT_ROOT / cfg.get("project", {}).get("cache_dir", "outputs/cache_v2_history_conditioned")
    )
    root.mkdir(parents=True, exist_ok=True)
    npz_path = root / f"v2_{mechanism}_{dependency_mode}_s{seed}_{key}.npz"
    meta_path = root / f"v2_{mechanism}_{dependency_mode}_s{seed}_{key}.meta.json"

    if not force_rebuild and npz_path.exists() and meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            saved_meta = json.load(f)
        if saved_meta.get("signature") == sig:
            with np.load(npz_path, allow_pickle=False) as npz:
                std = V2Standardizer.from_state_dict(
                    {
                        "x_mean": npz["std_x_mean"],
                        "x_std": npz["std_x_std"],
                        "y_mean": npz["std_y_mean"],
                        "y_std": npz["std_y_std"],
                        "c_mean": npz["std_c_mean"],
                        "c_std": npz["std_c_std"],
                    }
                )
                desc_keys = ["location", "temporal", "coupling", "tail_mode"]
                desc_std = DescriptorStandardizer.from_state_dict(
                    {
                        "means": {k: npz[f"desc_mean_{k}"] for k in desc_keys},
                        "stds": {k: npz[f"desc_std_{k}"] for k in desc_keys},
                    }
                )
                return V2GroupedBundle(
                    cache_key=key,
                    cache_path=npz_path,
                    spec=spec,
                    metadata=saved_meta,
                    w1_scales=npz["w1_scales"],
                    w1_norm_factor=float(npz["w1_norm_factor"]),
                    standardizer=std,
                    desc_standardizer=desc_std,
                    train=_unpack_v2_split(
                        "train", npz, saved_meta["posterior_diagnostics"]["train"], saved_meta["mc_seeds"]["train"]
                    ),
                    validation=_unpack_v2_split(
                        "val", npz, saved_meta["posterior_diagnostics"]["validation"], saved_meta["mc_seeds"]["validation"]
                    ),
                    test=_unpack_v2_split(
                        "test", npz, saved_meta["posterior_diagnostics"]["test"], saved_meta["mc_seeds"]["test"]
                    ),
                )

    oracle = HistoryStateOracle(spec)
    g_tr = int(data_cfg["train_groups"])
    g_va = int(data_cfg["validation_groups"])
    g_te = int(data_cfg["test_groups"])
    tps = int(data_cfg.get("trajectories_per_state", 4))
    per_group = oracle.K * tps

    # Strictly disjoint Condition Groups across Train / Validation / Test
    tr_raw = _generate_grouped_raw_split(oracle, g_tr, tps, 0, 0, seed=int(seed) + 100003)
    va_raw = _generate_grouped_raw_split(
        oracle, g_va, tps, g_tr, g_tr * per_group, seed=int(seed) + 200003
    )
    te_raw = _generate_grouped_raw_split(
        oracle, g_te, tps, g_tr + g_va, (g_tr + g_va) * per_group, seed=int(seed) + 300007
    )

    # Fit standardizers STRICTLY on Train split
    std = V2Standardizer().fit(
        tr_raw["history_raw"], tr_raw["condition_raw"], tr_raw["future_observed_raw"]
    )
    w1_scales = compute_variable_scales(tr_raw["future_observed_raw"])
    train_y_mean = tr_raw["future_observed_raw"].mean(axis=(0, 1)).astype(np.float64)

    m_w1 = int(oracle_cfg.get("mc_samples_w1", 32))
    m_eval = int(oracle_cfg.get("mc_samples_eval", 64))
    m_desc = int(oracle_cfg.get("mc_samples_descriptor", 64))
    w1_method = str(oracle_cfg.get("w1_method", "exact_lsa"))
    n_proj = int(oracle_cfg.get("random_projections", 8))
    n_bins = int(oracle_cfg.get("histogram_bins", 6))

    # Build three STRICTLY INDEPENDENT MC streams per split: MC-A (W1), MC-B (Eval), MC-C (Desc)
    def _build_split_mc(
        raw: Dict[str, np.ndarray], split_offset: int
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], Dict[str, int], Dict[str, Any]]:
        seed_a = int(seed) + split_offset + 1_000_000  # MC-A: W1 distance matrix
        seed_b = int(seed) + split_offset + 2_000_000  # MC-B: Independent Local W1 eval
        seed_c = int(seed) + split_offset + 3_000_000  # MC-C: Four Oracle descriptors

        mc_a = sample_batch_conditional_futures(
            oracle,
            raw["history_raw"],
            raw["condition_raw"],
            n_mc=m_w1,
            stream_seed=seed_a,
            posteriors=raw["state_posterior"],
            use_crn_for_condition_only=True,
        )
        mc_b = sample_batch_conditional_futures(
            oracle,
            raw["history_raw"],
            raw["condition_raw"],
            n_mc=m_eval,
            stream_seed=seed_b,
            posteriors=raw["state_posterior"],
            use_crn_for_condition_only=False,  # Independent evaluation draws
        )
        mc_c = sample_batch_conditional_futures(
            oracle,
            raw["history_raw"],
            raw["condition_raw"],
            n_mc=m_desc,
            stream_seed=seed_c,
            posteriors=raw["state_posterior"],
            use_crn_for_condition_only=True,
        )

        w1_mat = compute_pairwise_w1_matrix(mc_a, scales=w1_scales, method=w1_method)
        desc_raw = compute_batch_oracle_descriptors(
            mc_c,
            scales=w1_scales,
            means=train_y_mean,
            num_projections=n_proj,
            histogram_bins=n_bins,
        )
        post_diag = compute_posterior_diagnostics(
            raw["state_posterior"], raw["true_state"], num_states=oracle.K
        )
        mc_seeds = {"mc_a_w1": seed_a, "mc_b_eval": seed_b, "mc_c_descriptor": seed_c}
        return w1_mat, mc_b, desc_raw, mc_seeds, post_diag

    tr_w1, tr_mcb, tr_dr, tr_seeds, tr_pd = _build_split_mc(tr_raw, 10_000_000)
    va_w1, va_mcb, va_dr, va_seeds, va_pd = _build_split_mc(va_raw, 20_000_000)
    te_w1, te_mcb, te_dr, te_seeds, te_pd = _build_split_mc(te_raw, 30_000_000)

    # Analytic W1 sanity check for condition_only mode
    analytic_check = {}
    if dependency_mode == "condition_only":
        ana_te = oracle.analytic_condition_only_w1(te_raw["condition_raw"], scales=w1_scales)
        analytic_check = {
            "test_max_abs_diff_vs_analytic": float(np.max(np.abs(te_w1 - ana_te))),
            "test_mean_abs_diff_vs_analytic": float(np.mean(np.abs(te_w1 - ana_te))),
        }

    # Descriptor normalization strictly on Train split
    desc_std = DescriptorStandardizer().fit(tr_dr)
    tr_dn = desc_std.transform(tr_dr)
    va_dn = desc_std.transform(va_dr)
    te_dn = desc_std.transform(te_dr)

    # Oracle W1 normalization factor strictly from Train non-zero pairs
    triu = np.triu_indices(tr_w1.shape[0], k=1)
    tr_pairs = tr_w1[triu]
    pos_pairs = tr_pairs[tr_pairs > 1e-6]
    w1_norm_factor = float(np.median(pos_pairs)) if pos_pairs.size > 0 else 1.0
    w1_norm_factor = max(w1_norm_factor, 1e-4)

    def _assemble(
        raw: Dict[str, np.ndarray],
        mcb: np.ndarray,
        dr: Dict[str, np.ndarray],
        dn: Dict[str, np.ndarray],
        w1m: np.ndarray,
        pd: Dict[str, Any],
        ms: Dict[str, int],
    ) -> V2SplitData:
        return V2SplitData(
            history_raw=raw["history_raw"],
            condition_raw=raw["condition_raw"],
            time_position=raw["time_position"],
            future_observed_raw=raw["future_observed_raw"],
            history_norm=std.transform_history(raw["history_raw"]),
            condition_norm=std.transform_condition(raw["condition_raw"]),
            future_observed_norm=std.transform_future(raw["future_observed_raw"]),
            true_state=raw["true_state"],
            state_posterior=raw["state_posterior"],
            group_id=raw["group_id"],
            anchor_id=raw["anchor_id"],
            mc_futures_eval=mcb,
            descriptors_raw=dr,
            descriptors_norm=dn,
            w1_matrix=w1m,
            posterior_diagnostics=pd,
            mc_seeds=ms,
        )

    tr_split = _assemble(tr_raw, tr_mcb, tr_dr, tr_dn, tr_w1, tr_pd, tr_seeds)
    va_split = _assemble(va_raw, va_mcb, va_dr, va_dn, va_w1, va_pd, va_seeds)
    te_split = _assemble(te_raw, te_mcb, te_dr, te_dn, te_w1, te_pd, te_seeds)

    metadata = {
        "cache_key": key,
        "signature": sig,
        "descriptor_dims": {k: int(v.shape[1]) for k, v in tr_dr.items()},
        "w1_norm_factor": w1_norm_factor,
        "w1_scales": [float(x) for x in w1_scales],
        "posterior_diagnostics": {
            "train": tr_pd,
            "validation": va_pd,
            "test": te_pd,
        },
        "mc_seeds": {
            "train": tr_seeds,
            "validation": va_seeds,
            "test": te_seeds,
        },
        "condition_only_analytic_check": analytic_check,
    }

    store: Dict[str, np.ndarray] = {
        "w1_scales": w1_scales.astype(np.float32),
        "w1_norm_factor": np.asarray(w1_norm_factor, dtype=np.float32),
        "std_x_mean": std.x_mean,
        "std_x_std": std.x_std,
        "std_y_mean": std.y_mean,
        "std_y_std": std.y_std,
        "std_c_mean": std.c_mean,
        "std_c_std": std.c_std,
    }
    for k in desc_std.means:
        store[f"desc_mean_{k}"] = desc_std.means[k]
        store[f"desc_std_{k}"] = desc_std.stds[k]
    _pack_v2_split("train", tr_split, store)
    _pack_v2_split("val", va_split, store)
    _pack_v2_split("test", te_split, store)

    np.savez_compressed(npz_path, **store)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return V2GroupedBundle(
        cache_key=key,
        cache_path=npz_path,
        spec=spec,
        metadata=metadata,
        w1_scales=w1_scales.astype(np.float32),
        w1_norm_factor=w1_norm_factor,
        standardizer=std,
        desc_standardizer=desc_std,
        train=tr_split,
        validation=va_split,
        test=te_split,
    )
