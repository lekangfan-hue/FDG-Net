"""Fixed-step DGCE training with separate fit, selection and test evaluation."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from fdgnet.data.preprocessing import DescriptorStandardizer
from fdgnet.losses.fdar_loss import FDARLoss
from fdgnet.losses.token_loss import TokenDescriptorLoss
from fdgnet.models.dgce import DGCE
from fdgnet.oracle.descriptors import compute_batch_oracle_descriptors
from fdgnet.ucogl.losses import UCOGLObjective
from fdgnet.utils.seed import set_seed
from fdgnet.v2.data.preprocessing import V2Standardizer
from fdgnet.v2_2_1.sampling.condition_triplet_sampler import ConditionGroupBatchSampler
from .distances import pair_indices
from .evaluation import within_spearman
from .losses import ORDINAL_METHODS, ordinal_bce, ordinal_targets
from .mc_sampling import draw
from .soft_ordinal import triplet_margins, within_triplets


@dataclass
class Features:
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    groups: np.ndarray


@dataclass
class FitData:
    train: Features
    validation: Features
    descriptors: dict[str, torch.Tensor]
    validation_distance: np.ndarray


def features(anchors, standardizer, device):
    return Features(
        tuple(torch.as_tensor(s, dtype=torch.float32, device=device) for s in (
            standardizer.transform_history(anchors["history_raw"]),
            standardizer.transform_condition(anchors["condition_raw"]),
            anchors["time_position"],
        )), anchors["group_id"],
    )


def prepare_fit(oracle, train, validation, val_distance, scales, device, stream, descriptor_draws):
    std = V2Standardizer().fit(train["history_raw"], train["condition_raw"], train["future_observed_raw"])
    descriptor_cloud = draw(oracle, train, descriptor_draws, *stream, "descriptor_train")
    raw = compute_batch_oracle_descriptors(descriptor_cloud, scales=scales)
    targets = DescriptorStandardizer().fit(raw).transform(raw)
    data = FitData(features(train, std, device), features(validation, std, device),
                   {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in targets.items()},
                   val_distance)
    return data, std


def _encoder(data, cfg):
    h, c, _ = data.train.inputs
    return DGCE(num_variables=h.shape[-1], history_length=h.shape[1], condition_dim=c.shape[-1],
                descriptor_dims={k: v.shape[-1] for k, v in data.descriptors.items()},
                **cfg["model"]).to(h.device)


@torch.no_grad()
def encode(model, data):
    model.eval()
    return model.encode(*data.inputs)["embedding"].detach().cpu().numpy()


def _batch_schedule(groups, training, seed):
    sampler = ConditionGroupBatchSampler(groups, groups_per_batch=training["groups_per_batch"], seed=seed)
    random = np.random.default_rng(seed)
    for _ in range(training["epochs"]):
        batches = []
        for idx in sampler:
            triplets = within_triplets(groups[idx])
            chosen = random.permutation(triplets.shape[1])[:training["triplets_per_batch"]]
            batches.append((idx, triplets[:, chosen]))
        yield batches


def fit(data: FitData, pooled, repeats, *, method, params, cfg, seed, directory: Path, run_key):
    """Train using only train and validation inputs. Restore the best validation epoch."""
    if method not in (*ORDINAL_METHODS, "m1", "m2", "fdar"):
        raise ValueError(f"Unknown treatment {method}")
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "checkpoint.pt"
    training = cfg["training"]
    set_seed(seed)
    model = _encoder(data, cfg)
    device = data.train.inputs[0].device
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if saved["run_key"] != run_key or saved["epochs"] != training["epochs"]:
            raise ValueError(f"Checkpoint provenance mismatch in {directory}")
        model.load_state_dict(saved["model"])
        return model, {k: v for k, v in saved.items() if k != "model"}

    begin = perf_counter()
    tokens = TokenDescriptorLoss().to(device)
    fdar = FDARLoss(ranking_triplets_per_batch=training["triplets_per_batch"]).to(device) if method == "fdar" else None
    hinge = UCOGLObjective(method={"m1": "M1_global_hard", "m2": "M2_within_hard"}[method],
                           triplets_per_batch=training["triplets_per_batch"], normalize_scales=False).to(device) if method in ("m1", "m2") else None
    opt = torch.optim.AdamW(model.parameters(), lr=training["lr"], weight_decay=training["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=training["epochs"], eta_min=training["min_lr"])
    points = torch.as_tensor(pooled, device=device)
    rep = torch.as_tensor(repeats, device=device)
    groups = torch.as_tensor(data.train.groups, device=device)
    scale = max(float(np.median(pooled[pair_indices(data.train.groups)])), 1e-5)
    gaps = triplet_margins(repeats, within_triplets(data.train.groups)).mean(axis=0) if method == "gap" else None
    gap_scale = max(float(np.median(np.abs(gaps))), 1e-6) if gaps is not None else 1.0
    history = []
    best_score = -float("inf")
    for epoch, batches in enumerate(_batch_schedule(data.train.groups, training, seed), 1):
        model.train()
        batch_losses = []
        for indices, triplets in batches:
            idx = torch.as_tensor(indices, device=device)
            out = model.encode(*(t[idx] for t in data.train.inputs))
            target = {k: v[idx] for k, v in data.descriptors.items()}
            batch_points = points[idx[:, None], idx]
            if fdar is not None:
                loss = fdar(out, target, batch_points / scale)["total_loss"]
            elif hinge is not None:
                loss = hinge(out, target, batch_points / scale, groups[idx])["total_loss"]
            else:
                i, j, k = torch.as_tensor(triplets, device=device)
                raw = rep[:, idx[i], idx[k]] - rep[:, idx[i], idx[j]]
                p, weight = ordinal_targets(
                    method, batch_points[i, k] - batch_points[i, j], raw,
                    epsilon=params["epsilon"], gap_scale=gap_scale,
                    gamma=params["gamma"], delta=params["delta"],
                )
                z = out["embedding"]
                logits = ((z[i] - z[k]).norm(dim=-1) - (z[i] - z[j]).norm(dim=-1)) / params["tau"]
                loss = tokens(out["descriptors"], target)[0] + ordinal_bce(logits, p, weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"], error_if_nonfinite=True)
            opt.step()
            batch_losses.append(loss.detach())
        schedule.step()
        score = within_spearman(encode(model, data.validation), data.validation_distance, data.validation.groups)
        history.append({"epoch": epoch, "validation_spearman": score, "loss": torch.stack(batch_losses).mean().item()})
        if score > best_score:
            best_score, best_epoch = score, epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    log = pd.DataFrame(history)
    temp_log = directory / "train_history.tmp"
    log.to_csv(temp_log, index=False)
    temp_log.replace(directory / "train_history.csv")
    run = {"run_key": run_key, "epochs": training["epochs"], "best_epoch": best_epoch,
           "updates": training["epochs"] * len(batches), "validation_spearman": best_score,
           "training_seconds": perf_counter() - begin, "gap_scale_train": gap_scale}
    temporary = directory / "checkpoint.tmp"
    torch.save({**run, "model": best}, temporary)
    temporary.replace(checkpoint)
    model.load_state_dict(best)
    return model, run
