"""Phase C: Condition-aware triplet samplers (M1 Global, M2 Within-Condition, M3 Cross-Condition) & Group BatchSampler."""

from __future__ import annotations

from typing import Iterator, List, Tuple

import numpy as np
import torch
from torch.utils.data import Sampler


class ConditionGroupBatchSampler(Sampler[List[int]]):
    """Packs `groups_per_batch` complete Condition Groups into each mini-batch.

    Guarantees abundant within-condition (C_i=C_j=C_k) AND cross-condition (C_i=C_j!=C_k) triplets
    in every batch so M1-M5 operate on identical batches and compute budgets.
    """

    def __init__(
        self,
        group_ids: np.ndarray,
        groups_per_batch: int = 4,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.group_ids = np.asarray(group_ids, dtype=np.int64)
        self.groups_per_batch = max(int(groups_per_batch), 2)
        self.shuffle = bool(shuffle)
        self.base_seed = int(seed)
        self._epoch = 0

        self.group_to_indices: dict[int, np.ndarray] = {}
        for g in sorted(np.unique(self.group_ids).tolist()):
            self.group_to_indices[int(g)] = np.where(self.group_ids == g)[0]
        self.unique_groups = list(self.group_to_indices.keys())

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.base_seed + 1009 * self._epoch)
        self._epoch += 1
        groups = list(self.unique_groups)
        if self.shuffle:
            rng.shuffle(groups)
        for s in range(0, len(groups), self.groups_per_batch):
            chunk = groups[s : s + self.groups_per_batch]
            batch_idx: List[int] = []
            for g in chunk:
                idxs = self.group_to_indices[g].copy()
                if self.shuffle:
                    rng.shuffle(idxs)
                batch_idx.extend(idxs.tolist())
            yield batch_idx

    def __len__(self) -> int:
        return int(np.ceil(len(self.unique_groups) / float(self.groups_per_batch)))


def sample_global_triplets(
    batch_size: int,
    n_triplets: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """M1: Unconstrained global triplets (i, j, k) with pairwise distinct indices."""
    if batch_size < 3:
        e = torch.empty(0, dtype=torch.long, device=device)
        return e, e, e
    n_draw = max(int(n_triplets) * 3, 128)
    i = torch.randint(0, batch_size, (n_draw,), device=device)
    j = torch.randint(0, batch_size, (n_draw,), device=device)
    k = torch.randint(0, batch_size, (n_draw,), device=device)
    valid = (i != j) & (i != k) & (j != k)
    return i[valid][:n_triplets], j[valid][:n_triplets], k[valid][:n_triplets]


def sample_within_condition_triplets(
    group_ids: torch.Tensor,
    n_triplets: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """M2 / M5: Strictly within-condition triplets satisfying C_i == C_j == C_k with distinct (i, j, k)."""
    device = group_ids.device
    unique_g = torch.unique(group_ids)
    valid_groups = []
    for g in unique_g:
        idx = torch.where(group_ids == g)[0]
        if idx.numel() >= 3:
            valid_groups.append(idx)

    if not valid_groups:
        e = torch.empty(0, dtype=torch.long, device=device)
        return e, e, e

    # Distribute triplet budget evenly across all valid condition groups in the batch
    per_g = max(1, int(np.ceil(int(n_triplets) / float(len(valid_groups)))))
    is_list, js_list, ks_list = [], [], []
    for idx in valid_groups:
        m = int(idx.numel())
        n_draw = max(per_g * 4, 32)
        li = torch.randint(0, m, (n_draw,), device=device)
        lj = torch.randint(0, m, (n_draw,), device=device)
        lk = torch.randint(0, m, (n_draw,), device=device)
        ok = (li != lj) & (li != lk) & (lj != lk)
        is_list.append(idx[li[ok][:per_g]])
        js_list.append(idx[lj[ok][:per_g]])
        ks_list.append(idx[lk[ok][:per_g]])

    i_all = torch.cat(is_list)[:n_triplets]
    j_all = torch.cat(js_list)[:n_triplets]
    k_all = torch.cat(ks_list)[:n_triplets]
    return i_all, j_all, k_all


def sample_cross_condition_triplets(
    group_ids: torch.Tensor,
    n_triplets: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """M3 / M4: Strictly cross-condition triplets satisfying C_i == C_j != C_k with i != j."""
    device = group_ids.device
    unique_g = torch.unique(group_ids)
    if unique_g.numel() < 2:
        e = torch.empty(0, dtype=torch.long, device=device)
        return e, e, e

    valid_pairs = []
    for g in unique_g:
        same = torch.where(group_ids == g)[0]
        diff = torch.where(group_ids != g)[0]
        if same.numel() >= 2 and diff.numel() >= 1:
            valid_pairs.append((same, diff))

    if not valid_pairs:
        e = torch.empty(0, dtype=torch.long, device=device)
        return e, e, e

    per_g = max(1, int(np.ceil(int(n_triplets) / float(len(valid_pairs)))))
    is_list, js_list, ks_list = [], [], []
    for same, diff in valid_pairs:
        ms, md = int(same.numel()), int(diff.numel())
        n_draw = max(per_g * 3, 24)
        li = torch.randint(0, ms, (n_draw,), device=device)
        lj = torch.randint(0, ms, (n_draw,), device=device)
        ok = li != lj
        li, lj = li[ok][:per_g], lj[ok][:per_g]
        lk = torch.randint(0, md, (li.numel(),), device=device)
        is_list.append(same[li])
        js_list.append(same[lj])
        ks_list.append(diff[lk])

    return (
        torch.cat(is_list)[:n_triplets],
        torch.cat(js_list)[:n_triplets],
        torch.cat(ks_list)[:n_triplets],
    )
