"""V2 Test 4: Condition-Group dataset structure, balance, constant u/unused C, and disjoint group splits."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2.data import get_or_build_v2_bundle
from fdgnet.v2.training import load_v2_config


def test_grouped_dataset_balance_and_structure(tmp_path: Path) -> None:
    cfg = load_v2_config(PROJECT_ROOT / "configs/v2/smoke_test.yaml")
    bundle = get_or_build_v2_bundle(
        cfg, mechanism="temporal", dependency_mode="joint", seed=42, cache_dir=tmp_path
    )

    assert len(bundle.train.group_id) == 3 * 12
    assert len(bundle.validation.group_id) == 2 * 12
    assert len(bundle.test.group_id) == 2 * 12

    # Disjoint group_ids across splits
    g_tr = set(bundle.train.group_id.tolist())
    g_va = set(bundle.validation.group_id.tolist())
    g_te = set(bundle.test.group_id.tolist())
    assert g_tr.isdisjoint(g_va)
    assert g_tr.isdisjoint(g_te)
    assert g_va.isdisjoint(g_te)

    for split in (bundle.train, bundle.validation, bundle.test):
        # Time position is strictly constant 0.5
        np.testing.assert_allclose(split.time_position, 0.5, atol=1e-6)
        # Unused condition dimensions C_2..C_q are strictly constant 0.0
        np.testing.assert_allclose(split.condition_raw[:, 1:], 0.0, atol=1e-6)
        np.testing.assert_allclose(split.condition_norm[:, 1:], 0.0, atol=1e-6)

        # Within every Condition Group: 12 anchors, identical C, 4 anchors per state (0, 1, 2)
        for g in np.unique(split.group_id):
            idx = np.where(split.group_id == g)[0]
            assert len(idx) == 12
            conds = split.condition_raw[idx]
            np.testing.assert_allclose(conds, np.broadcast_to(conds[0], conds.shape), atol=1e-6)
            states = split.true_state[idx]
            counts = [int(np.sum(states == k)) for k in range(3)]
            assert counts == [4, 4, 4]
