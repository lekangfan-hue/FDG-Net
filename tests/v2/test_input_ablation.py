"""V2 Test 5: Exact behavior of all six controlled input ablations."""

from __future__ import annotations

import numpy as np

from fdgnet.v2.data import VALID_INPUT_ABLATIONS, apply_input_ablation


def _make_dummy_grouped_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    n_groups = 4
    per_g = 12
    n = n_groups * per_g
    # Create autocorrelated histories so Time-shuffle clearly reduces lag-1 ACF
    h = np.zeros((n, 48, 5), dtype=np.float32)
    h[:, 0, :] = rng.standard_normal((n, 5))
    for t in range(1, 48):
        h[:, t, :] = 0.85 * h[:, t - 1, :] + np.sqrt(1.0 - 0.85**2) * rng.standard_normal((n, 5))

    c = np.zeros((n, 4), dtype=np.float32)
    gids = np.repeat(np.arange(n_groups, dtype=np.int64), per_g)
    for g in range(n_groups):
        c[gids == g, 0] = float(g - 1.5)
    return h, c, gids


def test_all_six_input_ablations() -> None:
    h, c, gids = _make_dummy_grouped_inputs()

    # 1. full
    hf, cf = apply_input_ablation(h, c, gids, "full", seed=42)
    np.testing.assert_allclose(hf, h)
    np.testing.assert_allclose(cf, c)

    # 2. drop_condition (History-only input)
    hd, cd = apply_input_ablation(h, c, gids, "drop_condition", seed=42)
    np.testing.assert_allclose(hd, h)
    np.testing.assert_allclose(cd, 0.0)

    # 3. drop_history (Condition-only input)
    hz, cz = apply_input_ablation(h, c, gids, "drop_history", seed=42)
    np.testing.assert_allclose(hz, 0.0)
    np.testing.assert_allclose(cz, c)

    # 4. shuffle_history: strictly within-group derangement; C unchanged
    hsh, csh = apply_input_ablation(h, c, gids, "shuffle_history", seed=42)
    np.testing.assert_allclose(csh, c)
    for g in np.unique(gids):
        idx = np.where(gids == g)[0]
        # No anchor keeps its original history
        for i in idx:
            assert not np.allclose(hsh[i], h[i])
        # Group multiset of histories is preserved (never shuffled across groups)
        orig_set = sorted(float(x.sum()) for x in h[idx])
        shuf_set = sorted(float(x.sum()) for x in hsh[idx])
        np.testing.assert_allclose(orig_set, shuf_set, atol=1e-4)

    # 5. shuffle_condition: group-level derangement; all anchors in group share new C; H unchanged
    hsc, csc = apply_input_ablation(h, c, gids, "shuffle_condition", seed=42)
    np.testing.assert_allclose(hsc, h)
    for g in np.unique(gids):
        idx = np.where(gids == g)[0]
        np.testing.assert_allclose(csc[idx], np.broadcast_to(csc[idx[0]], csc[idx].shape))
        assert not np.allclose(csc[idx[0]], c[idx[0]])

    # 6. shuffle_time: preserves per-sequence marginal stats & cross-var corr, destroys lag-1 ACF
    hst, cst = apply_input_ablation(h, c, gids, "shuffle_time", seed=42)
    np.testing.assert_allclose(cst, c)
    np.testing.assert_allclose(hst.mean(axis=1), h.mean(axis=1), atol=1e-5)
    np.testing.assert_allclose(hst.std(axis=1), h.std(axis=1), atol=1e-5)
    ac_orig = np.corrcoef(h[:, :-1, 0].ravel(), h[:, 1:, 0].ravel())[0, 1]
    ac_shuf = np.corrcoef(hst[:, :-1, 0].ravel(), hst[:, 1:, 0].ravel())[0, 1]
    assert ac_orig > 0.70 and abs(ac_shuf) < 0.15

    # Determinism check across all 6 ablations
    for ab in VALID_INPUT_ABLATIONS:
        h_a, c_a = apply_input_ablation(h, c, gids, ab, seed=99)
        h_b, c_b = apply_input_ablation(h, c, gids, ab, seed=99)
        np.testing.assert_allclose(h_a, h_b)
        np.testing.assert_allclose(c_a, c_b)
