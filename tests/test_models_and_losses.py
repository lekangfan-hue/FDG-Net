"""Tests 12-14 & bonus: DGCE shapes, four independent token heads, FDAR loss backward, and baselines."""

from __future__ import annotations

import torch

from fdgnet.losses import FDARLoss
from fdgnet.models import DGCE, MSEEncoder, SSLEncoder, augment_time_series, nt_xent_loss


def _dummy_descriptor_dims() -> dict[str, int]:
    return {"location": 35, "temporal": 60, "coupling": 50, "tail_mode": 130}


def test_dgce_output_shapes_and_finite() -> None:
    """Test 12: DGCE produces [B, 4, hidden_dim] tokens, L2-normalized embeddings, and finite outputs."""
    B, H, D, q = 8, 48, 5, 4
    d_dims = _dummy_descriptor_dims()
    model = DGCE(
        num_variables=D,
        history_length=H,
        condition_dim=q,
        descriptor_dims=d_dims,
        hidden_dim=64,
        num_heads=4,
    )
    x = torch.randn(B, H, D)
    c = torch.randn(B, q)
    u = torch.rand(B, 1)

    out = model.encode(x, c, u)
    assert out["tokens"].shape == (B, 4, 64)
    assert out["embedding"].shape == (B, 4 * 64)
    assert torch.isfinite(out["tokens"]).all()
    assert torch.isfinite(out["embedding"]).all()
    norms = torch.norm(out["embedding"], dim=-1)
    assert torch.allclose(norms, torch.ones(B), atol=1e-4)


def test_dgce_four_token_independent_heads() -> None:
    """Test 13: Four Distribution Tokens have independent prediction heads with distinct gradients."""
    B, H, D, q = 6, 48, 5, 4
    d_dims = _dummy_descriptor_dims()
    model = DGCE(
        num_variables=D,
        history_length=H,
        condition_dim=q,
        descriptor_dims=d_dims,
        hidden_dim=64,
    )
    x = torch.randn(B, H, D)
    c = torch.randn(B, q)
    u = torch.rand(B, 1)

    out = model.encode(x, c, u)
    assert set(out["descriptors"].keys()) == {"location", "temporal", "coupling", "tail_mode"}
    for name, expected_dim in d_dims.items():
        assert out["descriptors"][name].shape == (B, expected_dim)

    # Backprop ONLY through the 'coupling' head and verify other heads receive zero gradient
    model.zero_grad()
    loss_coupling = out["descriptors"]["coupling"].pow(2).mean()
    loss_coupling.backward()

    for p in model.distribution_tokens.heads["coupling"].parameters():
        assert p.grad is not None and p.grad.abs().sum().item() > 0.0
    for other in ("location", "temporal", "tail_mode"):
        for p in model.distribution_tokens.heads[other].parameters():
            assert p.grad is None or p.grad.abs().sum().item() == 0.0


def test_fdar_loss_forward_and_backward() -> None:
    """Test 14: FDAR Loss computes all three loss terms and backpropagates finite gradients cleanly."""
    B, H, D, q = 16, 48, 5, 4
    d_dims = _dummy_descriptor_dims()
    model = DGCE(
        num_variables=D,
        history_length=H,
        condition_dim=q,
        descriptor_dims=d_dims,
        hidden_dim=64,
    )
    criterion = FDARLoss(lambda_token=1.0, lambda_rank=1.0, lambda_dist=0.2)

    x = torch.randn(B, H, D)
    c = torch.randn(B, q)
    u = torch.rand(B, 1)
    targets = {k: torch.randn(B, dim) for k, dim in d_dims.items()}
    # Symmetric nonnegative synthetic Oracle W1 matrix
    raw_pts = torch.randn(B, 4)
    oracle_w1 = torch.cdist(raw_pts, raw_pts, p=2)

    out = model.encode(x, c, u)
    losses = criterion(out, targets, oracle_w1)

    for key in ("total_loss", "token_loss", "ranking_loss", "distance_loss"):
        assert torch.isfinite(losses[key]), f"{key} is not finite"
        assert losses[key].item() >= 0.0

    losses["total_loss"].backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)
    assert sum(grad_norms) > 0.0


def test_baselines_unified_interface_and_backward() -> None:
    """Verify MSEEncoder and SSLEncoder expose identical encode() interface and valid gradients."""
    B, H, T, D, q = 8, 48, 24, 5, 4
    x = torch.randn(B, H, D)
    c = torch.randn(B, q)
    u = torch.rand(B, 1)
    y = torch.randn(B, T, D)

    mse_model = MSEEncoder(D, H, T, q, hidden_dim=64)
    mse_out = mse_model(x, c, u)
    assert mse_out["embedding"].shape == (B, 4 * 64)
    assert mse_out["prediction"].shape == (B, T, D)
    loss_mse = (mse_out["prediction"] - y).pow(2).mean()
    loss_mse.backward()

    ssl_model = SSLEncoder(D, H, q, hidden_dim=64)
    x1, c1 = augment_time_series(x, c)
    x2, c2 = augment_time_series(x, c)
    assert x1.shape == x.shape and x2.shape == x.shape
    z1 = ssl_model(x1, c1, u)["projection"]
    z2 = ssl_model(x2, c2, u)["projection"]
    loss_ssl = nt_xent_loss(z1, z2)
    assert torch.isfinite(loss_ssl)
    loss_ssl.backward()
