import numpy as np
import torch
from fdgnet.rag_net.estimators import estimate, gap_arrays
from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.ucogl.distances import transform_trajectories, trajectory_energy_distance_pairs
from experiments.v2_3_2_theory_validation.energy_estimators import energy_squared_v_pairs, diameter_components


def test_match_frozen_u_v():
    x = np.random.default_rng(42).normal(size=(2,3,4,8,8,2))
    scales = np.array([1.,1.2])
    v, u = estimate(x, scales, torch.device("cpu"))
    ii, jj = np.triu_indices(4,1)
    for b,c in np.ndindex(2,3):
        z = transform_trajectories(x[b,c], scales, TRAJECTORY)
        raw, off, diag = energy_squared_v_pairs(z, ii, jj, "cpu")
        expected = diameter_components(raw, off, diag, ii, jj, 8)
        np.testing.assert_allclose([v[b,c], u[b,c]], expected[:2])
        np.testing.assert_allclose(trajectory_energy_distance_pairs(z,ii,jj,device="cpu")**2, v[b,c])


def test_negative_u_no_clipping():
    x = np.random.default_rng(13).normal(size=(1,1,1,8,8,2))
    v,u = estimate(np.repeat(x,3,axis=2),np.ones(2),"cpu")
    assert np.allclose(v,0) and (u < 0).all()


def test_shared_anchor_not_independent_pairs():
    a = np.random.default_rng(6).normal(size=(24,5,3))
    a[:,:,1] = 2*a[:,:,0]
    _, v, g = gap_arrays(a,a,3)
    assert np.array_equal(g,v)
    np.testing.assert_allclose(g[:,:,0], a[:,:,0])
    assert not np.isclose(g[:,:,0].var(), a[:,:,0].var()+a[:,:,1].var())
