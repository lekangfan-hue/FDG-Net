import numpy as np
from fdgnet.rag_net.reliability import cross_fitted_reliability, score_bank, Scale


def test_cross_fitting_direction_conflict_and_ties():
    x,y = np.array([2.,-1,0,1]), np.array([3.,2,1,0])
    a,b,c,d = cross_fitted_reliability(x,1,y,2,1e-10)
    np.testing.assert_allclose(c,[9/11,0,0,0])
    np.testing.assert_allclose(d,[4/5,0,0,0])
    assert a[2] == b[-1] == 0


def test_all_weights_shuffle_and_reproducibility():
    g = np.random.default_rng(12).normal(size=(24,5,168))
    g[:12,:,1] = 0
    g[:,:,2] = 0
    anchors = np.repeat(np.arange(8),21)
    s = Scale(.01,.002,1e-12)
    (m,_,_),a = score_bank(g,anchors,s,37)
    _,b = score_bank(g,anchors,s,37)
    for k, (label,w) in a.items():
        assert np.isfinite(w).all() and w.min() >= 0 and w.max() <= 1
        assert (w[label == 0] == 0).all()
        assert np.array_equal(w,b[k][1])
    np.testing.assert_allclose(a["cantelli_plugin"][1][0],
        m.mean**2/(m.mean**2+m.mean_variance+s.eps))
    x,y = (a[k][1] for k in ("cantelli_cross_fitted","shuffled_reliability"))
    assert not np.array_equal(x,y)
    for anchor in range(8):
        sub = anchors == anchor
        assert sorted(map(tuple,x[:,sub].T)) == sorted(map(tuple,y[:,sub].T))
