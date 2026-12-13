import numpy as np
import pytest
from fdgnet.rag_net.nested_variance import nested
from fdgnet.rag_net.reliability import split_histories


def test_balanced_nested_components():
    g = np.random.default_rng(5).normal(size=(24,5,168))
    m = nested(g)
    v = np.var(g,axis=1,ddof=1).mean(0)
    s = g.mean(1).var(0,ddof=1)
    np.testing.assert_allclose(m.future,v)
    np.testing.assert_allclose(m.history,s-v/5)
    assert (m.history < 0).any()
    np.testing.assert_allclose(m.single,m.history+v)
    np.testing.assert_allclose(m.mean_variance,s/24)
    assert not np.allclose(m.single,m.mean_variance)


def test_split_whole_independent_histories():
    g = np.arange(24*5*3).reshape(24,5,3)
    a,b = split_histories(g,range(24))
    assert a.shape == b.shape == (12,5,3) and not set(a.ravel()).intersection(b.ravel())
    with pytest.raises(ValueError):
        split_histories(g,[0]*24)
