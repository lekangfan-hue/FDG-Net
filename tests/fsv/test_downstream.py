import numpy as np
from experiments.fsv.forecast import score
from experiments.fsv.forecast_data import ridge

def test_fair():
    rng=np.random.default_rng(5)
    x=rng.normal(size=(3,32,8,4))
    y=rng.normal(size=(3,8,4))
    v=score(x,y)
    a,b=np.triu_indices(32,1)
    diff=x[:,a]-x[:,b]
    cross=np.linalg.norm((x-y[:,None]).reshape(3,32,-1),axis=2).mean(1)
    distance=np.linalg.norm(diff.reshape(3,len(a),-1),axis=2).mean(1)
    mae=np.abs(x-y[:,None]).mean((1,2,3))
    np.testing.assert_allclose(v['es'],cross-distance/2)
    np.testing.assert_allclose(v['es_biased'],cross-distance*31/64)
    np.testing.assert_allclose(v['crps'],mae-np.abs(diff).mean((1,2,3))/2)

def test_singleton():
    y=np.zeros((3,8,4))
    x=np.ones((3,32,8,4))
    v=score(x,y)
    np.testing.assert_allclose(v['es'],np.sqrt(32))
    np.testing.assert_allclose(v['crps'],1)
    assert not v['coverage'].any()

def test_time_isolation():
    rng=np.random.default_rng(6)
    x,y=rng.normal(size=(2,600,8,4))
    a=ridge(x[:200],y[:200],x[220:])
    y[200:]=300
    np.testing.assert_array_equal(ridge(x[:200],y[:200],x[220:]),a)
