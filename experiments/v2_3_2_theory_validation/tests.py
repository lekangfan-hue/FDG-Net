"""Unit checks for algebra and the frozen archive (not additional experimental cells)."""
import json
import unittest

import numpy as np
import pandas as pd
from scipy.stats import binom
import torch

from fdgnet.ucogl.distances import trajectory_energy_distance_pairs
from .common import NAMES, OUT, PLAN, ROBUSTNESS, old_panel
from .energy_estimators import diameter_components,energy_squared_v_pairs
from .probability_bounds import cantelli
from .ranking_error import triplet_inputs
from .reference_loader import refined
from .statistical_tests import summaries
from .variance_decomposition import variance_components


def bernoulli_increment(p,r):
    return 2*p*(1-p)/r


def expected_v(p,q,r):
    x=np.arange(r+1)
    weights=binom.pmf(x,r,p)[:,None]*binom.pmf(x,r,q)
    return np.sum(2*(x[:,None]/r-x/r)**2*weights)


class TheoryChecks(unittest.TestCase):
    def test_01_replays_the_rooted_estimator(self):
        rng=np.random.default_rng(PLAN["first_seed"])
        points=rng.normal(size=(4,32,9)).astype(np.float32)
        i,j=np.triu_indices(len(points),1)
        device=torch.device("cpu")
        sq,a,diag=energy_squared_v_pairs(points,i,j,device)
        legacy=trajectory_energy_distance_pairs(points,i,j,device=device)
        np.testing.assert_allclose(np.sqrt(np.maximum(sq,0)),legacy,rtol=1e-4,atol=2e-5)
        v,u,shift=diameter_components(sq,a,diag,i,j,32)
        np.testing.assert_allclose(v-u,shift)

    def test_02_exact_v_bias(self):
        for r in PLAN["R"]:
            p,q=.23,.57
            self.assertAlmostEqual(expected_v(p,q,r),2*(p-q)**2+bernoulli_increment(p,r)+bernoulli_increment(q,r))

    def test_03_simulated_u_is_unbiased(self):
        rng=np.random.default_rng(PLAN["first_seed"])
        p,q,r=.23,.57,16
        a,b=rng.binomial(r,[p,q],size=(100000,2)).T/r
        u=2*(a-b)**2-2*(a*(1-a)+b*(1-b))/(r-1)
        self.assertLess(abs(u.mean()-2*(p-q)**2),.0025)
        self.assertTrue(np.any(u<0))

    def test_04_shared_anchor_bias(self):
        i,j,k,r=.19,.31,.56,16
        gt=2*((i-k)**2-(i-j)**2)
        self.assertAlmostEqual(expected_v(i,k,r)-expected_v(i,j,r)-gt,
                               bernoulli_increment(k,r)-bernoulli_increment(j,r))

    def test_05_balanced_components(self):
        x=np.array([[1.,2.,3.],[4.,5.,6.],[2.,6.,4.]])
        h,f,v,pooled,error=variance_components(x)
        self.assertAlmostEqual(h+f,v)
        self.assertAlmostEqual(pooled,x.var())
        self.assertAlmostEqual(v-pooled,x.mean(axis=1).var(ddof=1)/len(x))
        self.assertLess(error,1e-13)
        self.assertLess(variance_components(np.repeat([[1.,2.,3.]],4,axis=0))[0],0)

    def test_06_oriented_gap(self):
        truth,s,g,_,err=triplet_inputs(np.array([1.,4.,3.]),np.array([1.,2.,1.5]),np.array([2.,1.,3.]),
                                       np.array([0,0]),np.array([1,2]))
        np.testing.assert_array_equal(truth,[-3.,5.])
        np.testing.assert_array_equal(s*g,[-3.,2.])
        np.testing.assert_array_equal(err,[1.,0.])

    def test_07_cantelli_and_nonpositive_mean(self):
        np.testing.assert_allclose(cantelli(np.array([2.,0.,-1.,1.]),np.array([3.,3.,3.,0.])),[3/7,1.,1.,0.])
        with self.assertRaises(ValueError):
            cantelli(1.,-0.1)

    def test_08_frozen_gap_membership_and_accuracy(self):
        archived=pd.read_csv(ROBUSTNESS/"oracle/highest_budget_subsets_by_seed.csv")
        reproduced=pd.read_csv(OUT/"baseline_reproduction_by_seed.csv")
        for key in PLAN["reproduction"]:
            stable=key.startswith("Stable ")
            bucket=key.removeprefix("Stable ")
            join=["mechanism","dimension","data_seed"]
            a=archived[(archived.gap==bucket)&(archived.scope==("stable" if stable else "all"))]
            b=reproduced[reproduced.gap==key]
            x=a.merge(b,on=join,validate="one_to_one")
            self.assertEqual(len(x),len(b))
            np.testing.assert_allclose(x.refined_error,x.half_tie_error,atol=1e-14)
            np.testing.assert_array_equal(x.triplets_x,x.triplets_y)

    def test_09_bootstrap_preaggregates_seeds(self):
        a=pd.DataFrame(dict(group="same",data_seed=[2036,2036,2037],value=[0.,0.,1.]))
        b=pd.concat([a,a[a.data_seed==2036]]*20,ignore_index=True)
        x=summaries(a,["group"],["value"])
        y=summaries(b,["group"],["value"])
        pd.testing.assert_frame_equal(x,y)
        self.assertEqual(int(x.n_seeds.iloc[0]),2)

    def test_10_audited_five_mechanisms(self):
        a=json.loads((OUT/"data_audit.json").read_text())
        self.assertTrue(a["completed"])
        self.assertEqual(set(a["counts"].values()),{400})
        self.assertEqual(a["mechanisms"],PLAN["mechanisms"])
        self.assertEqual(a["distance_shape"],[20,24,5,28])
        for family in PLAN["mechanisms"]:
            name=next(k for k in NAMES if NAMES[k]["mechanism"]==family)
            with np.load(old_panel(name)) as raw:
                _,dist,_,_,bins=refined(name,raw)
            self.assertEqual(dist.size,28)
            np.testing.assert_array_equal(np.bincount(bins),[42]*4)
