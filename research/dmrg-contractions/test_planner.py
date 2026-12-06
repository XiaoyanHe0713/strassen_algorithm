"""Regression checks for all tree topologies and cached rank-7 dispatch."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import sys

import numpy as np
import planner as p


def inputs(dims):
    rng = np.random.default_rng(613)
    return {name: rng.normal(size=tuple(dims[c] for c in labels))
            for name, labels in zip(p.NAMES,p.LABELS)}


def explicit(ops):
    # Form H_{aijd,bpqc} without any trial vector, then do one ordinary matvec.
    h = np.einsum("axb,xyip,yzjq,czd->aijdbpqc", *(ops[n] for n in p.NAMES[:4]), optimize=False)
    return np.tensordot(h,ops["theta"],axes=(range(4,8),range(4)))


class TestPlans(unittest.TestCase):
    def test_every_tree_and_layout(self):
        dims = dict.fromkeys("abcd",2) | dict.fromkeys("pqij",2) | dict.fromkeys("xyz",3)
        dims["a"], dims["q"], dims["d"] = 3,1,1
        o = inputs(dims)
        # F-contiguous and strided leaves exercise no-copy transposes and packs.
        o["L"] = np.asfortranarray(o["L"])
        o["R"] = o["R"][::-1]
        ref = explicit(o)
        self.assertEqual(len(set(p.trees())),57)
        verified=0
        dims,storage = p.leaf_shapes(o)
        for tree in p.trees():
            for steps in p.variants(tree,dims,storage):
                caches = tuple(p.cache_choices(steps))[-1]
                c = p.Candidate(tree,steps,caches)
                plan = p.evaluate(c,3,64<<20,p.Costs(),False)
                pred = p.PreparedPlan(plan,o,64<<20).apply(o["theta"])
                np.testing.assert_allclose(pred,ref,rtol=1e-12,atol=1e-12)
                verified+=1
        self.assertGreater(verified,57)

    def test_rank_gate_and_numeric(self):
        o = inputs(dict.fromkeys("abcdpqijxyz",2))
        ref = explicit(o)
        caps=16<<20
        pool,_ = p.candidates(o,caps)
        candidate=pool[0]
        costs=p.Costs()
        for s in candidate.steps:
            for a in ("C","F"):
                for b in ("C","F"):
                    costs.kernels[(*s.shape,a,b,False)]=1.
            costs.kernels[(*s.shape,"C","C",True)]=1.e-6
        backend=SimpleNamespace(rank7=lambda a,b:a@b,rank7_workspace=lambda m,k,n:8*(m*k+k*n+m*n))
        with patch.dict(sys.modules,rankkernels=backend):
            fast=p.evaluate(candidate,8,caps,costs,True)
            self.assertTrue(fast.fast)
            exe=p.PreparedPlan(fast,o,caps)
            np.testing.assert_allclose(exe.apply(o["theta"]),ref,atol=1e-12)
            np.testing.assert_allclose(exe.apply(-o["theta"]),-ref,atol=1e-12)
            with self.assertRaises(MemoryError):
                p.PreparedPlan(fast,o,fast.peak-1)
        with self.assertRaises(MemoryError):
            p.select_plan(o,8,1)

    def test_validation_and_ties(self):
        o = inputs(dict.fromkeys("abcdpqijxyz",1))
        pool,_=p.candidates(o,4096)
        cost=p.Costs()
        p1=p.choose(pool,1,4096,cost)
        p2=p.choose(pool,1,4096,cost)
        self.assertEqual(p1,p2)
        self.assertFalse(any(p.rank_available(s) for s in p1.steps))
        with self.assertRaises(ValueError):
            p.choose(pool,0,4096,cost)
        o["theta"]=np.zeros((2,1,1,1))
        with self.assertRaises(ValueError):
            p.leaf_shapes(o)

    def test_native_rank7_full_contraction(self):
        try:
            from rankkernels import describe_backend, set_kernel_threads
            describe_backend()
        except (ImportError, OSError, RuntimeError) as exc:
            self.skipTest(str(exc))
        set_kernel_threads(1)
        o = inputs(dict.fromkeys("abcdpqijxyz", 2))
        dims, layout = p.leaf_shapes(o)
        t = p.trees()[0]
        steps = next(p.variants(t, dims, layout))
        c = p.Candidate(t, steps, ())
        costs = p.Costs()
        for s in steps:
            for a in ("C", "F"):
                for b in ("C", "F"):
                    costs.kernels[(*s.shape,a,b,False)] = 1.
            costs.kernels[(*s.shape,"C","C",True)] = 1.e-6
        plan = p.evaluate(c, 3, 4<<20, costs, True)
        self.assertGreater(len(plan.fast), 0)
        self.assertEqual(len(plan.fast), sum(p.rank_available(s) for s in steps))
        out = p.PreparedPlan(plan, o, 4<<20).apply(o["theta"])
        np.testing.assert_allclose(out, explicit(o), atol=1.e-12, rtol=1.e-12)


if __name__=="__main__":
    unittest.main()
