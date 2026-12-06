import unittest
from fractions import Fraction
from itertools import product

import numpy as np

from gauge_lp import (ALL, OFF, ROUTES, attain_zero, exact_peak_ratio, inequalities,
                      multiply_gauged, offdiagonal_formula, optimum, rounded_log2, select_gauge)
from oracle import errors, exact_reference
from exponent_gauge import select_exponent_gauge


class GaugeTests(unittest.TestCase):
    def test_log_rounding_boundary(self):
        # 239/169 < sqrt(2) < 577/408
        for e in (-100, -3, 0, 125):
            p = Fraction(2)**e
            self.assertEqual(rounded_log2(p), e)
            self.assertEqual(rounded_log2(p*Fraction(239,169)),e)
            self.assertEqual(rounded_log2(p*Fraction(577,408)),e+1)

    def test_path_tensors_and_optima(self):
        a, b = np.array([[0,0],[0,1]]), np.array([[0,1],[0,0]])
        for route in ROUTES:
            h, y, meta = inequalities(a,b,route)
            self.assertEqual(h.shape,(32,4))
            np.testing.assert_array_equal(np.bincount(np.count_nonzero(h[:,:3],axis=1)),[8,12,12])
            signed = np.zeros((2,2,2,2,2,2), int)
            for i,j,p,k,l,q,_,sign in meta:
                signed[i,j,p,k,l,q] += sign
            for i,j,p,k,l,q in np.ndindex(signed.shape):
                self.assertEqual(signed[i,j,p,k,l,q], int(i==p and j==q and k==l))
            if route in ((0,0,0), (0,1,0)):
                x, dual, _ = optimum(a,b,route)
                self.assertEqual(x[-1],0.5)
                np.testing.assert_allclose(dual @ h,[0,0,0,-1],atol=1e-12)
                self.assertEqual(-dual @ y,0.5)
        route, x = attain_zero(a,b)
        h, y, _ = inequalities(a,b,route)
        self.assertEqual(np.max(h@x-y),0)

    def test_offdiagonal_formula(self):
        rng = np.random.default_rng(716324)
        for _ in range(20):
            a,b = rng.uniform(-14, 14, (2,2,2))
            for k in (0,1):
                x, _, _ = optimum(a,b,(0,k,0),OFF)
                self.assertAlmostEqual(x[-1],offdiagonal_formula(a,b,k))

    def test_signed_forward_error_and_peak_with_rounded_gauges(self):
        rng = np.random.default_rng(54432)
        for dtype, exp_range in ((np.float32,10), (np.float64,50)):
            u = np.finfo(dtype).eps / 2
            for dyadic in (True, False):
                for _ in range(50):
                    exponents = rng.integers(-exp_range,exp_range+1,(2,2,2))
                    factors = np.ones((2,2,2)) if dyadic else rng.uniform(1,2,(2,2,2))
                    a,b = np.ldexp((factors*rng.choice([-1,1],(2,2,2))).astype(dtype),exponents)
                    plan = select_gauge(a,b)
                    ratio = exact_peak_ratio(a,b,plan)
                    if dyadic:
                        self.assertEqual(ratio,1)
                    self.assertLessEqual(ratio,2)
                    c = multiply_gauged(a,b)
                    self.assertEqual(c.dtype,dtype)
                    eta, _ = errors(c,exact_reference(a,b))
                    self.assertLessEqual(eta.max(),24*(6*u/(1-6*u)))

    def test_peak_sharpness_examples(self):
        for limit,selector in [(np.sqrt(2.),select_gauge),(2.,select_exponent_gauge)]:
            v=np.nextafter(limit,0.)
            a=np.array([[1.,1.],[v,v]])
            b=np.array([[1.,v],[1.,v]])
            self.assertEqual(exact_peak_ratio(a,b,selector(a,b)),Fraction.from_float(v)**2)

    def test_standard_steps_and_sort(self):
        # Exact binary log arithmetic on integer thresholds and half-integer shifts.
        for x0,x1,y0,y1 in product(range(-2,3),repeat=4):
            raw_a=np.array([[x0,0.],[x1,0.]])+np.array([[4.],[-1.]])
            raw_b=np.array([[0.,0.],[y0,y1]])+np.array([-3.,2.])
            route=(int(x1<x0),0,int(y1>y0))
            for word in ("IO","OIO"):
                a,b=log_scaling(raw_a,raw_b,word)
                _,rhs,_=inequalities(a,b,route)
                self.assertEqual(np.min(rhs),0)

    def test_one_standard_step_can_fail_on_every_route(self):
        left,right=[[1,0],[1,0]],[[1,0],[1,1]]
        for word,expected in [("",[1]*8),("O",[1]*8),("I",[1,.5,.5,1,1,.5,.5,1])]:
            a,b=log_scaling(left,right,word)
            observed=[-np.min(inequalities(a,b,route)[1]) for route in ROUTES]
            np.testing.assert_array_equal(observed,expected)
    def test_domain(self):
        with self.assertRaises(ValueError):
            select_gauge(np.eye(2),np.eye(2))
        with self.assertRaises(FloatingPointError):
            select_gauge(np.array([[1,np.inf],[2,3]]),np.ones((2,2)))
        with self.assertRaises(TypeError):
            select_gauge(np.ones((2,2),np.float32),np.ones((2,2),np.float64))


def log_scaling(a,b,word):
    a,b=np.array(a,dtype=float),np.array(b,dtype=float)
    for step in word:
        if step=="O":
            a-=a.max(axis=1)[:,None]
            b-=b.max(axis=0)[None,:]
        else:
            shift=(b.max(axis=1)-a.max(axis=0))/2
            a+=shift[None,:]
            b-=shift[:,None]
    return a,b


if __name__ == "__main__":
    unittest.main()

