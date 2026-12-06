import itertools
import unittest
from fractions import Fraction

import numpy as np

from accuracy_study import errors, exact_reference
from kernel import multiply
from scale_support import certified_mask, path_envelope, scale_intervals
from schemes import SCHEMES


class AccuracyTests(unittest.TestCase):
    def test_dyadic_oracle_against_independent_scalar_dots(self):
        rng=np.random.default_rng(909)
        for dtype in (np.float32,np.float64):
            a=rng.uniform(-1,1,(4,6)).astype(dtype)
            b=rng.uniform(-1,1,(6,3)).astype(dtype)
            z=multiply(a,b,"A")
            c,h,e=exact_reference(a,b)
            eta,fro=errors(z,(c,h,e))
            err2=tot2=Fraction(0)
            for i,j in np.ndindex(z.shape):
                terms=[Fraction(float(a[i,k]))*Fraction(float(b[k,j])) for k in range(6)]
                ref=sum(terms)
                den=sum(map(abs,terms))
                self.assertEqual(Fraction(c[i,j],1<<e),ref)
                self.assertEqual(Fraction(h[i,j],1<<e),den)
                err=abs(Fraction(float(z[i,j]))-ref)
                self.assertEqual(eta[i,j],float(err/den))
                err2+=err**2
                tot2+=ref**2
            self.assertAlmostEqual(fro,float(err2/tot2)**0.5,places=18)

    def test_reference_and_zero_conventions(self):
        a=np.array([[1+2.**-52,0],[0,0.]])
        z=a@a
        ref=exact_reference(a,a)
        eta,_=errors(z,ref)
        self.assertEqual(eta[0,0],float(Fraction(1,(2**52+1)**2)))
        self.assertEqual(eta[0,1],0)
        z[0,1]=1
        self.assertEqual(errors(z,ref)[0][0,1],np.inf)

    def test_two_level_intervals_by_explicit_monomials(self):
        x,y=SCHEMES["A"],SCHEMES["S"]
        p,q,r=x.dims
        v,w,z=y.dims
        dr=np.array([-2,1,5,0])
        dc=np.array([4,3,-1,6,0,2])
        low,high=scale_intervals("AS",dr,dc)
        for i,j in np.ndindex(low.shape):
            oi,ii=divmod(i,v)
            oj,ij=divmod(j,z)
            values=[]
            for t,h in itertools.product(np.flatnonzero(x.W[oi*r+oj]),np.flatnonzero(y.W[ii*z+ij])):
                for a,b in itertools.product(np.flatnonzero(x.U[:,t]),np.flatnonzero(y.U[:,h])):
                    row=(a//q)*v+b//w
                    for c,d in itertools.product(np.flatnonzero(x.V[:,t]),np.flatnonzero(y.V[:,h])):
                        col=(c%r)*z+d%z
                        values.append(dr[row]+dc[col]-dr[i]-dc[j])
            self.assertEqual((low[i,j],high[i,j]),(min(values),max(values)))

    def test_permutation_spectrum_and_location(self):
        first,jfirst=path_envelope("ABC")
        for perm in itertools.permutations("ABC"):
            g,j=path_envelope(perm)
            self.assertEqual(sorted(zip(g.flat,j.flat)),sorted(zip(first.flat,jfirst.flat)))
        self.assertFalse(np.array_equal(first,path_envelope("BAC")[0]))
        half=(np.arange(24)>=12).astype(int)
        self.assertEqual(scale_intervals("ABC",half,half)[1].max(),2)
        self.assertEqual(scale_intervals("BAC",half,half)[1].max(),1)

    def test_partial_covariance_and_arithmetic_range_exception(self):
        dr=dc=np.array([0,2])
        np.testing.assert_array_equal(certified_mask("S",dr,dc),[[False,True],[True,False]])
        self.assertTrue(certified_mask("S",dr*0,dc*0).all())
        a=np.zeros((2,2))
        b=a.copy()
        a[0,0],b[0,1]=2.**-600,2.**-480
        self.assertEqual(multiply(a,b,"S")[0,1],0)
        self.assertEqual(multiply(a,np.ldexp(b,np.array([[0,100]])),"S")[0,1],2.**-980)

