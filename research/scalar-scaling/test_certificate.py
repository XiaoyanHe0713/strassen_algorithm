import unittest
from fractions import Fraction
from itertools import product
import numpy as np
from certificate import peak, unsigned, error_bounds, constants, variant, VARIANTS
from kernel import multiply
from schemes import SCHEMES
from separation import matched_gauge
from oracle import exact_reference


def routes(i,j,shape,word):
    """Independent scalar expansion. Keep occurrences, including duplicates."""
    m,k,n=shape
    if not word:
        return [(i,h,h,j) for h in range(k)]
    s=SCHEMES[word[0]]
    p,q,r=s.dims
    mm,kk,nn=m//p,k//q,n//r
    oi,oj=i//mm,j//nn
    children=routes(i%mm,j%nn,(mm,kk,nn),word[1:])
    return [(u//q*mm+a,u%q*kk+b,v//r*kk+c,v%r*nn+d)
            for t in np.flatnonzero(s.W[oi*r+oj])
            for u in np.flatnonzero(s.U[:,t]) for v in np.flatnonzero(s.V[:,t])
            for a,b,c,d in children]


class CertificateTests(unittest.TestCase):
    def test_default_uses_kernel_precision(self):
        a=np.array([[1.1]],dtype=np.float32)
        observed=Fraction.from_float(float((a@a)[0,0]))
        exact=Fraction.from_float(float(a[0,0]))**2
        self.assertGreater(abs(observed-exact),0)
        self.assertLessEqual(abs(observed-exact),error_bounds(a,a,"")[0,0])
        with self.assertRaises(ValueError):
            error_bounds(a,a,"",53)

    def test_stream_matches_full_expansion(self):
        rng=np.random.default_rng(41)
        for word,shape in [("SS",(4,4,4)),("AB",(4,6,6)),("",(2,3,4))]:
            m,k,n=shape
            a=rng.integers(-4,5,(m,k)).astype(float)
            b=rng.integers(-4,5,(k,n)).astype(float)
            a[0]=0
            pk,vol=peak(a,b,word), unsigned(a,b,word)
            count,_=constants(shape,word)
            for i,j in np.ndindex(pk.shape):
                paths=routes(i,j,shape,word)
                vals=[abs(a[s,t]*b[h,l]) for s,t,h,l in paths]
                self.assertEqual(len(paths),count[i,j])
                self.assertEqual(sum(vals),vol[i,j])
                if max(vals):
                    self.assertAlmostEqual(np.log2(max(vals)),pk[i,j])
                else:
                    self.assertEqual(-np.inf,pk[i,j])

    def test_exact_upper_error(self):
        rng=np.random.default_rng(17)
        for dtype,p in [(np.float32,24),(np.float64,53)]:
            a=rng.normal(size=(5,7)).astype(dtype)
            b=rng.normal(size=(7,9)).astype(dtype)
            a[1:3,:]=0
            for word in ("","S","AB","SS"):
                z=multiply(a,b,word)
                ref,_,e=exact_reference(a,b)
                bound=error_bounds(a,b,word,p)
                for ij in np.ndindex(z.shape):
                    err=abs(Fraction.from_float(float(z[ij]))-Fraction(ref[ij],1<<e))
                    self.assertLessEqual(err,bound[ij])

    def test_inner_routing_formula(self):
        rng=np.random.default_rng(909)
        for _ in range(500):
            x,y=rng.integers(-25,26,size=(2,2,2)).astype(float)
            a,b=2.**x,2.**y
            h,d,g=matched_gauge(a,b)
            self.assertEqual(g,0)
            x,y=x[:,::-1] if h else x,y[::-1,:] if h else y
            a,b=2.**(x+np.array([d,0.])),2.**(y-np.array([[d],[0.]]))
            gap=peak(a,b)-peak(a,b,"")
            self.assertAlmostEqual(max(gap[0,1],gap[1,0]),0.,places=12)

    def test_all_transforms_use_true_output_rectangle(self):
        a=np.arange(-7,8,dtype=float).reshape(3,5)
        b=np.arange(35,dtype=float).reshape(5,7)
        for bits in VARIANTS:
            np.testing.assert_array_equal(variant(a,b,bits),a@b)

if __name__=="__main__":
    unittest.main()

