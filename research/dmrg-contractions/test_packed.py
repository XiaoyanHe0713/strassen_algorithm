"""Boundary and signed-reconstruction checks for the optional compiled CPU backend."""
import unittest
import numpy as np
import rankkernels


class PackedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            rankkernels.describe_backend()
        except (OSError, RuntimeError) as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def tearDown(self):
        rankkernels.set_kernel_threads(1)

    def test_all_panel_boundaries_and_row_partitions(self):
        rng=np.random.default_rng(1507)
        for shape in [(2,2,2),(18,6,26),(130,198,142),(32,250,32)]:
            m,k,n=shape
            # Transposed inputs exercise the public contiguous-copy boundary.
            a=rng.integers(-9,10,(k,m)).astype(float).T
            b=rng.integers(-9,10,(n,k)).astype(float).T
            reference=a@b
            for threads in (1,4):
                rankkernels.set_kernel_threads(threads)
                with self.subTest(shape=shape,threads=threads):
                    np.testing.assert_array_equal(rankkernels.rank7(a,b),reference)
                    np.testing.assert_array_equal(rankkernels.packed_classical(a,b),reference)

    def test_classical_fringe_and_rank7_eligibility(self):
        a=np.arange(17*3,dtype=float).reshape(17,3)
        b=np.arange(3*7,dtype=float).reshape(3,7)
        np.testing.assert_array_equal(rankkernels.packed_classical(a,b),a@b)
        with self.assertRaises(ValueError):
            rankkernels.rank7(a,b)


if __name__=="__main__":
    unittest.main()
