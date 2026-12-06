"""Independently check the compiled path, all coefficient tables, and buffer reuse."""
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from kernel import multiply
from systems import Runner


def check():
    rng = np.random.default_rng(20261204)
    words = ["","K","S","A","B","C","L","SS","SL","LS","KK","KAL"]
    words += ["".join(w) for w in permutations("ABC")]
    checked = []
    with threadpool_limits(1, user_api="blas"):
        for shape in [(24,36,24),(19,17,21),(1,7,2)]:
            m,k,n = shape
            ai = rng.integers(-3,4,(m,k))
            bi = rng.integers(-3,4,(k,n))
            exact = ai@bi
            for word in words:
                a,b = ai.astype(float),bi.astype(float)
                plan = Runner(a,b,word)
                np.testing.assert_array_equal(plan.run(),exact)
                np.testing.assert_array_equal(multiply(a,b,word),exact)
                # Refresh the original caller's arrays after the plan has
                # executed, including cases that require padded buffers.
                a[:] = rng.normal(size=a.shape)
                b[:] = rng.normal(size=b.shape)
                expected = a@b
                result = plan.run()
                scale = np.linalg.norm(a)*np.linalg.norm(b)
                target = np.linalg.norm(result-expected)/scale
                ref = np.linalg.norm(result-multiply(a,b,word))/scale
                if not (0 <= target <= 5e-14 and 0 <= ref <= 5e-14):
                    raise AssertionError((shape,word,target,ref))
                checked.append((target,ref))
    return dict(shapes=3, words=words, cases=len(checked),
                integer_inputs="uniform small integers, binary64 native and NumPy mixed vs int64 product",
                max_scaled_direct_difference=float(max(x[0] for x in checked)),
                max_scaled_reference_difference=float(max(x[1] for x in checked)))


if __name__ == "__main__":
    result=check()
    target=Path(__file__).with_name("results")/"timings_checks.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(result)
