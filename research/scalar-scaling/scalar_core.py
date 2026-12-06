"""Scalar Strassen core with working-precision and normal-range checks."""
import numpy as np
from kernel import _PLANS
from scaling import _normal_or_zero

def checked_scalar_core(a, b, word):
    """Run the shared signed-unit schedule, checking every rounded scalar."""
    def linear_form(values, terms):
        first, sign = terms[0]
        value = values[first] if sign > 0 else -values[first]
        for index, sign in terms[1:]:
            value = _normal_or_zero(value + values[index] if sign > 0 else value - values[index])
        return value

    output = [None] * 4
    for u, v, w in _PLANS[word]:
        product = _normal_or_zero(linear_form(a.flat, u) * linear_form(b.flat, v))
        for index, sign in w:
            signed = product if sign > 0 else -product
            output[index] = signed if output[index] is None else _normal_or_zero(output[index] + signed)
    return np.asarray(output, dtype=a.dtype).reshape(2, 2)



