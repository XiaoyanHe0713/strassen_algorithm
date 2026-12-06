"""Integer reference products and errors for binary floating-point data."""
import csv
import math
import numpy as np

def integer_grid(array):
    ratios = [float(x).as_integer_ratio() for x in array.flat]
    bits = max(d.bit_length()-1 for _, d in ratios)
    z = [n << (bits - d.bit_length()+1) for n, d in ratios]
    return np.array(z, dtype=object).reshape(array.shape), bits


def exact_reference(a, b):
    x, ex = integer_grid(a)
    y, ey = integer_grid(b)
    return x @ y, abs(x) @ abs(y), ex+ey


def errors(z, reference):
    exact, magnitude, e = reference
    num, en = integer_grid(z)
    shift = max(e, en)
    delta = abs(num * (1 << (shift-en)) - exact * (1 << (shift-e)))
    mag = magnitude * (1 << (shift-e))
    eta = np.array([x/y if y else (math.inf if x else 0.) for x, y in zip(delta.flat, mag.flat)])
    denom = (exact * exact).sum() * (1 << (2*(shift-e)))
    numerator = (delta * delta).sum()
    fro = math.sqrt(numerator/denom) if denom else (math.inf if numerator else 0.)
    return eta.reshape(z.shape), fro


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


