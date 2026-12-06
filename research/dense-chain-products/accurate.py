"""Radix-128 split GEMMs for square products, with exact small-integer partial products."""
import torch


def _digits(a, count):
    """a = 2**exponent * (digit[0]/128 + digit[1]/128**2 + ...)."""
    wide = a.double()
    largest = wide.abs().amax(dim=(-2, -1), keepdim=True)
    exponent = torch.frexp(largest).exponent + 1
    remainder = torch.ldexp(wide, -exponent)
    digits = []
    for i in range(count):
        scaled = remainder * 128.0
        digit = scaled.round()
        digits.append(digit.half())
        if i + 1 != count:
            remainder = scaled - digit
    return digits, exponent


def _integer_bmm(left, right):
    if left.is_cuda:
        return torch.bmm(left, right, out_dtype=torch.float32)
    return torch.bmm(left.float(), right.float())


def split_bmm(left, right, limbs):
    """One FP64 approximation using all digit products with i+j < limbs."""
    if limbs not in (3, 4) or left.shape[-1] > 1024:
        raise ValueError("supported precision is 3 or 4 limbs with inner dimension <= 1024")
    if left.is_cuda and torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction:
        raise ValueError("disable reduced-precision GPU accumulation before using split_bmm")
    a, ea = _digits(left, limbs)
    b, eb = _digits(right, limbs)
    pairs = [(i, diagonal - i) for diagonal in range(limbs) for i in range(diagonal + 1)]
    # Group every digit-pair and every independent node into a single strided batched GEMM.
    packed_left = torch.cat([a[i] for i, _ in pairs], dim=0)
    packed_right = torch.cat([b[j] for _, j in pairs], dim=0)
    terms = _integer_bmm(packed_left, packed_right)
    terms = terms.reshape(len(pairs), left.shape[0], left.shape[1], right.shape[2])
    value = None
    for diagonal in reversed(range(limbs)):
        start = diagonal * (diagonal + 1) // 2
        coefficient = terms[start:start + diagonal + 1].sum(dim=0, dtype=torch.float64)
        value = coefficient if value is None else coefficient + value / 128.0
    return torch.ldexp(value, ea + eb - 14)


def split_chain(x, limbs=3, tree="balanced"):
    """Compute the full eight-factor product, rounding to FP32 only at output."""
    if x.ndim != 3 or x.shape[0] != 8 or x.shape[1] != x.shape[2]:
        raise ValueError("expected eight square matrices")
    if tree == "balanced":
        level = x
        while len(level) > 1:
            level = split_bmm(level[::2], level[1::2], limbs)
        return level[0].float()
    if tree == "center":
        y = split_bmm(x[3:4], x[4:5], limbs)
        for i in (2, 1, 0):
            y = split_bmm(x[i:i + 1], y, limbs)
            y = split_bmm(y, x[7-i:8-i], limbs)
        return y[0].float()
    raise ValueError("tree must be balanced or center")


def center64_shell32(x):
    a, b, c, d = x[2:6].double().unbind()
    y = ((a @ (b @ c)) @ d).float()
    for i in (1, 0):
        y = (x[i] @ y) @ x[7-i]
    return y


def shell64_core32(x):
    a, b, c, d = x[2:6].unbind()
    y = ((a @ (b @ c)) @ d).double()
    for i in (1, 0):
        y = (x[i].double() @ y) @ x[7-i].double()
    return y.float()


def check_integer_kernel(device="cuda", n=1024):
    """Exercise an exact signed-limb corner case and a cancellation case against FP64."""
    if n > 1024:
        raise ValueError("n must be <= 1024")
    gen = torch.Generator(device=device).manual_seed(20591)
    a = torch.randint(-64, 65, (2, 17, n), device=device, generator=gen).half()
    b = torch.randint(-64, 65, (2, n, 13), device=device, generator=gen).half()
    a[0] = 64
    b[0] = -64
    result = _integer_bmm(a, b).double()
    expected = torch.bmm(a.double(), b.double())
    error = (result - expected).abs().max().item()
    if error != 0:
        raise ArithmeticError(f"small-integer kernel failed the exactness probe: {error:g}")
    return error
