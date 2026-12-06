"""Frozen dense-chain families and fixed GPU competitors. Methods get only the eight matrices."""
import random

import torch


def case_specs(split):
    """Development and test use disjoint seeds. The last two families appear only at test."""
    if split in ("train", "dev", "development"):
        seeds = (491,)
        families = ("independent", "clustered", "alternating", "shuffled")
    elif split in ("test", "holdout"):
        seeds = (17383, 62311)
        families = ("independent", "clustered", "alternating", "shuffled", "perturbed", "graded")
    else:
        raise ValueError("split must be development or test")
    return [
        {"id": f"{family}-{seed}", "family": family, "seed": seed}
        for seed in seeds for family in families
    ]


def _basis(n, device, generator):
    matrix = torch.randn((n, n), device=device, dtype=torch.float64, generator=generator)
    return torch.linalg.qr(matrix)[0]


def make_chain(n, spec, device="cuda"):
    """Construct explicit, dense FP32 inputs. All generation happens outside measured work."""
    if n < 8 or n % 2:
        raise ValueError("expected an even matrix order of at least eight")
    family, seed = spec["family"], spec["seed"]
    options = random.Random(seed)
    gen = torch.Generator(device=device).manual_seed(seed + n)
    exponent = torch.ones(n, dtype=torch.float64, device=device)
    exponent[n // 2:] = -1
    scale = 4.0
    if family == "independent":
        return torch.stack([
            ((_basis(n, device, gen) * scale ** exponent) @ _basis(n, device, gen).T).float()
            for _ in range(8)
        ])
    if family == "clustered":
        signs = [1] * 4 + [-1] * 4
    elif family == "alternating":
        signs = [1, -1] * 4
    elif family == "shuffled":
        signs = [1] * 4 + [-1] * 4
        options.shuffle(signs)
        scale = options.uniform(3.0, 5.0)
    elif family == "perturbed":
        signs = [1] * 4 + [-1] * 4
        scale = options.uniform(3.5, 4.5)
    elif family == "graded":
        # Unequal factor scales, continuous singular spectrum, nonorthogonal total product.
        exponent = torch.linspace(1, -1, n, dtype=torch.float64, device=device)
        signs = [1, 1, 1, 1, -1, -1, -1, 1]
    else:
        raise ValueError(f"unknown family {family}")

    factors = []
    left = _basis(n, device, gen)
    for i, sign in enumerate(signs):
        following = _basis(n, device, gen)
        right = following
        if family == "perturbed" and i < 7:
            # Rotate distinct singular directions independently at the seven interfaces.
            angle = (torch.rand(n // 2, device=device, dtype=torch.float64, generator=gen)
                     * 2 - 1) * options.uniform(1e-5, 2e-3)
            c, s = torch.cos(angle), torch.sin(angle)
            high, low = following.chunk(2, dim=1)
            right = torch.cat((high * c + low * s, low * c - high * s), dim=1)
        if family == "graded":
            scale = options.uniform(2.0, 5.0)
        factors.append(((left * scale ** (sign * exponent)) @ right.T).float())
        left = following
    return torch.stack(factors)


def balanced32(x):
    a, b, c, d, e, f, g, h = x.unbind()
    return ((a @ b) @ (c @ d)) @ ((e @ f) @ (g @ h))


def batched32(x):
    while x.shape[0] > 1:
        x = torch.bmm(x[::2], x[1::2])
    return x[0]


def center32(x):
    y = x[3] @ x[4]
    for i in (2, 1, 0):
        y = (x[i] @ y) @ x[7-i]
    return y


def left32(x):
    value = x[0]
    for factor in x[1:]:
        value = value @ factor
    return value


def all64(x):
    return balanced32(x.double()).float()


def root64(x):
    pairs = torch.bmm(x[::2], x[1::2])
    halves = torch.bmm(pairs[::2], pairs[1::2])
    return (halves[0].double() @ halves[1].double()).float()


def half_batched(x):
    """FP16 operands, FP32 output at every batched multiply; torch 2.14 CUDA path."""
    while x.shape[0] > 1:
        half = x.half()
        x = torch.bmm(half[::2], half[1::2], out_dtype=torch.float32)
    return x[0]


def half_corrected(x):
    """Three FP16 products per node, retaining high-low cross terms with FP32 output."""
    shift = 1024.0
    while x.shape[0] > 1:
        hi = x.half()
        lo = ((x - hi.float()) * shift).half()
        hh = torch.bmm(hi[::2], hi[1::2], out_dtype=torch.float32)
        hl = torch.bmm(hi[::2], lo[1::2], out_dtype=torch.float32)
        lh = torch.bmm(lo[::2], hi[1::2], out_dtype=torch.float32)
        x = hh + (hl + lh) / shift
    return x[0]


def fixed_methods(include_tensor=True):
    methods = dict(balanced32=balanced32, batched32=batched32, center32=center32,
                   left32=left32, root64=root64, all64=all64)
    if include_tensor:
        methods.update(half_batched=half_batched, half_corrected=half_corrected)
    return methods
