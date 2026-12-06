"""Export uncombined TeNPy TwoSiteH operands in axb,xyip,yzjq,czd,bpqc->aijd order."""

import json
from pathlib import Path

import numpy as np


THETA_LABELS = ["vL", "p0", "p1", "vR"]
LABELS = {
    "L": ("LP", ["vR*", "wR", "vR"]),
    "W0": ("W0", ["wL", "wR", "p0", "p0*"]),
    "W1": ("W1", ["wL", "wR", "p1", "p1*"]),
    "R": ("RP", ["vL", "wL", "vL*"]),
}
EQUATION = "axb,xyip,yzjq,czd,bpqc->aijd"
# Four connected binary contractions, starting at the left environment.
# NumPy's default memory limit can otherwise produce an expensive multiway loop.
REFERENCE_PATH = ["einsum_path", (0, 4), (0, 3), (0, 2), (0, 1)]


def dense(array, labels):
    return array.transpose(labels).to_ndarray()


def fixed_operands(hamiltonian):
    return {name: dense(getattr(hamiltonian, field), labels)
            for name, (field, labels) in LABELS.items()}


def relative_error(output, reference):
    scale = np.linalg.norm(reference.ravel())
    return float(np.linalg.norm((output-reference).ravel()) / max(scale, np.finfo(float).tiny))


class BondTrace:
    """Observe distinct calls in a local Lanczos solve, including its basis replay."""

    def __init__(self, hamiltonian, limit=8):
        self.original = hamiltonian.matvec
        self.fixed = fixed_operands(hamiltonian)
        self.limit = limit
        self.count = 0
        self.inputs = []
        self.outputs = []

    def __call__(self, theta):
        output = self.original(theta)
        self.count += 1
        if self.count <= self.limit:
            self.inputs.append(dense(theta, THETA_LABELS))
            self.outputs.append(dense(output, THETA_LABELS))
        return output

    def save(self, basename, metadata, energy, state):
        basename = Path(basename)
        operands = list(self.fixed.values())
        errors = [
            relative_error(np.einsum(EQUATION, *operands, q, optimize=REFERENCE_PATH), z)
            for q, z in zip(self.inputs, self.outputs)
        ]
        if len(self.inputs) < 2 or max(errors) > 1e-11:
            raise ArithmeticError(f"Trace replay failed: {len(self.inputs)} vectors, errors {errors}")
        z = dense(self.original(state), THETA_LABELS)
        q = dense(state, THETA_LABELS)
        metadata.update({
            "einsum": EQUATION, "matvec_count": self.count, "vector_count": len(self.inputs),
            "tensor_shapes": {key: list(value.shape) for key, value in self.fixed.items()},
            "theta_shape": list(q.shape), "relative_replay_errors": errors,
            "local_ritz_value": float(energy),
            "relative_ritz_residual": relative_error(z, energy*q),
            "export": "TeNPy label-ordered dense arrays, stored in NumPy C layout",
            "dtype": str(q.dtype), "exported_strides_bytes": {
                k: list(np.ascontiguousarray(v).strides) for k, v in {**self.fixed, "theta": q}.items()
            },
        })
        payload = {k: np.ascontiguousarray(v) for k, v in self.fixed.items()}
        tmp = basename.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **payload,
                            theta=np.stack(self.inputs), reference=np.stack(self.outputs))
        tmp.replace(basename.with_suffix(".npz"))
        basename.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")


def check_explicit(hamiltonian, theta):
    """Small-space validation using TeNPy's separately assembled effective matrix."""
    # On the no-charge trace path TeNPy's combined row/column pipe uses C ordering.
    fixed = fixed_operands(hamiltonian)
    vector = dense(theta, THETA_LABELS)
    matrix = hamiltonian.to_matrix().to_ndarray()
    explicit = np.einsum("axb,xyip,yzjq,czd->aijdbpqc", *fixed.values(),
                         optimize="greedy").reshape(matrix.shape)
    first = np.einsum(EQUATION, *fixed.values(), vector, optimize="greedy")
    return max(relative_error(explicit, matrix),
               relative_error(first, (matrix @ vector.ravel()).reshape(vector.shape)))
