"""Replayable open-chain DMRG controls. Run python solver.py --help for settings."""

import argparse
import json
import logging
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import tenpy
from tenpy.algorithms.dmrg import TwoSiteDMRGEngine
from tenpy.models.spins import SpinChain
from tenpy.models.tf_ising import TFIChain
from tenpy.networks.mps import MPS
from threadpoolctl import threadpool_info, threadpool_limits

from capture import BondTrace, THETA_LABELS, check_explicit, dense, fixed_operands


# Open L=100 chains, energies reported by the DMRG benchmark arXiv:2607.28369.
TARGETS = {"ising": -126.961876739681, "heisenberg": -138.940086166525}


class MeasuredEngine(TwoSiteDMRGEngine):
    def run_iteration(self):
        result = super().run_iteration()
        energy = float(self.model.H_MPO.expectation_value(self.psi))
        usage = getattr(self.plan_factory, "usage", None)
        self.observations.append((energy, perf_counter() - self.run_started, dict(usage) if usage else {}))
        return result

    def diag(self, theta):
        if self.explicit_error is None and self.capture and self.eff_H.N <= 128:
            self.explicit_error = check_explicit(self.eff_H, theta)
            if self.explicit_error > 1e-11:
                raise ArithmeticError(f"Explicit matrix check {self.explicit_error}")
        if self.capture and self.i0 == self.psi.L // 2 - 1 and self.sweeps == self.trace_sweep:
            observer = BondTrace(self.eff_H)
            self.eff_H.matvec = observer
            try:
                result = super().diag(theta)
            finally:
                self.eff_H.matvec = observer.original
            observer.save(self.capture, {
                **self.settings, "site": self.i0, "sweep_index_zero_based": self.sweeps,
                "direction": "right" if self.move_right else "left",
                "lanczos_iterations": int(result[2]), "small_explicit_matrix_error": self.explicit_error,
            }, result[0], result[1])
            self.capture = None
            return result
        if self.plan_factory:
            # The full eigensolve includes all conversion and per-bond preparation costs.
            shapes = tuple(theta.shape)
            prior_calls = self.reuse_by_shape.get(shapes, 8)
            accepts = getattr(self.plan_factory, "accepts", None)
            if accepts is not None and not accepts(shapes):
                return super().diag(theta)
            prepared = self.plan_factory(fixed_operands(self.eff_H), dense(theta, THETA_LABELS),
                                         prior_calls)
            if prepared is None:
                return super().diag(theta)
            original = self.eff_H.matvec
            count = 0

            def apply(array):
                nonlocal count
                count += 1
                out = prepared.apply(dense(array, THETA_LABELS))
                ordered = array.transpose(THETA_LABELS)
                converted = type(array).from_ndarray(out, ordered.legs, qtotal=ordered.qtotal,
                                                     labels=THETA_LABELS)
                return converted.itranspose(array.get_leg_labels())

            self.eff_H.matvec = apply
            try:
                result = super().diag(theta)
            finally:
                self.eff_H.matvec = original
            self.reuse_by_shape[shapes] = count
            return result
        return super().diag(theta)


def run(model, *, sites=100, chi=32, sweeps=4, combine=False, symmetry=False, seed=1701,
        threads=1, trace_path=None, trace_sweep=2, plan_factory=None):
    """Run fixed-sweep controls; plan_factory returns an object implementing apply(theta)."""
    if model not in TARGETS or min(chi, sweeps, threads) < 1:
        raise ValueError("Choose a supported model and positive chi, sweeps and threads.")
    if trace_path and (combine or symmetry or plan_factory):
        raise ValueError("Capture is defined for the uncombined dense TeNPy control.")
    if plan_factory and (combine or symmetry):
        raise ValueError("The dense planner requires combine=False and symmetry=False.")
    if trace_path and not 0 <= trace_sweep < sweeps:
        raise ValueError("The capture sweep must occur during the solve.")
    if sites < 4 or sites % 2:
        raise ValueError("These balanced initial states require an even length of at least four.")
    np.random.seed(seed)
    cfg = {"L": sites, "bc_MPS": "finite"}
    if model == "ising":
        h = TFIChain({**cfg, "J": 1., "g": 1., "conserve": "parity" if symmetry else None})
        product = ["up"] * sites
    else:
        h = SpinChain({**cfg, "S": 1, "Jx": 1., "Jy": 1., "Jz": 1.,
                       "conserve": "Sz" if symmetry else None})
        product = ["up", "down"] * (sites // 2)
    psi = MPS.from_product_state(h.lat.mps_sites(), product, bc="finite",
                                 unit_cell_width=h.lat.mps_unit_cell_width)
    settings = {"model": model, "length": sites, "chi_cap": chi, "sweeps": sweeps, "seed": seed,
                "threads": threads, "combine": combine, "symmetry": symmetry,
                "initial_state": "all-up" if model == "ising" else "spin-1 Neel"}
    opts = {"trunc_params": {"chi_max": chi, "svd_min": 1.e-13},
            "mixer": False, "combine": combine, "diag_method": "lanczos",
            "lanczos_params": {"N_max": 24, "N_min": 3, "P_tol": 1.e-10, "E_tol": 1.e-12},
            # TeNPy 1.1.1 stops on sweeps > max_sweeps.
            "min_sweeps": sweeps-1, "max_sweeps": sweeps-1, "N_sweeps_check": 1,
            "P_tol_to_trunc": None, "E_tol_to_trunc": None}
    with threadpool_limits(threads):
        start = perf_counter()
        engine = MeasuredEngine(psi, h, opts)
        engine.observations = []
        engine.run_started = start
        engine.settings = settings
        engine.explicit_error = None
        engine.capture = trace_path
        engine.trace_sweep = trace_sweep
        engine.plan_factory = plan_factory
        engine.reuse_by_shape = {}
        _, psi = engine.run()
        elapsed = perf_counter() - start
        residual_capture = engine.capture
        energy = float(h.H_MPO.expectation_value(psi))
        trajectory = [{"sweep": int(n), "local_energy": float(e),
                       "energy_expectation": energy_sample, "seconds": sample_time,
                       "chi": int(b), "discarded_weight": float(z),
                       **({"recipe_use": usage} if usage else {})}
                      for (energy_sample, sample_time, usage), n, e, b, z in zip(
                          engine.observations, *(engine.sweep_stats[key] for key in
                          ["sweep", "E", "max_chi", "max_trunc_err"]), strict=True)]
        libs = [{k: lib.get(k) for k in ("user_api","internal_api","prefix","version","num_threads")}
                for lib in threadpool_info()]
    if residual_capture:
        raise RuntimeError("No central-bond Lanczos update captured.")
    reference = TARGETS.get(model) if sites == 100 else None
    # First sweep checkpoint reaching a fixed total-energy absolute tolerance.
    thresholds = [0.1, 0.01, 0.001, 0.0001]
    hits = {str(tol): next((p["seconds"] for p in trajectory if
                            abs(p["energy_expectation"]-reference) <= tol), None)
            for tol in thresholds} if reference is not None else {}
    return {**settings, "tenpy": tenpy.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "python": platform.python_version(), "blas": libs, "trace_instrumented": bool(trace_path),
            "method": "custom" if plan_factory else "tenpy", "seconds": elapsed,
            "energy_expectation": energy, "reference_energy": reference,
            "absolute_energy_error": abs(energy-reference) if reference is not None else None,
            "seconds_to_absolute_energy_error": hits,
            "explicit_small_matvec_error": engine.explicit_error, "trajectory": trajectory}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=list(TARGETS))
    for flag, default in [("sites",100),("chi",32),("sweeps",4),("seed",1701),("threads",1),
                          ("trace-sweep",2)]:
        parser.add_argument("--"+flag, type=int, default=default)
    parser.add_argument("--trace", type=Path, help="Trace base path without extension.")
    parser.add_argument("--output", type=Path, required=True, help="Run metadata and sweep trajectory JSON.")
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--symmetry", action="store_true")
    args = parser.parse_args()
    logging.getLogger("tenpy").setLevel(logging.ERROR)
    if args.trace:
        args.trace.parent.mkdir(exist_ok=True, parents=True)
    record = run(args.model, sites=args.sites, chi=args.chi, sweeps=args.sweeps,
                 threads=args.threads, combine=args.combine, symmetry=args.symmetry,
                 trace_path=args.trace, trace_sweep=args.trace_sweep, seed=args.seed)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    print(f"{args.model} {record['seconds']:.2f} s, E={record['energy_expectation']:.12f}", flush=True)


if __name__ == "__main__":
    main()
