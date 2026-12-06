"""Transfer frozen Ising contraction recipes to complete spin-1 Heisenberg solves."""

import argparse
import hashlib
import json
import logging
import random
from collections import Counter
from pathlib import Path

import numpy as np

import planner as p
from solver import run


ROOT = Path(__file__).resolve().parent
ARMS = ("joint", "forced", "matched_classical", "tenpy_dense", "tenpy_charge_combined")
TARGET = "0.0001"


def tree_bits(tree):
    if isinstance(tree, str):
        return 1 << p.NAMES.index(tree)
    return tuple(tree_bits(child) for child in tree)


class FrozenRecipe:
    """Carry over schedule decisions; specialize GEMM extents and access modes per shape."""

    def __init__(self, recipe, cap, disable_fast=False):
        self.template = recipe
        self.cap = cap
        self.disable_fast = disable_fast
        self.compiled = {}
        self.usage = Counter()

    def specialize(self, dims, layout):
        steps = []
        fast = []
        for s in self.template["steps"]:
            l, r = s["left"], s["right"]
            a = p.matrix(s["left_axes"], layout[l], *s["left_matrix_axes"], dims)
            b = p.matrix(s["right_axes"], layout[r], *s["right_matrix_axes"], dims)
            axes = s["output_axes"]
            step = p.Step(s["mask"], l, r, a, b, axes, tuple(dims[i] for i in axes))
            layout[step.mask] = axes
            steps.append(step)
            if (not self.disable_fast and step.mask in self.template["rank7_masks"]
                    and p.rank_available(step)):
                fast.append(step.mask)
        caches = tuple(self.template["cached_masks"])
        _, dynamic = p.partition(steps, caches)
        eligible = p.packable(dynamic, caches, fast)
        packed = tuple(mask for mask in self.template["prepacked_input_masks"] if mask in eligible)
        peak = p.footprint(steps, caches, fast, packed)
        if peak > self.cap:
            return None
        return p.Plan(tree_bits(self.template["tree"]), tuple(steps), caches, tuple(fast),
                      packed, 0., 0., peak)

    def __call__(self, fixed, theta, reuse):
        operands = {**fixed, "theta": theta}
        dims, layout = p.leaf_shapes(operands)
        key = (tuple(sorted(dims.items())), tuple(layout.items()))
        if key not in self.compiled:
            self.compiled[key] = self.specialize(dims, dict(layout))
        plan = self.compiled[key]
        self.usage["bonds_seen"] += 1
        if plan is None:
            self.usage["workspace_fallback_bonds"] += 1
            return None
        executor = p.PreparedPlan(plan, operands, self.cap)
        original = executor.apply
        dynamic_fast = sum(step.mask in plan.fast for step in executor.run)
        self.usage["prepared_bonds"] += 1
        self.usage["dynamic_rank7_bonds"] += int(dynamic_fast > 0)
        self.usage["setup_rank7_products"] += len(plan.fast)-dynamic_fast

        def apply(array):
            self.usage["matvecs"] += 1
            self.usage["rank7_matvecs"] += int(dynamic_fast > 0)
            self.usage["dynamic_rank7_products"] += dynamic_fast
            return original(array)

        executor.apply = apply
        return executor


def read_templates():
    files = {"joint": ("ising_plans_t1.json", "joint"),
             "forced": ("ising_forced_t1.json", "forced_rank7")}
    templates, digests = {}, {}
    for name, (filename, arm) in files.items():
        data = (ROOT / "results" / filename).read_bytes()
        entry = json.loads(data)
        templates[name] = entry["arms"][arm]["plan"]
        digests[filename] = hashlib.sha256(data).hexdigest()
    if templates["joint"]["rank7_masks"] or not templates["forced"]["rank7_masks"]:
        raise ValueError("The frozen one-thread Ising experiment has unexpected kernel choices.")
    return templates, digests


def solve_arm(arm, templates, sites, chi, sweeps):
    factory = None
    if arm in ("joint", "forced", "matched_classical"):
        source = "joint" if arm == "joint" else "forced"
        factory = FrozenRecipe(templates[source], 256 * 2**20, disable_fast=arm=="matched_classical")
    charge = arm == "tenpy_charge_combined"
    result = run("heisenberg", sites=sites, chi=chi, sweeps=sweeps, threads=1,
                 symmetry=charge, combine=charge or arm == "tenpy_dense_combined", plan_factory=factory)
    result["arm"] = arm
    if factory:
        result["recipe_use"] = dict(factory.usage)
        result["distinct_shape_layout_plans"] = len(factory.compiled)
    return result


def comparisons(blocks, fixed_sweeps=False, active_sweep=False):
    pairs = [("tenpy_charge_combined","joint"), ("tenpy_charge_combined","forced"),
             ("tenpy_dense","joint"), ("tenpy_dense","forced"), ("matched_classical","forced"),
             ("joint","forced"), ("tenpy_charge_combined","matched_classical"),
             ("matched_classical","joint")]
    if "tenpy_dense_combined" in blocks[0]:
        pairs = [("tenpy_dense_combined", "joint")]
    draws = np.random.default_rng(7091).integers(0, len(blocks), (20000,len(blocks)))
    result = {}
    for baseline, proposed in pairs:
        ratios = []
        for block in blocks:
            if active_sweep:
                a = block[baseline]["trajectory"][2]["seconds"]-block[baseline]["trajectory"][1]["seconds"]
                b = block[proposed]["trajectory"][2]["seconds"]-block[proposed]["trajectory"][1]["seconds"]
            elif fixed_sweeps:
                a, b = block[baseline]["seconds"], block[proposed]["seconds"]
            else:
                a = block[baseline]["seconds_to_absolute_energy_error"][TARGET]
                b = block[proposed]["seconds_to_absolute_energy_error"][TARGET]
            if a is None or b is None:
                break
            ratios.append(a / b)
        if len(ratios) != len(blocks):
            result[f"{baseline}/{proposed}"] = {"status": "target not reached in every pair"}
            continue
        logs = np.log(ratios)
        ci = np.exp(np.quantile(logs[draws].mean(axis=1), [.025,.975]))
        result[f"{baseline}/{proposed}"] = {"paired_ratios": ratios,
            "geomean_speedup": float(np.exp(logs.mean())), "paired_bootstrap_95pct": ci.tolist()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--dense-combined-check", action="store_true",
                        help="Pair the frozen classical recipe with TeNPy's symmetry-free combined control.")
    parser.add_argument("--usage-only", action="store_true",
                        help="Record rank-seven call counts at each sweep of one held-out solve.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    logging.getLogger("tenpy").setLevel(logging.ERROR)
    templates, hashes = read_templates()
    if args.usage_only:
        result = solve_arm("forced", templates, 100, 32, 3)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
        return
    # Warm the common libraries and both schedule paths outside the benchmark.
    arms = ("tenpy_dense_combined", "joint") if args.dense_combined_check else ARMS
    tiny = [solve_arm(arm,templates,6,27,2) for arm in arms]
    small_energies = [r["energy_expectation"] for r in tiny]
    if max(small_energies)-min(small_energies) > 1e-6:
        raise ArithmeticError(f"Small-chain arm disagreement: {small_energies}")
    blocks = []
    order_seed = 28177 if args.dense_combined_check else 28174
    rng = random.Random(order_seed)
    out = {"workload":"held-out 100-site spin-1 Heisenberg, chi 32, three sweeps",
           "threads":1, "threshold_absolute_energy_error":float(TARGET),
           "order_seed":order_seed, "bootstrap_seed":7091, "training_artifact_sha256":hashes,
           "small_warmup_energies":dict(zip(arms,small_energies)), "blocks":blocks}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for index in range(args.repeats):
        order = list(arms)
        rng.shuffle(order)
        block = {}
        for arm in order:
            block[arm] = solve_arm(arm,templates,100,32,3)
            print(index+1, arm, block[arm]["seconds_to_absolute_energy_error"][TARGET], flush=True)
        blocks.append(block)
        out["comparisons"] = comparisons(blocks)
        out["fixed_three_sweep_comparisons"] = comparisons(blocks, fixed_sweeps=True)
        out["third_sweep_diagnostic"] = comparisons(blocks, active_sweep=True)
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
