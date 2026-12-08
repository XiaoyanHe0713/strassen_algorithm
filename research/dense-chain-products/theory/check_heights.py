"""Exact integer audit of the split-height theorem and a descriptive T4 comparison."""
from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path
from statistics import median


@lru_cache(None)
def trees(i, j):
    if j == i + 1:
        return (i,)
    return tuple((l, r) for k in range(i+1, j)
                 for l in trees(i, k) for r in trees(k, j))


def exponents(tree, height):
    """Return the local-to-root variation coefficient exponent at each split."""
    out = [None] * (len(height)-2)

    def visit(t):
        if isinstance(t, int):
            return t, t+1
        i, k = visit(t[0])
        mid, j = visit(t[1])
        assert mid == k
        a, b, c = height[i], height[k], height[j]
        out[k-1] = a + abs(b-a) + abs(c-b) + c
        return i,j

    assert visit(tree) == (0,len(height)-1)
    return out


def centered(m):
    h = m//2
    tree = (h-1,h)
    for offset in range(1,h):
        tree = ((h-1-offset,tree),h+offset)
    return tree


def min_tree(height, i, j):
    if i+1 == j:
        return i
    k = min(range(i+1,j),key=height.__getitem__)
    return min_tree(height,i,k),min_tree(height,k,j)


def structural_audit():
    count = total_trees = 0
    for m in (2,4,6,8):
        for signs in product((-1,1),repeat=m):
            h = [0]
            for step in signs:
                h.append(h[-1]+step)
            if h[-1] or min(h)<0:
                continue
            target = [2*z for z in h[1:-1]]
            for t in trees(0,m):
                assert all(a>=b for a,b in zip(exponents(t,h),target))
                total_trees += 1
            assert exponents(min_tree(h,0,m),h) == target
            count += 1
    return count,total_trees


def budget_audit():
    h=[0,1,2,3,4,3,2,1,0]
    targets=[4**(2*z) for z in h[1:-1]]
    assert exponents(centered(8),h)==[2*z for z in h[1:-1]]
    best=[None]*8
    count=0
    for t in trees(0,8):
        weights=[4**z for z in exponents(t,h)]
        for b in range(8):
            for wide in combinations(range(7),b):
                # Coefficients in units of eta_H, with eta_L / eta_H = 2^29.
                value=(2**29)*sum(weights)-(2**29-1)*sum(weights[i] for i in wide)
                best[b]=value if best[b] is None else min(best[b],value)
                count+=1
    targets.sort(reverse=True)
    assert best==[sum(targets[:b])+2**29*sum(targets[b:]) for b in range(8)]
    return count,targets


def archived_comparison(path):
    data=json.loads(path.read_text())
    labels=data["tree_labels"]
    assert len(labels)==429
    results=[]
    for family,h in (("clustered",[0,1,2,3,4,3,2,1,0]),
                     ("alternating",[0,1,0,1,0,1,0,1,0]),
                     ("unbalanced_subspace",[0,1,2,3,4,3,2,1,0])):
        # Componentwise equality identifies the minimizers for every s>1.
        target = [2*z for z in h[1:-1]]
        chosen=[i for i,t in enumerate(labels) if exponents(t,h)==target]
        first=labels.index(json.loads(json.dumps(min_tree(h,0,8))))
        for n in (512,1024):
            rows=[r for r in data["trials"] if r["n"]==n and r["family"]==family]
            assert len(rows)==3
            case_results=[]
            for row in rows:
                err=row["errors"]
                minerr=min(err)
                optimum=min(err[i] for i in chosen)
                case_results.append(dict(seed=row["seed"],best_measured=minerr,
                    best_among_model_minimizers=optimum,
                    median_among_model_minimizers=median(err[i] for i in chosen),
                    leftmost_minimizer_over_oracle=err[first]/minerr,
                    best_among_minimizers_over_oracle=optimum/minerr))
            results.append(dict(family=family,n=n,minimizing_trees=len(chosen),cases=case_results))
    return results


def observed_widths(path):
    data=json.loads(path.read_text())
    out=[]
    for row in data["trials"]:
        family=row["spec"]["family"]
        if family not in ("clustered","unbalanced_subspace"):
            continue
        keys=["center32"]+[f"core{b}" for b in range(1,7)]
        errors=[median(row["methods"][key]["error"]) for key in keys]
        gains=[a/b for a,b in zip(errors,errors[1:])]
        out.append(dict(family=family,n=row["n"],seed=row["spec"]["seed"],
                        gains=gains,odd_greater=all(gains[i]>gains[i+1] for i in (0,2,4))))
    assert len(out)==12
    return out


if __name__=="__main__":
    bridges,number=structural_audit()
    assignments,weights=budget_audit()
    parent=Path(__file__).resolve().parent.parent
    print(json.dumps(dict(nonnegative_bridges=bridges,bridge_tree_pairs=number,
        precision_assignments=assignments,optimal_weights=weights,
        t4=archived_comparison(parent/"results"/"trees-t4.json"),
        width_comparison=observed_widths(parent/"results"/"confirm-t4.json")),indent=2))
