"""Check that the background neighbors of the earlier background-negative term are the first ones of the residual
graph's (supervisor report, section 4.1): for every target point, the k_B = 15 nearest background points used by xi_B
(method/xi_b.py: knn_indices on the data as passed, float32) form the same set as the first 15 of the k_loc = 30
used by the residual graph (method/residual_graph.py: knn_indices after a float64 cast). Exact Euclidean search, raw
features, MNIST-on-grass 0/1 seeds 0-5 (dataset SHA-256 checked). For each target where the sets differ, records the
exact distance gap between the swapped background points (a near-tie broken differently by float32 and float64
rounding gives a tiny gap). Also records each search's time.

    python scripts/neighbor_set_check.py      # on the cluster, one thread
Output: results/neighbor_set_check/check.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.knn import knn_indices  # noqa: E402
from common.repro import environment_info  # noqa: E402
from scripts.bsgraph_phase1 import load  # noqa: E402

K_LOC, K_B = 30, 15
OUT = ROOT / "results" / "neighbor_set_check"


def check(seed):
    X_T, X_B, _ = load(seed)
    t0 = time.perf_counter()
    res = knn_indices(np.asarray(X_T, np.float64), K_LOC, Y=np.asarray(X_B, np.float64))  # as residual_graph
    t1 = time.perf_counter()
    xib = knn_indices(X_T, K_B, Y=X_B)  # as xi_b.background_neighbor_overlaps
    t2 = time.perf_counter()
    first = res[:, :K_B]
    same_set = np.array([set(a) == set(b) for a, b in zip(first, xib)])
    T64, B64 = np.asarray(X_T, np.float64), np.asarray(X_B, np.float64)
    mismatches = []
    for i in np.flatnonzero(~same_set):  # exact distances (direct differences) of the points swapped at the boundary
        d = np.sqrt(((B64 - T64[i]) ** 2).sum(axis=1))
        only_res, only_xib = sorted(set(first[i]) - set(xib[i])), sorted(set(xib[i]) - set(first[i]))
        gap = float(abs(max(d[only_res]) - min(d[only_xib])))
        mismatches.append({"target": int(i), "only_residual_first15": [int(j) for j in only_res],
                           "only_xi_b": [int(j) for j in only_xib], "abs_distance_gap": gap,
                           "relative_distance_gap": gap / float(np.sort(d)[K_B - 1])})
    return {"seed": seed, "n_targets": len(X_T), "rows_same_set": int(same_set.sum()),
            "rows_same_order": int((first == xib).all(axis=1).sum()), "mismatches": mismatches,
            "time_s": {"residual_search_k30": t1 - t0, "xi_b_search_k15": t2 - t1}}


def main():
    rows = [check(s) for s in range(6)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps({"rows": rows, "all_sets_identical": all(
        r["rows_same_set"] == r["n_targets"] for r in rows), "environment": environment_info()}, indent=2))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
