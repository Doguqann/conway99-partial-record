#!/usr/bin/env python3
"""Independent strict verifier for Conway's 99-graph problem: srg(99, 14, 1, 2).

Usage:
    python verify.py <file.npy|.txt|.json> [--n 99 --k 14 --lam 1 --mu 2] [--json]
    python verify.py --self-test

Import API:
    from verify import verify_srg, load_adjacency
    res = verify_srg(A, n=99, k=14, lam=1, mu=2)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def load_adjacency(path: str | Path) -> np.ndarray:
    """Load an adjacency matrix from .npy, .npz, .txt/.csv, or .json."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Candidate file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p, allow_pickle=False)
    elif suffix == ".npz":
        data = np.load(p, allow_pickle=False)
        for key in ("A", "adj", "adjacency", "arr_0"):
            if key in data:
                arr = data[key]
                break
        else:
            keys = list(data.keys())
            if not keys:
                raise ValueError(f"Empty .npz archive: {p}")
            arr = data[keys[0]]
    elif suffix in (".txt", ".csv", ".dat"):
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Empty text file: {p}")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if "," in lines[0]:
            arr = np.loadtxt(lines, delimiter=",")
        elif " " in lines[0] or "\t" in lines[0]:
            arr = np.loadtxt(lines)
        else:
            # Dense 0101... rows without spaces
            arr = np.array([[int(ch) for ch in ln] for ln in lines], dtype=np.int64)
    elif suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            for key in ("A", "adj", "adjacency", "matrix"):
                if key in obj:
                    obj = obj[key]
                    break
            else:
                raise ValueError(f"JSON dict missing adjacency key ('A'/'adj'/'adjacency'/'matrix'): {p}")
        arr = np.asarray(obj)
    else:
        raise ValueError(f"Unsupported file extension '{suffix}'. Expected .npy, .npz, .txt, .csv, or .json.")

    return np.asarray(arr)


def verify_srg(
    A: Any,
    n: int = 99,
    k: int = 14,
    lam: int = 1,
    mu: int = 2,
) -> dict[str, Any]:
    """Strictly verify whether adjacency matrix A is srg(n, k, lam, mu).

    Returns a dictionary containing validity flags, exact satisfaction counts,
    percentages, L2 energies, and detailed violation breakdowns.
    """
    arr = np.asarray(A)
    total_pairs = n * (n - 1) // 2
    total_constraints = n + total_pairs
    errors: list[str] = []

    if arr.ndim != 2 or arr.shape != (n, n):
        errors.append(f"Invalid shape {arr.shape}, expected ({n}, {n})")

    if not errors:
        if np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)):
                errors.append("Matrix contains NaN or Inf values")
        elif not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.bool_)):
            errors.append(f"Unsupported dtype {arr.dtype}; expected binary integer/bool matrix")

    if not errors:
        is_binary = bool(np.all((arr == 0) | (arr == 1)))
        if not is_binary:
            errors.append("Matrix contains entries outside {0, 1}")

    if not errors:
        A_int = arr.astype(np.int64, copy=False)
        diag_nonzero = int(np.count_nonzero(np.diag(A_int)))
        if diag_nonzero > 0:
            errors.append(f"Diagonal has {diag_nonzero} non-zero entries (self-loops forbidden)")
        if not np.array_equal(A_int, A_int.T):
            asym = int(np.count_nonzero(A_int != A_int.T)) // 2
            errors.append(f"Matrix is not symmetric ({asym} asymmetric entry pairs)")
    else:
        A_int = None

    if errors or A_int is None:
        return {
            "status": "FAIL",
            "valid_simple_graph": False,
            "is_100_percent": False,
            "errors": errors,
            "n": n,
            "k": k,
            "lam": lam,
            "mu": mu,
            "edge_count": 0,
            "target_edges": n * k // 2,
            "degree_ok": 0,
            "degree_viol": n,
            "deg_min": None,
            "deg_max": None,
            "total_pairs": total_pairs,
            "pairs_ok": 0,
            "pairs_viol": total_pairs,
            "adj_pairs": 0,
            "adj_ok": 0,
            "adj_viol": 0,
            "nonadj_pairs": 0,
            "nonadj_ok": 0,
            "nonadj_viol": 0,
            "pair_score_pct": 0.0,
            "total_score_pct": 0.0,
            "l2_deg_energy": None,
            "l2_pair_energy": None,
            "l2_adj_energy": None,
            "l2_nonadj_energy": None,
            "l2_total_energy": None,
            "adj_cn_hist": {},
            "nonadj_cn_hist": {},
        }

    # Exact degree check
    degrees = A_int.sum(axis=1, dtype=np.int64)
    deg_diff = degrees - k
    degree_ok = int(np.count_nonzero(deg_diff == 0))
    degree_viol = n - degree_ok
    l2_deg_energy = int(np.sum(deg_diff * deg_diff, dtype=np.int64))
    edge_count = int(degrees.sum() // 2)

    # Exact common-neighbor check using int64 matmul
    C = A_int @ A_int
    iu = np.triu_indices(n, k=1)
    adj_upper = A_int[iu]
    cn_upper = C[iu]

    adj_mask = adj_upper == 1
    nonadj_mask = ~adj_mask

    adj_cn = cn_upper[adj_mask]
    nonadj_cn = cn_upper[nonadj_mask]

    adj_pairs = int(adj_cn.size)
    nonadj_pairs = int(nonadj_cn.size)

    adj_diff = adj_cn - lam
    nonadj_diff = nonadj_cn - mu

    adj_ok = int(np.count_nonzero(adj_diff == 0))
    nonadj_ok = int(np.count_nonzero(nonadj_diff == 0))
    adj_viol = adj_pairs - adj_ok
    nonadj_viol = nonadj_pairs - nonadj_ok

    pairs_ok = adj_ok + nonadj_ok
    pairs_viol = total_pairs - pairs_ok

    l2_adj_energy = int(np.sum(adj_diff * adj_diff, dtype=np.int64))
    l2_nonadj_energy = int(np.sum(nonadj_diff * nonadj_diff, dtype=np.int64))
    l2_pair_energy = l2_adj_energy + l2_nonadj_energy
    l2_total_energy = l2_deg_energy + l2_pair_energy

    pair_score_pct = 100.0 * pairs_ok / total_pairs
    total_score_pct = 100.0 * (degree_ok + pairs_ok) / total_constraints

    is_100 = (degree_ok == n) and (pairs_ok == total_pairs)

    adj_vals, adj_counts = np.unique(adj_cn, return_counts=True)
    nonadj_vals, nonadj_counts = np.unique(nonadj_cn, return_counts=True)
    adj_cn_hist = {int(v): int(c) for v, c in zip(adj_vals, adj_counts)}
    nonadj_cn_hist = {int(v): int(c) for v, c in zip(nonadj_vals, nonadj_counts)}

    return {
        "status": "PASS" if is_100 else "FAIL",
        "valid_simple_graph": True,
        "is_100_percent": bool(is_100),
        "errors": [],
        "n": n,
        "k": k,
        "lam": lam,
        "mu": mu,
        "edge_count": edge_count,
        "target_edges": n * k // 2,
        "degree_ok": degree_ok,
        "degree_viol": degree_viol,
        "deg_min": int(degrees.min()),
        "deg_max": int(degrees.max()),
        "total_pairs": total_pairs,
        "pairs_ok": pairs_ok,
        "pairs_viol": pairs_viol,
        "adj_pairs": adj_pairs,
        "adj_ok": adj_ok,
        "adj_viol": adj_viol,
        "nonadj_pairs": nonadj_pairs,
        "nonadj_ok": nonadj_ok,
        "nonadj_viol": nonadj_viol,
        "pair_score_pct": round(pair_score_pct, 6),
        "total_score_pct": round(total_score_pct, 6),
        "l2_deg_energy": l2_deg_energy,
        "l2_pair_energy": l2_pair_energy,
        "l2_adj_energy": l2_adj_energy,
        "l2_nonadj_energy": l2_nonadj_energy,
        "l2_total_energy": l2_total_energy,
        "adj_cn_hist": adj_cn_hist,
        "nonadj_cn_hist": nonadj_cn_hist,
    }


def make_paley9() -> np.ndarray:
    """Construct Paley(9) = K3 x K3 = srg(9, 4, 1, 2)."""
    A = np.zeros((9, 9), dtype=np.uint8)
    for i in range(9):
        r1, c1 = divmod(i, 3)
        for j in range(i + 1, 9):
            r2, c2 = divmod(j, 3)
            if r1 == r2 or c1 == c2:
                A[i, j] = 1
                A[j, i] = 1
    return A


def run_self_test() -> bool:
    """Run positive (Paley-9) and negative verification tests."""
    all_ok = True
    P9 = make_paley9()

    # 1. Positive test: Paley-9 = srg(9, 4, 1, 2)
    r_pos = verify_srg(P9, n=9, k=4, lam=1, mu=2)
    pos_ok = (
        r_pos["valid_simple_graph"]
        and r_pos["is_100_percent"]
        and r_pos["status"] == "PASS"
        and r_pos["degree_ok"] == 9
        and r_pos["pairs_ok"] == 36
        and r_pos["pair_score_pct"] == 100.0
        and r_pos["total_score_pct"] == 100.0
        and r_pos["l2_total_energy"] == 0
    )
    print(
        f"[TEST 1: Paley-9 srg(9,4,1,2) PASS] ok={pos_ok} "
        f"deg={r_pos['degree_ok']}/9 pairs={r_pos['pairs_ok']}/36 "
        f"pair_pct={r_pos['pair_score_pct']:.2f}% total_pct={r_pos['total_score_pct']:.2f}% "
        f"L2={r_pos['l2_total_energy']}"
    )
    all_ok &= pos_ok

    # 2. Negative test: single flipped edge (breaks degree & pairs)
    A_flip = P9.copy()
    A_flip[0, 1] = 0
    A_flip[1, 0] = 0
    r_flip = verify_srg(A_flip, n=9, k=4, lam=1, mu=2)
    flip_ok = (
        r_flip["valid_simple_graph"]
        and (not r_flip["is_100_percent"])
        and r_flip["status"] == "FAIL"
        and r_flip["degree_ok"] == 7
        and r_flip["pairs_ok"] < 36
        and r_flip["pair_score_pct"] < 100.0
        and r_flip["total_score_pct"] < 100.0
        and r_flip["l2_total_energy"] > 0
    )
    print(
        f"[TEST 2: Flipped edge FAIL] ok={flip_ok} "
        f"deg={r_flip['degree_ok']}/9 pairs={r_flip['pairs_ok']}/36 "
        f"pair_pct={r_flip['pair_score_pct']:.2f}% total_pct={r_flip['total_score_pct']:.2f}% "
        f"L2={r_flip['l2_total_energy']}"
    )
    all_ok &= flip_ok

    # 3. Negative test: 4-regular non-SRG (broken common neighbors, all degrees == 4)
    # 2-switch on P9: remove edges (0,1) and (4,5), add edges (0,4) and (1,5)
    # Vertices: 0=(0,0), 1=(0,1), 4=(1,1), 5=(1,2)
    # Check non-edges: (0,4) non-edge, (1,5) non-edge; edges: (0,1) edge, (4,5) edge.
    A_reg = P9.copy()
    A_reg[0, 1] = A_reg[1, 0] = 0
    A_reg[4, 5] = A_reg[5, 4] = 0
    A_reg[0, 4] = A_reg[4, 0] = 1
    A_reg[1, 5] = A_reg[5, 1] = 1
    r_reg = verify_srg(A_reg, n=9, k=4, lam=1, mu=2)
    reg_ok = (
        r_reg["valid_simple_graph"]
        and (not r_reg["is_100_percent"])
        and r_reg["status"] == "FAIL"
        and r_reg["degree_ok"] == 9
        and r_reg["pairs_ok"] < 36
        and r_reg["l2_deg_energy"] == 0
        and r_reg["l2_pair_energy"] > 0
    )
    print(
        f"[TEST 3: Regular non-SRG (2-switch) FAIL] ok={reg_ok} "
        f"deg={r_reg['degree_ok']}/9 pairs={r_reg['pairs_ok']}/36 "
        f"pair_pct={r_reg['pair_score_pct']:.2f}% total_pct={r_reg['total_score_pct']:.2f}% "
        f"L2_pair={r_reg['l2_pair_energy']}"
    )
    all_ok &= reg_ok

    # 4. Negative test: asymmetric matrix
    A_asym = P9.copy()
    A_asym[0, 1] = 0
    r_asym = verify_srg(A_asym, n=9, k=4, lam=1, mu=2)
    asym_ok = (
        (not r_asym["valid_simple_graph"])
        and (not r_asym["is_100_percent"])
        and r_asym["status"] == "FAIL"
        and r_asym["pair_score_pct"] == 0.0
        and r_asym["total_score_pct"] == 0.0
    )
    print(f"[TEST 4: Asymmetric FAIL] ok={asym_ok} errors={r_asym['errors']}")
    all_ok &= asym_ok

    # 5. Negative test: non-zero diagonal (self-loop)
    A_diag = P9.copy()
    A_diag[0, 0] = 1
    r_diag = verify_srg(A_diag, n=9, k=4, lam=1, mu=2)
    diag_ok = (
        (not r_diag["valid_simple_graph"])
        and (not r_diag["is_100_percent"])
        and r_diag["status"] == "FAIL"
        and r_diag["pair_score_pct"] == 0.0
    )
    print(f"[TEST 5: Self-loop FAIL] ok={diag_ok} errors={r_diag['errors']}")
    all_ok &= diag_ok

    # 6. Negative test: non-binary entry
    A_nb = P9.astype(np.int64).copy()
    A_nb[0, 1] = A_nb[1, 0] = 2
    r_nb = verify_srg(A_nb, n=9, k=4, lam=1, mu=2)
    nb_ok = (
        (not r_nb["valid_simple_graph"])
        and (not r_nb["is_100_percent"])
        and r_nb["status"] == "FAIL"
        and r_nb["pair_score_pct"] == 0.0
    )
    print(f"[TEST 6: Non-binary FAIL] ok={nb_ok} errors={r_nb['errors']}")
    all_ok &= nb_ok

    # 7. Negative test: wrong shape
    r_shape = verify_srg(P9, n=99, k=14, lam=1, mu=2)
    shape_ok = (
        (not r_shape["valid_simple_graph"])
        and (not r_shape["is_100_percent"])
        and r_shape["status"] == "FAIL"
    )
    print(f"[TEST 7: Wrong shape FAIL] ok={shape_ok} errors={r_shape['errors']}")
    all_ok &= shape_ok

    print(f"\nSELF-TEST RESULT: {'ALL PASSED' if all_ok else 'FAILED'}")
    return all_ok


def format_report(res: dict[str, Any], source: str | None = None) -> str:
    lines = []
    header = f"SRG({res['n']}, {res['k']}, {res['lam']}, {res['mu']}) Verification"
    if source:
        header += f" — {source}"
    lines.append(header)
    lines.append("-" * len(header))
    lines.append(f"Status           : {res['status']} (100%={res['is_100_percent']}, valid_simple_graph={res['valid_simple_graph']})")
    if not res["valid_simple_graph"]:
        lines.append(f"Errors           : {'; '.join(res['errors'])}")
        lines.append(f"Pair Score       : 0.0000% (0/{res['total_pairs']})")
        lines.append(f"Total Score      : 0.0000% (0/{res['n'] + res['total_pairs']})")
        return "\n".join(lines)

    total_constraints = res["n"] + res["total_pairs"]
    lines.append(
        f"Edges            : {res['edge_count']} / {res['target_edges']} target"
    )
    lines.append(
        f"Degrees OK       : {res['degree_ok']} / {res['n']} "
        f"(viol={res['degree_viol']}, min={res['deg_min']}, max={res['deg_max']}, L2_deg={res['l2_deg_energy']})"
    )
    lines.append(
        f"Pairs OK         : {res['pairs_ok']} / {res['total_pairs']} "
        f"(viol={res['pairs_viol']}, L2_pair={res['l2_pair_energy']})"
    )
    lines.append(
        f"  Adjacent (lam={res['lam']})    : {res['adj_ok']} / {res['adj_pairs']} "
        f"(viol={res['adj_viol']}, L2={res['l2_adj_energy']}, hist={res['adj_cn_hist']})"
    )
    lines.append(
        f"  Non-adj  (mu={res['mu']})     : {res['nonadj_ok']} / {res['nonadj_pairs']} "
        f"(viol={res['nonadj_viol']}, L2={res['l2_nonadj_energy']}, hist={res['nonadj_cn_hist']})"
    )
    lines.append(f"Pair Score (%)   : {res['pair_score_pct']:.4f}% ({res['pairs_ok']}/{res['total_pairs']})")
    lines.append(
        f"Total Score (%)  : {res['total_score_pct']:.4f}% "
        f"({res['degree_ok'] + res['pairs_ok']}/{total_constraints})"
    )
    lines.append(f"Total L2 Energy  : {res['l2_total_energy']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strict verifier for srg(n, k, lam, mu).")
    parser.add_argument("file", nargs="?", help="Path to adjacency matrix (.npy, .npz, .txt, .csv, .json)")
    parser.add_argument("--n", type=int, default=99, help="Number of vertices (default: 99)")
    parser.add_argument("--k", type=int, default=14, help="Target regularity degree (default: 14)")
    parser.add_argument("--lam", type=int, default=1, help="Target common neighbors for adjacent pairs (default: 1)")
    parser.add_argument("--mu", type=int, default=2, help="Target common neighbors for non-adjacent pairs (default: 2)")
    parser.add_argument("--json", action="store_true", help="Output result as JSON")
    parser.add_argument("--self-test", action="store_true", help="Run built-in Paley-9 and negative self-tests")

    args = parser.parse_args(argv)

    if args.self_test:
        ok = run_self_test()
        return 0 if ok else 1

    if not args.file:
        parser.error("Provide a candidate file path or --self-test.")

    try:
        A = load_adjacency(args.file)
    except Exception as exc:
        print(f"ERROR loading {args.file}: {exc}", file=sys.stderr)
        return 2

    res = verify_srg(A, n=args.n, k=args.k, lam=args.lam, mu=args.mu)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(format_report(res, source=args.file))
    return 0


if __name__ == "__main__":
    sys.exit(main())
