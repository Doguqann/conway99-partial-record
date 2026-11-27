#!/usr/bin/env python3
"""Materialize Adrien Bouchet's exact Z/33 graph (3729/4950 = 75.3333%) from arXiv:2608.11211v3."""

from __future__ import annotations

import os
import numpy as np
from verify import verify_srg, format_report
from s2_orbit_tabu import build_orbit_tables, expand_x_to_adj99


def build_bouchet_z33():
    """Construct Bouchet's Z/33 graph (3 orbits of 33) and its 147-bit orbit vector."""
    m = 33
    q, V, var_id, va, vb, vs = build_orbit_tables(m)
    x = np.zeros(V, dtype=np.uint8)

    # S_00 = {+-4, +-5, +-8, +-11}
    for d in (4, 5, 8, 11):
        x[var_id[0, 0, d]] = 1
    # S_11 = S_22 = {+-1, +-7, +-10, +-13}
    for a in (1, 2):
        for d in (1, 7, 10, 13):
            x[var_id[a, a, d]] = 1
    # S_01 = {0, 14, 31}
    for s in (0, 14, 31):
        x[var_id[0, 1, s]] = 1
    # S_02 = {12, 26, 28}
    for s in (12, 26, 28):
        x[var_id[0, 2, s]] = 1
    # S_12 = {26, 30, 31}
    for s in (26, 30, 31):
        x[var_id[1, 2, s]] = 1

    A = expand_x_to_adj99(x, m, va, vb, vs)
    return A, x


def main():
    os.makedirs("candidates", exist_ok=True)
    A, x = build_bouchet_z33()
    res = verify_srg(A)
    print(format_report(res, source="Bouchet Z/33 (arXiv:2608.11211v3)"))
    assert res["valid_simple_graph"]
    assert res["degree_ok"] == 99
    assert res["degree_ok"] + res["pairs_ok"] == 3729, f"Expected 3729, got {res['degree_ok'] + res['pairs_ok']}"
    assert res["adj_ok"] == 429 and res["nonadj_ok"] == 3201

    out_A = "candidates/s2_bouchet_z33_75p3333.npy"
    out_x = "candidates/s2_bouchet_z33_75p3333_x_m33.npy"
    if not os.path.exists(out_A):
        np.save(out_A, A)
        np.save(out_x, x)
        print(f"[SAVED] {out_A} and {out_x}")
    else:
        print(f"[EXISTS] {out_A} (not overwritten)")


if __name__ == "__main__":
    main()
