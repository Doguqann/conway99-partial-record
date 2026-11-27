#!/usr/bin/env python3
"""Standalone verifier for Conway 99-graph partial scores.

Score = (#vertices of degree 14) + (#unordered pairs {i,j} that satisfy the srg(99,14,1,2) condition),
out of 99 + 4851 = 4950 constraints (same metric as Thakkar & Severini, arXiv:2608.11211).
A pair is satisfied iff (adjacent and exactly 1 common neighbour) or (non-adjacent and exactly 2).

Usage:  python verify.py graphs/conway99_3811_edges.txt
Accepts an edge list with one "{u, v}" (1-indexed) per line, or a 99-line 0/1 adjacency file.
Requires only the Python standard library.
"""
import sys, re

def load(path):
    lines = [l.strip() for l in open(path) if l.strip()]
    A = [[0] * 99 for _ in range(99)]
    if len(lines) == 99 and all(set(l) <= {'0', '1'} and len(l) == 99 for l in lines):
        for i, l in enumerate(lines):
            for j, ch in enumerate(l):
                A[i][j] = int(ch)
    else:
        for l in lines:
            u, v = map(int, re.findall(r'\d+', l))
            A[u - 1][v - 1] = A[v - 1][u - 1] = 1
    return A

def main(path):
    A = load(path)
    assert all(A[i][j] == A[j][i] for i in range(99) for j in range(99)), 'not symmetric'
    assert all(A[i][i] == 0 for i in range(99)), 'self-loop'
    nbr = [set(j for j in range(99) if A[i][j]) for i in range(99)]
    deg_ok = sum(len(nbr[i]) == 14 for i in range(99))
    lam_ok = mu_ok = 0
    for i in range(99):
        for j in range(i + 1, 99):
            c = len(nbr[i] & nbr[j])
            if A[i][j] and c == 1: lam_ok += 1
            if not A[i][j] and c == 2: mu_ok += 1
    edges = sum(len(s) for s in nbr) // 2
    total = deg_ok + lam_ok + mu_ok
    print(f'edges={edges}  degree-14 vertices={deg_ok}/99  lambda-ok edges={lam_ok}/{edges}  '
          f'mu-ok non-edges={mu_ok}/{4851 - edges}')
    print(f'TOTAL SCORE = {total}/4950 = {100 * total / 4950:.4f}%')

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'graphs/conway99_3811_edges.txt')
