# Conway's 99-graph: a 14-regular graph satisfying 3811 / 4950 constraints (76.99%)

**TL;DR.** This repository contains an explicit 14-regular graph on 99 vertices that satisfies
**3811 of the 4950** constraints of a strongly regular graph `srg(99, 14, 1, 2)` (Conway's 99-graph),
i.e. **76.99%**. As far as we could find, the best previously published value is
**3795 / 4950 = 76.67%** (Thakkar & Severini, *A Forced-Structure Reduction and Verifiable Bounds for
Conway's 99-Graph*, arXiv:2608.11211, v3, Nov 2026). The graph is in `graphs/` and can be checked in a few seconds
with `python verify.py` (standard library only).

> **This does NOT solve Conway's 99-graph problem.** Existence of `srg(99,14,1,2)` remains open.
> The result is a small improvement (+16 constraints) on the best known *partial* construction.

> **AI disclosure.** The search was carried out by AI agents: a multi-agent "swarm" of Google Gemini 4 models running in
> Google Antigravity on the author's PC, coordinated with Anthropic's Claude (literature search, strategy, independent
> verification, extra GPU/CP-SAT experiments on Google Colab). The human author (Doğukan Agar, 2nd-year EE student,
> İstanbul Medeniyet University) directed the project but is not a specialist in algebraic graph theory.
> Please treat this as an AI-assisted computational result and verify it yourself.

## The score

Same metric as arXiv:2608.11211 (the "CAISc" score): for a symmetric 0/1 matrix `A` (zero diagonal) on 99 vertices

* 99 **degree** constraints: `deg(v) = 14`;
* 4851 **pair** constraints, one per unordered pair `{i,j}`: if adjacent they must have exactly **1** common neighbour (λ = 1),
  otherwise exactly **2** (μ = 2).

Score = number of satisfied constraints, out of 4950. A score of 4950 would be a Conway 99-graph.

| graph (`graphs/`) | deg OK | λ OK (/693) | μ OK (/4158) | total | % |
|---|---|---|---|---|---|
| `conway99_3811` (**this result**, no symmetry) | 99 | 330 | 3382 | **3811** | **76.99** |
| `conway99_3795_z11` (Z/11-invariant, re-discovery of the published value) | 99 | 330 | 3366 | 3795 | 76.67 |
| `conway99_3762_z33` (Z/33-invariant) | 99 | 396 | 3267 | 3762 | 76.00 |

Published reference points (arXiv:2608.11211): circulant graphs on Z/99 are provably capped at 68.0%; human-designed
local searches 69.43%; AlphaEvolve 70.73%; Bouchet's Z/33 graph 75.33%; Z/33 → order-11 orbit tabu 76.67%.

```
$ python verify.py graphs/conway99_3811_edges.txt
edges=693  degree-14 vertices=99/99  lambda-ok edges=330/693  mu-ok non-edges=3382/4158
TOTAL SCORE = 3811/4950 = 76.9899%
```
SHA-256 of `graphs/conway99_3811_edges.txt`: `011f75edd3a11263cf1a3486289e94a073be40d2dcbb6e7e8760d2f25c3cd4de`.

## How it was found

1. **Literature-guided restart.** The pipeline of arXiv:2608.11211 was re-implemented: tabu search over the 147
   pair-orbits of a fixed-point-free **Z/33** action (3 orbits of 33 vertices), with degree-preserving pair-orbit swaps.
   This reached **3762 (76.00%)** — above the paper's own Z/33 stage (3696) and Bouchet's 3729.
2. **Order-11 subgroup.** From the best Z/33 graph, tabu over the 441 pair-orbits of the order-11 subgroup reached
   **3795 (76.67%)**, matching the published record.
3. **Symmetry breaking (new step).** Since an actual `srg(99,14,1,2)` cannot have an automorphism of order 11
   (Wilbrink 1984; Behbahani–Lam 2011), the final stage drops all symmetry and runs an exact-evaluation tabu search with
   degree-preserving 2-switches (4-vertex edge switches) starting from the 3795 graph. Within 19 iterations / 16 s it
   reached **3811**. Log: `logs/stage3_switch.log`.

Code (as produced by the agents, lightly organised): `code/orbit_tabu.py` (stages 1–2), `code/stage3_switch.py`
(stage 3), `code/build_bouchet.py`, `code/verify_full.py`.

## What we also tried (all ≤ 3811)

Exhaustive depth-2 and depth-3 2-switch neighbourhoods of the 3811 graph contain **no improving** move; a plateau walk
found only 11 distinct graphs of score 3811 (within Hamming distance 40). Kempe/Lin–Kernighan-type chains,
ruin-and-recreate, path relinking between elites, AGL(1,11)-twisted inter-block matchings, CP-SAT LNS in Z/11 orbit
space, GPU parallel tempering / late-acceptance (4096 chains, several λ-weightings), a 231-triple partial-linear-space
formulation (λ = 1 by construction; only ~52%), exact-compatible symmetries Z/2 (one fixed point), Z/3 (fixed triangle or
fixed-point-free with t₃ ∈ {6, 27}), Z/9, Z3×Z3 (61–69%), Frobenius 11:5 (60%), and a Douglas–Rachford spectral projection
(35%). Observation: every score above ~70% we know of comes from graphs with Z/33 / order-11 structure — a symmetry that a
true Conway graph cannot have — so the partial-score frontier may say little about existence.

## Files
* `graphs/*_edges.txt` — edge lists `{u, v}`, vertices 1..99 (Epoch AI / FrontierMath submission format).
* `graphs/*_adjacency.txt` — 99 lines of 99 characters `0/1`.
* `verify.py` — dependency-free verifier. `code/`, `logs/` — search code and logs.

## References
* A. Thakkar, S. Severini, *A Forced-Structure Reduction and Verifiable Bounds for Conway's 99-Graph*, arXiv:2608.11211.
* M. Behbahani, C. Lam, *Strongly regular graphs with non-trivial automorphisms*, Discrete Math. 311 (2011).
* A. A. Makhnev, I. M. Minakova, *On automorphisms of strongly regular graphs with parameters λ=1, μ=2*, Discrete Math. Appl. 14 (2004).
* P. G. Cesarz, A. J. Woldar, *On the automorphism group of a putative Conway 99-graph*, Algebraic Combinatorics 8 (2025).
* H. A. Wilbrink, *On the (99,14,1,2) strongly regular graph* (1984).

License: CC BY 4.0 for data, MIT for code.
