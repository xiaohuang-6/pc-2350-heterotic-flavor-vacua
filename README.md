# PC-2350 — Fixing the vacuum inputs for quark flavor in free-fermionic heterotic models

This repository contains a **partial result** toward OpenRSI Physics Commons problem **`PC-2350`** (`PC-002350`): *"Fixing the vacuum inputs for quark flavor in free-fermionic heterotic models."*

## Status & honest scope

The full problem remains **open**: no known free-fermionic $\mathbb{Z}_2 \times \mathbb{Z}_2$ heterotic string vacuum dynamically stabilizes both the dilaton $S$ and all quark-flavor singlet VEVs into a phenomenologically viable Minkowski/de Sitter vacuum that predicts quark masses and the CKM matrix from first principles. This status is restated as open in Faraggi (`arXiv:2605.04800v2`, 15 May 2026) and for the parallel heterotic line-bundle program in Constantin et al. (`arXiv:2507.03076v1`, 3 Jul 2025).

Executing the problem card's first-step program on **Faraggi Model 1** (`Phys. Lett. B` 278 (1992) 131; `hep-th/9208023v1`; `hep-ph/9301261v1`; `hep-ph/9306235v1`), combined with a structural audit of `arXiv:2507.03076v1` and worldsheet moduli projection (`hep-th/0504016v2`; `arXiv:2306.16443v2`), this package delivers:

1. **Theorem 1 — Worldsheet Charge Algebra, Anomaly Structure & Flat-Direction Moduli Space (`data/results_t1.json`).** Exact verification of the orthogonal $U(1)^6$ rotation (`Tr(Q_A) = 180`, $\xi_{\mathrm{FI}} = 15 c_0$, $\sqrt{c_0}/M = \alpha_U = 1/(4\pi\,\mathrm{Re}\,S)$), gauge invariance of $W_3$ and nonrenormalizable quark terms, exact disproof and unique repair of the printed Cabibbo solution (`Eq. (24a)/(24c)` $\to |V_2|^2 = |\bar{V}_3|^2 = 2c_0$, $|\Phi_1^+|^2 = |\bar{\Phi}_1^+|^2 = \frac{4}{3}t$, $t \ge \frac{9}{4}$), exact verification of the 3-generation CKM flat direction (`Eq. (29)`), unbroken $U_H = 5 U_7 + U_8$ (`rank(Q) = 7`), collinear $SU(3)_H \to SU(2)_H$ $D$-flatness, Jacobian rank `3`, and exact residual flat-direction count (**10** complex moduli on the aligned slice, **11** on the full $SU(3)_H$ slice, including unconstrained $\xi_1, \xi_2$).
2. **Theorem 2 — Hidden-Sector `SU(5)_H × SU(3)_H` Gaugino Condensation & Racetrack Stabilization (`data/results_t2.json`).** Exact hidden matter counting ($SU(5)_H$: $N_f = 4 \to 3$, $b_0 = 11 \to 12$; $SU(3)_H$: $N_f = 7 \to 6$, $b_0 = 2 \to 3$; unbroken $SU(2)_H$ with 6 pairs: $b_0 = 0$), exact SymPy proof of the single-condensate runaway no-go ($V'(s) = -d^2(2as+1)(4a^2s^2+1)e^{-2as}/(2s^2) < 0$), certified 80-dps Arb two-condensate racetrack solutions (proving $c_2/c_1 \approx 1.19 \times 10^{16}$ for $(b_1,b_2)=(12,6)$ and $3.26 \times 10^8$ for $(15,9)$, while $c_2/c_1 = 1$ yields non-perturbative $\alpha_U \in [2.14, 4.62]$), and exact threshold coupling of $(\xi_1, \xi_2)$ to the hidden scales ($\partial \ln W_{\mathrm{ADS}}/\partial \ln \xi_1 = 1/2$ for $N_f = 3$, $1/5$ for pure $SU(5)_H$).
3. **Theorem 3 — Quark Mass Matrices, CKM Sensitivity & Texture Obstructions (`data/results_t3.json`).** High-precision 80-dps bi-unitary diagonalization across $\alpha_U \in [1/30, 1/10]$ with exact logarithmic elasticities at $\alpha_U = 1/24$ ($\partial\ln|V_{ub}|/\partial\ln\alpha_U = 4.009$, $\partial\ln|V_{td}|/\partial\ln\alpha_U = 3.890$, $\partial\ln|V_{cb}|/\partial\ln\alpha_U = 1.996$, $\partial\ln|V_{us}|/\partial\ln\alpha_U = 1.898$), unitarity/Gram audits of published `Eqs. (34), (36)` (and `arXiv:2605.04800v2 Eq. (4)`), Fritzsch non-Hermiticity obstruction, and exact `Eq. (40)` $m_u = 0$ determinant proofs.
4. **Theorem 4 — Heterotic Line-Bundle Benchmark Audit (`arXiv:2507.03076v1`, `data/results_t4.json`).** Trace-free and $S(U(1)^5)$ charge verification, rank-2 $\det(\Lambda^u) = 0$, 80-dps SVDs for Models 1 and 2 on $X_{6770}/\mathbb{Z}_2$ (surfacing $m_u = 21.72\,\mathrm{MeV}$ in Model 1 and $3.33\,\mathrm{MeV}$ in Model 2 vs PDG $2.16\,\mathrm{MeV}$, plus the descending-vs-ascending SVD labeling reversal), and parameter-budget comparison ($50\text{–}80$ free parameters vs $13$ SM flavor observables).
5. **Theorem 5 — Asymmetric Boundary Conditions & Untwisted Moduli Projection (`data/results_t5.json`).** Exact $\mathbb{Z}_2^3$ parity audit across all 12 block-diagonal (and all 36 general) untwisted Thirring moduli $h_{ij}$: Model 1 projects out **12/12** geometric moduli (`0` surviving), cleanly separating geometric moduli stabilization from the remaining unfixed dilaton $S$, flat-direction singlets, $(\xi_1, \xi_2)$, and worldsheet correlator coefficients.
6. **Dynamic primary-source audit (`data/audit_report.json`).** `12` `checked_by_calculation` entries (`9` dynamically flagged, `3` within tolerance; zero hardcoded booleans) and `10` `manual_reading_only` entries.

## Repository layout

- `src/prove_theorems.py` — SymPy 1.14.0 + 80-dps `python-flint` 0.9.0 Arb + 80-dps `mpmath` 1.4.1 derivations for Theorems 1–5
- `src/audit_literature.py` — Dynamic literature audit generator (zero hardcoded booleans)
- `src/heterotic_check.cpp` — Zero-dependency ISO C++17 (`-O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror`) independent cross-check engine
- `verify.sh` / `verify.py` — Refuses `python3 -O` / `PYTHONOPTIMIZE=1`, verifies byte-identical C++17 rebuild, manifest SHA-256 digests, machine-epsilon cross-checks, hygiene (`PYC_COUNT=0`, `LEAK_HITS=0`), and `28/28` adversarial tamper tests
- `data/` — Deterministic JSON/CSV theorem, audit, and C++17 outputs
- `proof.md` — Full mathematical derivations and tables
- `log.md` — Chronological build and bug-catch log
- `trace/events.jsonl` — Redacted `pc-trace/1` provenance log
- `manifest.json` — SHA-256 manifest of repository files

## Reproduction

```bash
./verify.sh
```

No PDFs, `.tex` sources, or private backups are redistributed. Code is licensed under Apache-2.0; text and data under CC BY 4.0.
