# The Pareto transition for sequential superlinear attachment with fixed edge count

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
For sequential superlinear preferential attachment with replacement, immediate degree updates, fixed out-degree $m \ge 1$, attachment weights $w(d + 1)^p$ ($p > 1$), and independent Pareto fitnesses $\mathbb{P}(W > x) = x^{-q}$ ($x \ge 1, q > 0$), we prove that almost surely:
- If $q(p - 1) > 1$, exactly one vertex attains infinite limiting received degree.
- If $q(p - 1) \le 1$, every fixed vertex has finite limiting received degree, while both the maximum degree and every maximizing label diverge to infinity.

The transition is independent of $m$ and extends to fixed degree offsets $w(d + a)^p$ ($a \ge 1$), resolving Open Problem 8 of Aletti et al. (2023) including the critical boundary $q(p - 1) = 1$.

## Repository Contents
- `main.tex` / `main.pdf` — Complete manuscript with full proofs, vector figures, symbol table, and provenance-backed AI disclosure.
- `figures/` — Vector PDF figures (`fig1_phase_diagram_pareto.pdf`, `fig2_inverse_moment_and_clocks.pdf`, `fig3_exact_small_n_and_audit.pdf`).
- `explore.py` — Exact finite-kernel arithmetic, inverse-moment checks, coupling checks, and seeded empirical leader trajectories.
- `independent_audit.py` — Independent verification of primitive-ownership disjointness (5460 addresses), segment constants, Mellin formula, and diagnostic counterexamples.

## Reproducibility
```bash
python explore.py
python independent_audit.py
pdflatex main.tex && pdflatex main.tex
```
