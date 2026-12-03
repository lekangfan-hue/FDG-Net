# Phase A2 — Statistical Validation Simulation Report

Simulated clustered experiments (`120` trials per check, `10 seeds × 8 Condition Groups/seed`):

| Validation Check | Observed Value | Target / Criterion | Status |
|---|---:|---:|---|
| $H_0$ Zero-Effect Type I Error Rate ($\alpha=0.05$) | `0.0333` | $\approx 0.05$ ($\le 0.10$) | PASS |
| $H_1$ Known-Effect Power ($\Delta = 0.15$) | `1.0000` | $> 0.80$ | PASS |
| Hierarchical 95% CI Empirical Coverage | `0.9500` | $\approx 0.95$ ($\in [0.88, 0.99]$) | PASS |
| `format_p_value(0.0005)` (no `p=0.000`) | `p < 0.001` | `p < 0.001` | PASS |

**Gate A Verdict**: PASSED — both Oracle MC convergence and the corrected hierarchical statistical protocol are verified and ready for Phase B.
