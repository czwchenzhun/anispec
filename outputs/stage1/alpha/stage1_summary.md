# Data-layer summary of the alpha ablation

> 2026-11-19. The AniS family uses a single starting point and one convergence criterion while sweeping alpha; **the formal printed numbers at the two ends alpha=1.0 / 0.7 come from the capacity-decision main table (best of 2 starting points)**, and this table serves only to show the ablation trend.

## 1. Protocol and checks

- Fields: S3_cross (synthetic, n_loocv=400) and D1_loess (DEM, n_loocv=600); mean over 3 disjoint splits.
- Alpha grid 0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0; common `floor=0.02·Var(z)`; lr=4e-2; `chunk=400, max_chunks=12, tol=2e-3`.
- Merged table `raw_alpha.csv` has 14 rows; 0 non-finite cells.

## 2. Results per alpha (both fields side by side, smaller is better)

| Field | alpha | L_WLS | L_joint | eps_ref | eps_emp | LOOCV RMSE | Kriging RMSE | tau^2 | Steps |
|---|---|---|---|---|---|---|---|---|---|
| D1_loess | 0.0 | 185.657516 | 130.028381 | — | 10.69122 | 0.47649 | 0.23713 | 0.10367 | 1200 |
| D1_loess | 0.1 | 0.035685 | 0.093932 | — | 0.14822 | 0.47942 | 0.24727 | 0.02001 | 1200 |
| D1_loess | 0.3 | 0.020275 | 0.084074 | — | 0.11172 | 0.48264 | 0.24850 | 0.02001 | 1200 |
| D1_loess | 0.5 | 0.019112 | 0.083485 | — | 0.10847 | 0.48341 | 0.24586 | 0.02002 | 1200 |
| D1_loess | 0.7 | 0.018267 | 0.083325 | — | 0.10605 | 0.48490 | 0.24200 | 0.02002 | 1200 |
| D1_loess | 0.9 | 0.016965 | 0.084219 | — | 0.10220 | 0.49106 | 0.24131 | 0.02002 | 1600 |
| D1_loess | 1.0 | 0.016279 | 0.093447 | — | 0.10011 | 0.52298 | 0.25726 | 0.02662 | 1600 |
| S3_cross | 0.0 | 80.774780 | 56.543385 | 9.06953 | 8.87129 | 0.05885 | 0.00900 | 0.02001 | 1600 |
| S3_cross | 0.1 | 0.027352 | 0.021552 | 0.23301 | 0.16325 | 0.08955 | 0.01877 | 0.02001 | 1600 |
| S3_cross | 0.3 | 0.025299 | 0.020258 | 0.22434 | 0.15700 | 0.09218 | 0.01860 | 0.02001 | 1600 |
| S3_cross | 0.5 | 0.024152 | 0.019686 | 0.22463 | 0.15340 | 0.09626 | 0.01886 | 0.02001 | 1600 |
| S3_cross | 0.7 | 0.022562 | 0.019269 | 0.22778 | 0.14827 | 0.10763 | 0.02134 | 0.02001 | 1600 |
| S3_cross | 0.9 | 0.021955 | 0.019578 | 0.23077 | 0.14626 | 0.11846 | 0.02689 | 0.02001 | 1600 |
| S3_cross | 1.0 | 0.021814 | 0.020304 | 0.23256 | 0.14579 | 0.12954 | 0.03385 | 0.02004 | 1600 |

## 3. Endpoint recomputation (from the raw table, not from figure reading)

- **D1_loess**: `L_WLS` at alpha=0 is **10163.7 times** that at alpha=0.7, and `eps_gamma_emp` is **100.8 times** (variogram-scale distortion), yet `rmse_eval` is 0.23713 vs 0.24200 at alpha=0.7 (better); `Loocv_rmse` 0.47649 vs 0.48490.
- **S3_cross**: `L_WLS` at alpha=0 is **3580.1 times** that at alpha=0.7, and `eps_gamma_emp` is **59.8 times** (variogram-scale distortion), yet `rmse_eval` is 0.00900 vs 0.02134 at alpha=0.7 (better); `Loocv_rmse` 0.05885 vs 0.10763.

## 4. Numerical audit of the alpha=0 endpoint (conclusion: not a floating-point artefact, but a degenerate solution)

Audit script `_stage1_alpha0_diag.py`, log `alpha0_diag_log.txt`: with one fixed set of training parameters, the K / k0 of the kriging system are cast to float64 and solved independently with `numpy.linalg.solve`, plus two scale controls. **The audit uses only the first 256 evaluation points of split 0**, so its RMSE is not from the same source as the full three-split mean in section 2 and must not be compared directly; the audit only decides whether the numbers are genuine and produces no printed numbers.


**Mechanism**: at alpha=0 only the leave-one-out prediction term remains in the loss, so the variogram scale is completely unconstrained; the spectral weights inflate until tau^2/C(0) approaches zero, and kriging degenerates into nearly noiseless exact interpolation. On smooth synthetic fields this incidentally improves interpolation accuracy, while on real DEM fields it yields no stable gain.
Two independent controls (shrinking the covariance to the alpha=0.7 sill, or fixing the covariance and enlarging tau^2 tenfold) both bring RMSE back to the alpha=0.7 level, showing that the deciding factor is the **relative nugget**, not the absolute scale or the spectral shape.

**Printed interpretation**: alpha=0 is a degenerate solution with a distorted variogram scale and cannot be used as evidence that "joint calibration works" or "the spectral representation is superior"; the alpha-ablation section of the main text must report this anomaly honestly with the mechanism above, and alpha=0 is excluded from model comparison. This is the other side of the paper's "good variogram fit != good prediction".

