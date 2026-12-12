# dem_size group: data-layer summary of the sampling-size scan

> 2026-11-19. v2 equal-budget protocol; the nested conditioning points + fixed evaluation set protocol is **not from the same source** as the per-field independent splits of the other groups, so absolute values must not be compared across groups.

## 1. Coverage and checks

- 36 (window, n) tasks completed: windows D1_loess, D2_qilian, D3_nemount, D4_shills; n levels 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192.
- Raw table 288 rows x 30 columns; 360 per-K candidate rows; 0 non-finite; 0 protocol inconsistencies.
- Evaluation and conditioning points are disjoint at every n (asserted per task by the runner); fixed evaluation set `rng_e=9000+si`, nested prefix `2027+100*split`.

## 2. Fixed evaluation-set RMSE (mean of four windows, smaller is better)

| n | Mat | Mat_prime | Mats | Mats_prime | IsoS | IsoS_prime | AniS | AniS_prime | Constant baseline | Effective lag count |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.94593 | 0.93763 | 0.92728 | 0.93004 | 1.10447 | 0.96676 | 0.91504 | 0.94987 | 1.03493 | 92–125 |
| 64 | 0.85885 | 0.80428 | 0.86461 | 0.80662 | 1.06026 | 0.80302 | 0.81398 | 0.81593 | 1.00235 | 392–436 |
| 128 | 0.73246 | 0.63759 | 0.69168 | 0.67726 | 0.78453 | 0.66831 | 0.65048 | 0.64998 | 0.99966 | 1365–1522 |
| 256 | 0.68726 | 0.52625 | 0.57243 | 0.52996 | 0.55154 | 0.51392 | 0.52569 | 0.50922 | 0.99712 | 2857–2960 |
| 512 | 0.55923 | 0.43301 | 0.47933 | 0.38963 | 0.40684 | 0.39049 | 0.40272 | 0.38403 | 0.99821 | 3132–3275 |
| 1024 | 0.48145 | 0.30677 | 0.34407 | 0.29650 | 0.30036 | 0.29739 | 0.30618 | 0.29260 | 0.99638 | 3132–3275 |
| 2048 | 0.41817 | 0.23715 | 0.24291 | 0.22024 | 0.22278 | 0.21794 | 0.21834 | 0.21236 | 0.99627 | 3132–3275 |
| 4096 | 0.34444 | 0.18635 | 0.18859 | 0.16794 | 0.16391 | 0.16257 | 0.16631 | 0.16272 | 0.99618 | 3132–3275 |
| 8192 | 0.27046 | 0.14690 | 0.12042 | 0.12468 | 0.11912 | 0.11790 | 0.11992 | 0.11815 | 0.99618 | 3132–3275 |

## 3. Variogram errors under three conventions (mean of four windows, no conversion)

| n | emp_dev_ref (noise floor) | Mat eps_emp / eps_ref | Mat_prime eps_emp / eps_ref | Mats eps_emp / eps_ref | Mats_prime eps_emp / eps_ref | IsoS eps_emp / eps_ref | IsoS_prime eps_emp / eps_ref | AniS eps_emp / eps_ref | AniS_prime eps_emp / eps_ref |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 0.7900 | 0.8546 / 0.2162 | 0.8545 / 0.2468 | 0.8366 / 0.2159 | 0.8472 / 0.2135 | 0.8558 / 0.2370 | 0.8653 / 0.2213 | 0.8469 / 0.2019 | 0.8623 / 0.2242 |
| 64 | 0.8817 | 1.2547 / 0.2494 | 1.2694 / 0.2003 | 1.2478 / 0.2330 | 1.2639 / 0.2077 | 1.2629 / 0.2788 | 1.2800 / 0.2223 | 1.2563 / 0.2165 | 1.2658 / 0.2226 |
| 128 | 0.9582 | 1.0050 / 0.1134 | 1.0081 / 0.0982 | 0.9997 / 0.1159 | 1.0049 / 0.1097 | 1.0094 / 0.1778 | 1.0160 / 0.1569 | 1.0044 / 0.1210 | 1.0087 / 0.1089 |
| 256 | 0.8142 | 0.6881 / 0.1102 | 0.6898 / 0.1145 | 0.6824 / 0.0973 | 0.6836 / 0.0934 | 0.6960 / 0.1489 | 0.6963 / 0.1471 | 0.6859 / 0.1089 | 0.6872 / 0.1027 |
| 512 | 0.3680 | 0.3510 / 0.0829 | 0.3597 / 0.1050 | 0.3443 / 0.0726 | 0.3461 / 0.0761 | 0.3798 / 0.1459 | 0.3796 / 0.1419 | 0.3520 / 0.0887 | 0.3532 / 0.0871 |
| 1024 | 0.1757 | 0.1796 / 0.0684 | 0.2061 / 0.1117 | 0.1683 / 0.0523 | 0.1701 / 0.0505 | 0.2208 / 0.1424 | 0.2202 / 0.1391 | 0.1801 / 0.0785 | 0.1814 / 0.0779 |
| 2048 | 0.0822 | 0.1002 / 0.0618 | 0.1376 / 0.1074 | 0.0819 / 0.0346 | 0.0842 / 0.0366 | 0.1593 / 0.1359 | 0.1584 / 0.1364 | 0.1026 / 0.0650 | 0.1046 / 0.0661 |
| 4096 | 0.0394 | 0.0711 / 0.0607 | 0.1153 / 0.1067 | 0.0438 / 0.0308 | 0.0475 / 0.0343 | 0.1439 / 0.1362 | 0.1427 / 0.1357 | 0.0723 / 0.0620 | 0.0744 / 0.0635 |
| 8192 | 0.0167 | 0.0615 / 0.0598 | 0.1073 / 0.1052 | 0.0286 / 0.0264 | 0.0337 / 0.0317 | 0.1373 / 0.1365 | 0.1363 / 0.1355 | 0.0615 / 0.0601 | 0.0641 / 0.0626 |

## 4. K selected by Mats / Mats' at each n (available per window)

| n | Window | Mats selected K | Mats' selected K |
|---|---|---|---|
| 32 | D1_loess | 6 | 4 |
| 32 | D2_qilian | 6 | 3 |
| 32 | D3_nemount | 6 | 5 |
| 32 | D4_shills | 4 | 4 |
| 64 | D1_loess | 4 | 3 |
| 64 | D2_qilian | 6 | 4 |
| 64 | D3_nemount | 4 | 6 |
| 64 | D4_shills | 5 | 6 |
| 128 | D1_loess | 4 | 6 |
| 128 | D2_qilian | 6 | 5 |
| 128 | D3_nemount | 6 | 6 |
| 128 | D4_shills | 4 | 4 |
| 256 | D1_loess | 6 | 4 |
| 256 | D2_qilian | 4 | 6 |
| 256 | D3_nemount | 6 | 5 |
| 256 | D4_shills | 6 | 6 |
| 512 | D1_loess | 4 | 6 |
| 512 | D2_qilian | 4 | 5 |
| 512 | D3_nemount | 4 | 4 |
| 512 | D4_shills | 6 | 6 |
| 1024 | D1_loess | 4 | 4 |
| 1024 | D2_qilian | 4 | 5 |
| 1024 | D3_nemount | 6 | 6 |
| 1024 | D4_shills | 5 | 6 |
| 2048 | D1_loess | 6 | 6 |
| 2048 | D2_qilian | 4 | 5 |
| 2048 | D3_nemount | 5 | 5 |
| 2048 | D4_shills | 4 | 6 |
| 4096 | D1_loess | 6 | 6 |
| 4096 | D2_qilian | 4 | 4 |
| 4096 | D3_nemount | 6 | 6 |
| 4096 | D4_shills | 6 | 6 |
| 8192 | D1_loess | 6 | 6 |
| 8192 | D2_qilian | 4 | 6 |
| 8192 | D3_nemount | 4 | 6 |
| 8192 | D4_shills | 6 | 6 |

## 5. Signs and interpretation

- `eps_emp` uses the weights w_n of that n (in-sample representational capacity); `eps_ref` uses fixed w_ref against the full-window reference variogram (the same ruler across n); `emp_dev_ref` is the noise floor of the empirical variogram map itself. The three have different denominators / references and are not added or converted by division.
- The leave-one-out set of `loocv_rmse` changes with n, so absolute values **must not be compared across n**.
- Decisions always refer back to the absolute accuracy of `rmse_eval` on the fixed evaluation set; `paired_imp` / `absolute_imp` are relative RMSE changes (negative = more accurate).

