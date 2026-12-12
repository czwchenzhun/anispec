# Data-layer summary: dem_windows group

> 2026-11-19. v2 equal-budget protocol; data-layer numbers only, no changes to main text / supplement / figures.

## 1. Coverage and checks

- 24 completed tasks / 576 rows x 34 columns in the raw table; 240 per-K candidate rows.
- 0 non-finite cells; 0 protocol inconsistencies; maximum difference between independent CSV recomputation and JSON 2.43e-06 (rounding from keeping 8 decimals in the CSV numeric columns, not a protocol drift).
- 3 disjoint splits per task; `eps_gamma_ref` is empty for DEM fields (no ground-truth variogram).
- Every summary in this file is recomputed on the fly from the merged raw CSV; no hard-coded conclusions.

## 2. Per-task three-split means (RMSE, smaller is better)

| Task | Mat | Mat_prime | Mats | Mats_prime | IsoS | IsoS_prime | AniS | AniS_prime | Constant baseline |
|---|---|---|---|---|---|---|---|---|---|
| D1_loess_w0 | 0.44264 | 0.26453 | 0.26309 | 0.24891 | 0.21072 | 0.21069 | 0.20664 | 0.19318 | 1.00233 |
| D1_loess_w1 | 0.46698 | 0.28091 | 0.30353 | 0.27454 | 0.26493 | 0.25439 | 0.25831 | 0.26714 | 0.99562 |
| D1_loess_w2 | 0.45038 | 0.27370 | 0.26005 | 0.28393 | 0.23776 | 0.22349 | 0.22879 | 0.23029 | 1.00327 |
| D1_loess_w3 | 0.60789 | 0.30830 | 0.29993 | 0.33936 | 0.31635 | 0.29755 | 0.29456 | 0.32077 | 1.00682 |
| D1_loess_w4 | 0.51517 | 0.26674 | 0.32573 | 0.24353 | 0.25270 | 0.24888 | 0.25686 | 0.24198 | 1.00200 |
| D1_loess_w5 | 0.57345 | 0.37324 | 0.36473 | 0.33807 | 0.31098 | 0.29866 | 0.28911 | 0.31224 | 0.98941 |
| D2_qilian_w10 | 0.20934 | 0.13915 | 0.18400 | 0.13252 | 0.12656 | 0.13208 | 0.13202 | 0.13104 | 1.00693 |
| D2_qilian_w11 | 0.27703 | 0.12391 | 0.14481 | 0.11665 | 0.11404 | 0.11630 | 0.12830 | 0.12686 | 1.00074 |
| D2_qilian_w6 | 0.19365 | 0.15483 | 0.14626 | 0.15091 | 0.13207 | 0.13066 | 0.13376 | 0.14140 | 1.00964 |
| D2_qilian_w7 | 0.24354 | 0.12166 | 0.11709 | 0.11416 | 0.10393 | 0.10358 | 0.12114 | 0.10889 | 0.98901 |
| D2_qilian_w8 | 0.17983 | 0.09837 | 0.09881 | 0.09516 | 0.08700 | 0.10481 | 0.09613 | 0.10024 | 1.00542 |
| D2_qilian_w9 | 0.27604 | 0.15845 | 0.13653 | 0.13422 | 0.12049 | 0.12023 | 0.14751 | 0.12431 | 1.00266 |
| D3_nemount_w12 | 0.34630 | 0.16179 | 0.21102 | 0.16537 | 0.15102 | 0.14690 | 0.14983 | 0.14384 | 0.99686 |
| D3_nemount_w13 | 0.25939 | 0.15184 | 0.18650 | 0.14261 | 0.13041 | 0.12666 | 0.13838 | 0.13339 | 0.99721 |
| D3_nemount_w14 | 0.31373 | 0.15030 | 0.14962 | 0.13906 | 0.13130 | 0.13497 | 0.13487 | 0.14707 | 1.01839 |
| D3_nemount_w15 | 0.31541 | 0.12388 | 0.13159 | 0.12764 | 0.12354 | 0.12240 | 0.13209 | 0.13305 | 1.00082 |
| D3_nemount_w16 | 0.31283 | 0.14817 | 0.18729 | 0.18996 | 0.14649 | 0.14033 | 0.15522 | 0.15817 | 0.99954 |
| D3_nemount_w17 | 0.17133 | 0.12590 | 0.16977 | 0.13107 | 0.11858 | 0.13638 | 0.12282 | 0.13255 | 1.01045 |
| D4_shills_w18 | 0.35178 | 0.21053 | 0.21309 | 0.19537 | 0.19098 | 0.18530 | 0.19616 | 0.19719 | 0.99668 |
| D4_shills_w19 | 0.27828 | 0.20518 | 0.14946 | 0.15229 | 0.15097 | 0.14197 | 0.15360 | 0.14847 | 0.99888 |
| D4_shills_w20 | 0.33034 | 0.30724 | 0.20571 | 0.18357 | 0.18084 | 0.18826 | 0.20317 | 0.19015 | 1.01177 |
| D4_shills_w21 | 0.22977 | 0.17563 | 0.15926 | 0.13585 | 0.13060 | 0.14568 | 0.14145 | 0.14148 | 1.00355 |
| D4_shills_w22 | 0.29953 | 0.12368 | 0.14819 | 0.12265 | 0.11346 | 0.10708 | 0.12332 | 0.10820 | 0.99755 |
| D4_shills_w23 | 0.28254 | 0.16236 | 0.17534 | 0.16145 | 0.14399 | 0.14235 | 0.15451 | 0.15399 | 1.00621 |

## 3. Cross-task summary (recomputed with the task as the unit)

**Sign convention**: `paired_imp` / `absolute_imp` are **relative RMSE changes** `100×(model−reference)/reference`, **negative means more accurate** (as stated in the kernel comments). "Better" in this section compares RMSE directly and is not inferred from percentages. The two conventions have different denominators, are reported side by side, and are not converted by division.

| Model | RMSE median | Median RMSE change vs Mat (%) | Median RMSE change vs constant baseline (%) | Tasks better than Mat | Tasks better than AniS' |
|---|---|---|---|---|---|
| Mat | 0.30618 | +0.000 | -69.584 | 0/24 | 0/24 |
| Mat_prime | 0.16012 | -41.999 | -84.031 | 24/24 | 6/24 |
| Mats | 0.17967 | -39.778 | -82.150 | 24/24 | 3/24 |
| Mats_prime | 0.15160 | -44.445 | -84.903 | 24/24 | 8/24 |
| IsoS | 0.13803 | -49.382 | -86.304 | 24/24 | 18/24 |
| IsoS_prime | 0.14115 | -50.715 | -85.907 | 24/24 | 17/24 |
| AniS | 0.14867 | -47.925 | -85.129 | 24/24 | 12/24 |
| AniS_prime | 0.14545 | -47.904 | -85.565 | 24/24 | 0/24 |

## 4. Factor decomposition (each effect divided by its own reference; no addition, no conversion)

**The sign is opposite to section 3**: here `100×(control−model)/control`, **positive means the spectral framework / joint calibration is better**. The two conventions must not be mixed.

| Task | conv_wls | conv_joint | AniS | AniS' | Spectral effect, WLS side (%) | Spectral effect, joint side (%) | Calibration effect, AniS family (%) |
|---|---|---|---|---|---|---|---|
| D1_loess_w0 | 0.21072 | 0.21069 | 0.20664 | 0.19318 | +1.936 | +8.311 | +6.513 |
| D1_loess_w1 | 0.26493 | 0.25439 | 0.25831 | 0.26714 | +2.498 | -5.010 | -3.417 |
| D1_loess_w2 | 0.23776 | 0.22349 | 0.22879 | 0.23029 | +3.772 | -3.045 | -0.654 |
| D1_loess_w3 | 0.29993 | 0.29755 | 0.29456 | 0.32077 | +1.792 | -7.804 | -8.899 |
| D1_loess_w4 | 0.25270 | 0.24353 | 0.25686 | 0.24198 | -1.646 | +0.634 | +5.792 |
| D1_loess_w5 | 0.31098 | 0.29866 | 0.28911 | 0.31224 | +7.033 | -4.548 | -8.003 |
| D2_qilian_w10 | 0.12656 | 0.13208 | 0.13202 | 0.13104 | -4.308 | +0.789 | +0.743 |
| D2_qilian_w11 | 0.11404 | 0.11630 | 0.12830 | 0.12686 | -12.500 | -9.073 | +1.124 |
| D2_qilian_w6 | 0.13207 | 0.13066 | 0.13376 | 0.14140 | -1.279 | -8.218 | -5.708 |
| D2_qilian_w7 | 0.10393 | 0.10358 | 0.12114 | 0.10889 | -16.561 | -5.129 | +10.109 |
| D2_qilian_w8 | 0.08700 | 0.09516 | 0.09613 | 0.10024 | -10.498 | -5.340 | -4.273 |
| D2_qilian_w9 | 0.12049 | 0.12023 | 0.14751 | 0.12431 | -22.421 | -3.394 | +15.723 |
| D3_nemount_w12 | 0.15102 | 0.14690 | 0.14983 | 0.14384 | +0.789 | +2.081 | +3.998 |
| D3_nemount_w13 | 0.13041 | 0.12666 | 0.13838 | 0.13339 | -6.117 | -5.317 | +3.607 |
| D3_nemount_w14 | 0.13130 | 0.13497 | 0.13487 | 0.14707 | -2.724 | -8.968 | -9.043 |
| D3_nemount_w15 | 0.12354 | 0.12240 | 0.13209 | 0.13305 | -6.927 | -8.706 | -0.727 |
| D3_nemount_w16 | 0.14649 | 0.14033 | 0.15522 | 0.15817 | -5.961 | -12.714 | -1.899 |
| D3_nemount_w17 | 0.11858 | 0.12590 | 0.12282 | 0.13255 | -3.572 | -5.281 | -7.920 |
| D4_shills_w18 | 0.19098 | 0.18530 | 0.19616 | 0.19719 | -2.714 | -6.416 | -0.526 |
| D4_shills_w19 | 0.14946 | 0.14197 | 0.15360 | 0.14847 | -2.773 | -4.575 | +3.340 |
| D4_shills_w20 | 0.18084 | 0.18357 | 0.20317 | 0.19015 | -12.348 | -3.584 | +6.407 |
| D4_shills_w21 | 0.13060 | 0.13585 | 0.14145 | 0.14148 | -8.308 | -4.145 | -0.023 |
| D4_shills_w22 | 0.11346 | 0.10708 | 0.12332 | 0.10820 | -8.690 | -1.047 | +12.257 |
| D4_shills_w23 | 0.14399 | 0.14235 | 0.15451 | 0.15399 | -7.306 | -8.176 | +0.339 |

Cross-task medians: spectral effect, WLS side -3.940%, joint side -5.070%; calibration effect of the AniS family +0.158%.

## 5. K selected by Mats / Mats' (available per task)

| Task | Mats selected K | Mats' selected K |
|---|---|---|
| D1_loess_w0 | 5 | 5 |
| D1_loess_w1 | 6 | 6 |
| D1_loess_w2 | 5 | 5 |
| D1_loess_w3 | 4 | 5 |
| D1_loess_w4 | 6 | 4 |
| D1_loess_w5 | 6 | 6 |
| D2_qilian_w10 | 6 | 4 |
| D2_qilian_w11 | 5 | 5 |
| D2_qilian_w6 | 6 | 5 |
| D2_qilian_w7 | 4 | 6 |
| D2_qilian_w8 | 6 | 5 |
| D2_qilian_w9 | 4 | 6 |
| D3_nemount_w12 | 6 | 4 |
| D3_nemount_w13 | 6 | 6 |
| D3_nemount_w14 | 4 | 4 |
| D3_nemount_w15 | 5 | 6 |
| D3_nemount_w16 | 6 | 5 |
| D3_nemount_w17 | 6 | 6 |
| D4_shills_w18 | 6 | 6 |
| D4_shills_w19 | 6 | 6 |
| D4_shills_w20 | 4 | 4 |
| D4_shills_w21 | 6 | 6 |
| D4_shills_w22 | 4 | 6 |
| D4_shills_w23 | 6 | 6 |

