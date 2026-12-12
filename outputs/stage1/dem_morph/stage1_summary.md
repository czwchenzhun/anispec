# Data-layer summary of the eight-window morphology comparison (dem_morph derived table)

This table is produced by filtering `raw_all.csv` by section, **without refitting**; fields, seeds,
splits, models, delta and n_loocv all come from the same source table.

## 1. Purpose and convention

This group asks "which morphology / short-range roughness does the paired difference track": the first and last DEM window of each of four regions (8 windows), described as morphological contrasts for the main comparison pairs.

- 8 tasks covered, models Mat, Mat_prime, Mats, Mats_prime, IsoS, IsoS_prime, AniS, AniS_prime, 192 rows x 34 columns in the raw table.
- Main metrics: independent evaluation-point RMSE and the two improvement conventions (side by side, no conversion).
- 3 disjoint splits per task; `eps_gamma_ref` is available only for synthetic fields.
- Sign convention: `paired_imp` / `absolute_imp` are relative RMSE changes (negative = more accurate);
  wins in this section always compare RMSE / eps directly and are not inferred from percentages.

## 2. Per task (three-split means)

| Task | Mat | Mat_prime | Mats | Mats_prime | IsoS | IsoS_prime | AniS | AniS_prime | Constant baseline |
|---|---|---|---|---|---|---|---|---||
| D1_loess_w0 | 0.44264 | 0.26453 | 0.26309 | 0.24891 | 0.21072 | 0.21069 | 0.20664 | 0.19318 | 1.00233 |
| D1_loess_w5 | 0.57345 | 0.37324 | 0.36473 | 0.33807 | 0.31098 | 0.29866 | 0.28911 | 0.31224 | 0.98941 |
| D2_qilian_w11 | 0.27703 | 0.12391 | 0.14481 | 0.11665 | 0.11404 | 0.11630 | 0.12830 | 0.12686 | 1.00074 |
| D2_qilian_w6 | 0.19365 | 0.15483 | 0.14626 | 0.15091 | 0.13207 | 0.13066 | 0.13376 | 0.14140 | 1.00964 |
| D3_nemount_w12 | 0.34630 | 0.16179 | 0.21102 | 0.16537 | 0.15102 | 0.14690 | 0.14983 | 0.14384 | 0.99686 |
| D3_nemount_w17 | 0.17133 | 0.12590 | 0.16977 | 0.13107 | 0.11858 | 0.13638 | 0.12282 | 0.13255 | 1.01045 |
| D4_shills_w18 | 0.35178 | 0.21053 | 0.21309 | 0.19537 | 0.19098 | 0.18530 | 0.19616 | 0.19719 | 0.99668 |
| D4_shills_w23 | 0.28254 | 0.16236 | 0.17534 | 0.16145 | 0.14399 | 0.14235 | 0.15451 | 0.15399 | 1.00621 |

| Model | RMSE median | Tasks better than Mat |
|---|---|---|
| Mat | 0.31442 | 0/8 |
| Mat_prime | 0.16207 | 8/8 |
| Mats | 0.19318 | 8/8 |
| Mats_prime | 0.16341 | 8/8 |
| IsoS | 0.14751 | 8/8 |
| IsoS_prime | 0.14462 | 8/8 |
| AniS | 0.15217 | 8/8 |
| AniS_prime | 0.14891 | 8/8 |

## 3. Data sources

- Source table: `raw_all.csv` (576 rows); per-task JSON files are in the same directory.
- Per-K candidate table: `mats_all.csv`; the K selected by Mats / Mats' is available per task.
- Derived table: `raw_morph.csv`.
