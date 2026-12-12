# Data-layer summary of discriminative structures (synth_hole derived table)

This table is produced by filtering `raw_all.csv` by section, **without refitting**; fields, seeds,
splits, models, delta and n_loocv all come from the same source table.

## 1. Purpose and convention

This group asks "which families of structural parameters cannot be represented": four hole / ring / star synthetic fields x 5 seeds, comparing only the pure-WLS four families on their fit error against the ground-truth variogram. Primed models belong to the calibration-target factor and are excluded.

- 20 tasks covered, models Mat, Mats, IsoS, AniS, 240 rows x 34 columns in the raw table.
- Main metric: `eps_gamma_ref` (weighted error against the ground-truth variogram, smaller is better); RMSE is reported alongside.
- 3 disjoint splits per task; `eps_gamma_ref` is available only for synthetic fields.
- Sign convention: `paired_imp` / `absolute_imp` are relative RMSE changes (negative = more accurate);
  wins in this section always compare RMSE / eps directly and are not inferred from percentages.

## 2. Per task (three-split means)

| Task | Mat eps_ref | Mats eps_ref | IsoS eps_ref | AniS eps_ref | Mat RMSE | Mats RMSE | IsoS RMSE | AniS RMSE | Mats selected K |
|---|---|---|---|---|---|---|---|---||
| S5_ring_s0 | 0.12155 | 0.10290 | 0.06882 | 0.07153 | 0.02989 | 0.01724 | 0.02289 | 0.05604 | 4 |
| S5_ring_s1 | 0.12306 | 0.10569 | 0.03811 | 0.06282 | 0.03046 | 0.01677 | 0.02288 | 0.02037 | 4 |
| S5_ring_s2 | 0.11465 | 0.13819 | 0.04141 | 0.10000 | 0.02166 | 0.01523 | 0.02376 | 0.02900 | 4 |
| S5_ring_s3 | 0.11601 | 0.09746 | 0.03033 | 0.05920 | 0.02544 | 0.01975 | 0.02576 | 0.02374 | 4 |
| S5_ring_s4 | 0.11872 | 0.10033 | 0.09972 | 0.06427 | 0.02498 | 0.01818 | 0.02820 | 0.08394 | 6 |
| S7_ahole_s0 | 0.10372 | 0.08985 | 0.05645 | 0.06989 | 0.09000 | 0.03673 | 0.08123 | 0.04537 | 4 |
| S7_ahole_s1 | 0.10550 | 0.10076 | 0.05194 | 0.07702 | 0.08932 | 0.06496 | 0.08099 | 0.03467 | 4 |
| S7_ahole_s2 | 0.10165 | 0.09101 | 0.06252 | 0.06851 | 0.08368 | 0.05765 | 0.07477 | 0.04424 | 6 |
| S7_ahole_s3 | 0.10382 | 0.09365 | 0.06364 | 0.07364 | 0.08290 | 0.05168 | 0.08256 | 0.03674 | 4 |
| S7_ahole_s4 | 0.10189 | 0.09233 | 0.06798 | 0.06874 | 0.08775 | 0.05575 | 0.07178 | 0.03783 | 6 |
| S8_dhole_s0 | 0.09214 | 0.08803 | 0.02550 | 0.04053 | 0.10309 | 0.07900 | 0.04789 | 0.06578 | 4 |
| S8_dhole_s1 | 0.09392 | 0.08921 | 0.02642 | 0.04677 | 0.10517 | 0.09167 | 0.04641 | 0.04528 | 4 |
| S8_dhole_s2 | 0.09065 | 0.07888 | 0.03774 | 0.03980 | 0.09950 | 0.04188 | 0.04431 | 0.05299 | 6 |
| S8_dhole_s3 | 0.09236 | 0.08029 | 0.05201 | 0.05072 | 0.09592 | 0.03793 | 0.04644 | 0.04786 | 4 |
| S8_dhole_s4 | 0.09025 | 0.07830 | 0.03407 | 0.03605 | 0.10746 | 0.04304 | 0.05009 | 0.05823 | 6 |
| S9_hole150_s0 | 0.09419 | 0.08394 | 0.02491 | 0.04341 | 0.10307 | 0.06460 | 0.04789 | 0.06587 | 6 |
| S9_hole150_s1 | 0.09568 | 0.08427 | 0.02675 | 0.04881 | 0.10565 | 0.04103 | 0.04642 | 0.04537 | 6 |
| S9_hole150_s2 | 0.09156 | 0.08336 | 0.03679 | 0.04036 | 0.09978 | 0.06019 | 0.04430 | 0.05306 | 6 |
| S9_hole150_s3 | 0.09293 | 0.08633 | 0.05068 | 0.05052 | 0.09629 | 0.07948 | 0.04645 | 0.04787 | 6 |
| S9_hole150_s4 | 0.09127 | 0.07959 | 0.03166 | 0.03670 | 0.10771 | 0.04556 | 0.05045 | 0.05847 | 6 |

Best-model wins against the ground-truth variogram eps_ref: Mat 0/20; Mats 0/20; IsoS 17/20; AniS 3/20.

## 3. Data sources

- Source table: `raw_all.csv` (1080 rows); per-task JSON files are in the same directory.
- Per-K candidate table: `mats_all.csv`; the K selected by Mats / Mats' is available per task.
- Derived table: `raw_hole.csv`.
