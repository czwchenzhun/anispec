# Data-layer summary: synth group

> 2026-11-19. v2 equal-budget protocol; data-layer numbers only, no changes to main text / supplement / figures.

## 1. Coverage and checks

- 45 completed tasks / 1080 rows x 34 columns in the raw table; 450 per-K candidate rows.
- 0 non-finite cells; 0 protocol inconsistencies; maximum difference between independent CSV recomputation and JSON 4.66e-05 (rounding from keeping 8 decimals in the CSV numeric columns, not a protocol drift).
- 3 disjoint splits per task; `eps_gamma_ref` is empty for DEM fields (no ground-truth variogram).
- Every summary in this file is recomputed on the fly from the merged raw CSV; no hard-coded conclusions.

## 2. Per-task three-split means (RMSE, smaller is better)

| Task | Mat | Mat_prime | Mats | Mats_prime | IsoS | IsoS_prime | AniS | AniS_prime | Constant baseline |
|---|---|---|---|---|---|---|---|---|---|
| S1_ellipse_s0 | 0.01612 | 0.01523 | 0.02128 | 0.01997 | 0.03665 | 0.03150 | 0.02050 | 0.01793 | 0.99835 |
| S1_ellipse_s1 | 0.02372 | 0.02107 | 0.01887 | 0.01415 | 0.04126 | 0.03066 | 0.02186 | 0.01852 | 1.00379 |
| S1_ellipse_s2 | 0.01854 | 0.01796 | 0.02197 | 0.02241 | 0.03662 | 0.02960 | 0.02207 | 0.02177 | 0.99434 |
| S1_ellipse_s3 | 0.02791 | 0.02494 | 0.01910 | 0.01543 | 0.03584 | 0.03140 | 0.02154 | 0.02033 | 0.99574 |
| S1_ellipse_s4 | 0.01629 | 0.01567 | 0.02092 | 0.02037 | 0.03749 | 0.03427 | 0.01953 | 0.01954 | 1.00143 |
| S2_matern_s0 | 0.14365 | 0.13602 | 0.16352 | 0.14333 | 0.19174 | 0.19600 | 0.15907 | 0.15899 | 1.00557 |
| S2_matern_s1 | 0.13332 | 0.13374 | 0.17745 | 0.17189 | 0.19466 | 0.22288 | 0.14478 | 0.15069 | 0.99645 |
| S2_matern_s2 | 0.44916 | 0.13971 | 0.14094 | 0.13831 | 0.18880 | 0.19221 | 0.14875 | 0.15966 | 1.00327 |
| S2_matern_s3 | 0.13429 | 0.13302 | 0.15403 | 0.15305 | 0.18795 | 0.20832 | 0.15482 | 0.15208 | 0.99814 |
| S2_matern_s4 | 0.13415 | 0.12440 | 0.14874 | 0.14075 | 0.17137 | 0.21151 | 0.14207 | 0.14265 | 1.00175 |
| S3_cross_s0 | 0.21960 | 0.04350 | 0.02559 | 0.01812 | 0.02692 | 0.02641 | 0.03385 | 0.02134 | 0.99511 |
| S3_cross_s1 | 0.28031 | 0.02468 | 0.02412 | 0.01627 | 0.02793 | 0.03118 | 0.02650 | 0.02328 | 1.00109 |
| S3_cross_s2 | 0.17555 | 0.02303 | 0.01767 | 0.01643 | 0.02972 | 0.02951 | 0.03215 | 0.02228 | 0.99748 |
| S3_cross_s3 | 0.19864 | 0.02124 | 0.02407 | 0.01671 | 0.03207 | 0.03107 | 0.03104 | 0.02486 | 0.99791 |
| S3_cross_s4 | 0.23625 | 0.03044 | 0.02591 | 0.02005 | 0.03214 | 0.03619 | 0.03482 | 0.02652 | 0.99693 |
| S4_twist_s0 | 0.15789 | 0.04945 | 0.15354 | 0.03970 | 0.05523 | 0.04707 | 0.08214 | 0.04041 | 1.00749 |
| S4_twist_s1 | 0.12091 | 0.04993 | 0.05666 | 0.04109 | 0.05651 | 0.05365 | 0.08858 | 0.04254 | 0.99707 |
| S4_twist_s2 | 0.12211 | 0.04899 | 0.10597 | 0.03691 | 0.04928 | 0.03983 | 0.06382 | 0.03987 | 1.00398 |
| S4_twist_s3 | 0.17858 | 0.05405 | 0.12990 | 0.04104 | 0.04837 | 0.04615 | 0.09373 | 0.04588 | 1.00494 |
| S4_twist_s4 | 0.13553 | 0.05629 | 0.07020 | 0.04972 | 0.05490 | 0.05471 | 0.08689 | 0.04585 | 1.00127 |
| S5_ring_s0 | 0.02989 | 0.02166 | 0.01724 | 0.01790 | 0.02289 | 0.02089 | 0.05604 | 0.02000 | 1.00912 |
| S5_ring_s1 | 0.03046 | 0.02337 | 0.01677 | 0.01804 | 0.02288 | 0.02275 | 0.02037 | 0.01979 | 0.99604 |
| S5_ring_s2 | 0.02166 | 0.01732 | 0.01523 | 0.01676 | 0.02376 | 0.02184 | 0.02900 | 0.01725 | 1.00081 |
| S5_ring_s3 | 0.02544 | 0.02135 | 0.01975 | 0.01928 | 0.02576 | 0.02355 | 0.02374 | 0.02327 | 1.00797 |
| S5_ring_s4 | 0.02498 | 0.02163 | 0.01818 | 0.02029 | 0.02820 | 0.02578 | 0.08394 | 0.02730 | 0.99809 |
| S6_star3_s0 | 0.15832 | 0.03338 | 0.04612 | 0.02981 | 0.03471 | 0.03501 | 0.03787 | 0.02809 | 1.00732 |
| S6_star3_s1 | 0.24228 | 0.02449 | 0.03647 | 0.02301 | 0.03823 | 0.03820 | 0.03150 | 0.03166 | 0.99912 |
| S6_star3_s2 | 0.19732 | 0.03500 | 0.06086 | 0.02983 | 0.03663 | 0.03484 | 0.05221 | 0.03238 | 0.99687 |
| S6_star3_s3 | 0.02863 | 0.02713 | 0.04290 | 0.03563 | 0.03694 | 0.03602 | 0.04480 | 0.03361 | 1.00340 |
| S6_star3_s4 | 0.02844 | 0.02732 | 0.04687 | 0.03312 | 0.04157 | 0.04712 | 0.05539 | 0.04506 | 0.99715 |
| S7_ahole_s0 | 0.09000 | 0.06026 | 0.03673 | 0.03346 | 0.08123 | 0.05866 | 0.04537 | 0.04465 | 0.99890 |
| S7_ahole_s1 | 0.08932 | 0.05385 | 0.06496 | 0.02908 | 0.08099 | 0.05796 | 0.03467 | 0.04276 | 0.99746 |
| S7_ahole_s2 | 0.08368 | 0.06052 | 0.05765 | 0.03419 | 0.07477 | 0.05161 | 0.04424 | 0.04527 | 1.00251 |
| S7_ahole_s3 | 0.08290 | 0.06361 | 0.05168 | 0.03457 | 0.08256 | 0.06195 | 0.03674 | 0.04170 | 1.01070 |
| S7_ahole_s4 | 0.08775 | 0.05914 | 0.05575 | 0.03308 | 0.07178 | 0.06379 | 0.03783 | 0.04404 | 1.00120 |
| S8_dhole_s0 | 0.10309 | 0.06243 | 0.07900 | 0.04373 | 0.04789 | 0.05206 | 0.06578 | 0.04424 | 1.00369 |
| S8_dhole_s1 | 0.10517 | 0.06274 | 0.09167 | 0.04479 | 0.04641 | 0.05573 | 0.04528 | 0.04306 | 0.99774 |
| S8_dhole_s2 | 0.09950 | 0.07287 | 0.04188 | 0.03767 | 0.04431 | 0.04325 | 0.05299 | 0.04773 | 1.00134 |
| S8_dhole_s3 | 0.09592 | 0.07120 | 0.03793 | 0.03497 | 0.04644 | 0.04909 | 0.04786 | 0.04703 | 1.00852 |
| S8_dhole_s4 | 0.10746 | 0.07419 | 0.04304 | 0.04659 | 0.05009 | 0.05190 | 0.05823 | 0.04875 | 1.00342 |
| S9_hole150_s0 | 0.10307 | 0.06243 | 0.06460 | 0.03581 | 0.04789 | 0.05208 | 0.06587 | 0.04425 | 1.00368 |
| S9_hole150_s1 | 0.10565 | 0.06282 | 0.04103 | 0.03702 | 0.04642 | 0.05570 | 0.04537 | 0.04311 | 0.99737 |
| S9_hole150_s2 | 0.09978 | 0.07295 | 0.06019 | 0.03770 | 0.04430 | 0.04338 | 0.05306 | 0.04774 | 1.00210 |
| S9_hole150_s3 | 0.09629 | 0.07131 | 0.07948 | 0.03501 | 0.04645 | 0.04911 | 0.04787 | 0.04707 | 1.00857 |
| S9_hole150_s4 | 0.10771 | 0.07431 | 0.04556 | 0.04657 | 0.05045 | 0.05156 | 0.05847 | 0.04880 | 1.00349 |

## 3. Cross-task summary (recomputed with the task as the unit)

**Sign convention**: `paired_imp` / `absolute_imp` are **relative RMSE changes** `100×(model−reference)/reference`, **negative means more accurate** (as stated in the kernel comments). "Better" in this section compares RMSE directly and is not inferred from percentages. The two conventions have different denominators, are reported side by side, and are not converted by division.

| Model | RMSE median | Median RMSE change vs Mat (%) | Median RMSE change vs constant baseline (%) | Tasks better than Mat | Tasks better than AniS' |
|---|---|---|---|---|---|
| Mat | 0.10309 | +0.000 | -89.729 | 0/45 | 10/45 |
| Mat_prime | 0.04993 | -30.960 | -94.992 | 44/45 | 14/45 |
| Mats | 0.04556 | -36.467 | -95.460 | 36/45 | 16/45 |
| Mats_prime | 0.03419 | -62.144 | -96.590 | 37/45 | 36/45 |
| IsoS | 0.04641 | -51.758 | -95.395 | 31/45 | 5/45 |
| IsoS_prime | 0.04615 | -47.278 | -95.408 | 32/45 | 4/45 |
| AniS | 0.04537 | -46.741 | -95.451 | 33/45 | 9/45 |
| AniS_prime | 0.04254 | -52.034 | -95.734 | 35/45 | 0/45 |

## 4. Factor decomposition (each effect divided by its own reference; no addition, no conversion)

**The sign is opposite to section 3**: here `100×(control−model)/control`, **positive means the spectral framework / joint calibration is better**. The two conventions must not be mixed.

| Task | conv_wls | conv_joint | AniS | AniS' | Spectral effect, WLS side (%) | Spectral effect, joint side (%) | Calibration effect, AniS family (%) |
|---|---|---|---|---|---|---|---|
| S1_ellipse_s0 | 0.01612 | 0.01523 | 0.02050 | 0.01793 | -27.159 | -17.726 | +12.548 |
| S1_ellipse_s1 | 0.01887 | 0.01415 | 0.02186 | 0.01852 | -15.889 | -30.912 | +15.293 |
| S1_ellipse_s2 | 0.01854 | 0.01796 | 0.02207 | 0.02177 | -19.095 | -21.187 | +1.401 |
| S1_ellipse_s3 | 0.01910 | 0.01543 | 0.02154 | 0.02033 | -12.740 | -31.724 | +5.623 |
| S1_ellipse_s4 | 0.01629 | 0.01567 | 0.01953 | 0.01954 | -19.876 | -24.708 | -0.070 |
| S2_matern_s0 | 0.14365 | 0.13602 | 0.15907 | 0.15899 | -10.734 | -16.886 | +0.050 |
| S2_matern_s1 | 0.13332 | 0.13374 | 0.14478 | 0.15069 | -8.594 | -12.677 | -4.086 |
| S2_matern_s2 | 0.14094 | 0.13831 | 0.14875 | 0.15966 | -5.544 | -15.437 | -7.339 |
| S2_matern_s3 | 0.13429 | 0.13302 | 0.15482 | 0.15208 | -15.292 | -14.324 | +1.773 |
| S2_matern_s4 | 0.13415 | 0.12440 | 0.14207 | 0.14265 | -5.908 | -14.671 | -0.406 |
| S3_cross_s0 | 0.02559 | 0.01812 | 0.03385 | 0.02134 | -32.251 | -17.762 | +36.962 |
| S3_cross_s1 | 0.02412 | 0.01627 | 0.02650 | 0.02328 | -9.856 | -43.060 | +12.163 |
| S3_cross_s2 | 0.01767 | 0.01643 | 0.03215 | 0.02228 | -81.890 | -35.587 | +30.686 |
| S3_cross_s3 | 0.02407 | 0.01671 | 0.03104 | 0.02486 | -28.958 | -48.782 | +19.922 |
| S3_cross_s4 | 0.02591 | 0.02005 | 0.03482 | 0.02652 | -34.379 | -32.265 | +23.853 |
| S4_twist_s0 | 0.05523 | 0.03970 | 0.08214 | 0.04041 | -48.728 | -1.777 | +50.805 |
| S4_twist_s1 | 0.05651 | 0.04109 | 0.08858 | 0.04254 | -56.759 | -3.514 | +51.979 |
| S4_twist_s2 | 0.04928 | 0.03691 | 0.06382 | 0.03987 | -29.500 | -8.031 | +37.524 |
| S4_twist_s3 | 0.04837 | 0.04104 | 0.09373 | 0.04588 | -93.761 | -11.793 | +51.056 |
| S4_twist_s4 | 0.05490 | 0.04972 | 0.08689 | 0.04585 | -58.272 | +7.798 | +47.235 |
| S5_ring_s0 | 0.01724 | 0.01790 | 0.05604 | 0.02000 | -224.991 | -11.716 | +64.310 |
| S5_ring_s1 | 0.01677 | 0.01804 | 0.02037 | 0.01979 | -21.476 | -9.684 | +2.850 |
| S5_ring_s2 | 0.01523 | 0.01676 | 0.02900 | 0.01725 | -90.497 | -2.976 | +40.514 |
| S5_ring_s3 | 0.01975 | 0.01928 | 0.02374 | 0.02327 | -20.192 | -20.719 | +1.975 |
| S5_ring_s4 | 0.01818 | 0.02029 | 0.08394 | 0.02730 | -361.776 | -34.520 | +67.477 |
| S6_star3_s0 | 0.03471 | 0.02981 | 0.03787 | 0.02809 | -9.130 | +5.776 | +25.844 |
| S6_star3_s1 | 0.03647 | 0.02301 | 0.03150 | 0.03166 | +13.634 | -37.593 | -0.492 |
| S6_star3_s2 | 0.03663 | 0.02983 | 0.05221 | 0.03238 | -42.523 | -8.538 | +37.974 |
| S6_star3_s3 | 0.02863 | 0.02713 | 0.04480 | 0.03361 | -56.503 | -23.868 | +24.990 |
| S6_star3_s4 | 0.02844 | 0.02732 | 0.05539 | 0.04506 | -94.735 | -64.929 | +18.640 |
| S7_ahole_s0 | 0.03673 | 0.03346 | 0.04537 | 0.04465 | -23.498 | -33.424 | +1.581 |
| S7_ahole_s1 | 0.06496 | 0.02908 | 0.03467 | 0.04276 | +46.624 | -47.016 | -23.307 |
| S7_ahole_s2 | 0.05765 | 0.03419 | 0.04424 | 0.04527 | +23.265 | -32.415 | -2.339 |
| S7_ahole_s3 | 0.05168 | 0.03457 | 0.03674 | 0.04170 | +28.911 | -20.630 | -13.517 |
| S7_ahole_s4 | 0.05575 | 0.03308 | 0.03783 | 0.04404 | +32.145 | -33.131 | -16.422 |
| S8_dhole_s0 | 0.04789 | 0.04373 | 0.06578 | 0.04424 | -37.346 | -1.168 | +32.746 |
| S8_dhole_s1 | 0.04641 | 0.04479 | 0.04528 | 0.04306 | +2.436 | +3.864 | +4.902 |
| S8_dhole_s2 | 0.04188 | 0.03767 | 0.05299 | 0.04773 | -26.524 | -26.709 | +9.938 |
| S8_dhole_s3 | 0.03793 | 0.03497 | 0.04786 | 0.04703 | -26.190 | -34.475 | +1.738 |
| S8_dhole_s4 | 0.04304 | 0.04659 | 0.05823 | 0.04875 | -35.302 | -4.621 | +16.283 |
| S9_hole150_s0 | 0.04789 | 0.03581 | 0.06587 | 0.04425 | -37.548 | -23.547 | +32.825 |
| S9_hole150_s1 | 0.04103 | 0.03702 | 0.04537 | 0.04311 | -10.577 | -16.440 | +4.981 |
| S9_hole150_s2 | 0.04430 | 0.03770 | 0.05306 | 0.04774 | -19.776 | -26.643 | +10.025 |
| S9_hole150_s3 | 0.04645 | 0.03501 | 0.04787 | 0.04707 | -3.061 | -34.436 | +1.688 |
| S9_hole150_s4 | 0.04556 | 0.04657 | 0.05847 | 0.04880 | -28.352 | -4.785 | +16.547 |

Cross-task medians: spectral effect, WLS side -23.498%, joint side -20.630%; calibration effect of the AniS family +12.163%.

## 5. K selected by Mats / Mats' (available per task)

| Task | Mats selected K | Mats' selected K |
|---|---|---|
| S1_ellipse_s0 | 6 | 4 |
| S1_ellipse_s1 | 6 | 6 |
| S1_ellipse_s2 | 4 | 4 |
| S1_ellipse_s3 | 6 | 4 |
| S1_ellipse_s4 | 4 | 4 |
| S2_matern_s0 | 4 | 6 |
| S2_matern_s1 | 4 | 4 |
| S2_matern_s2 | 6 | 6 |
| S2_matern_s3 | 4 | 6 |
| S2_matern_s4 | 6 | 6 |
| S3_cross_s0 | 4 | 4 |
| S3_cross_s1 | 5 | 6 |
| S3_cross_s2 | 4 | 4 |
| S3_cross_s3 | 6 | 6 |
| S3_cross_s4 | 4 | 4 |
| S4_twist_s0 | 6 | 4 |
| S4_twist_s1 | 4 | 6 |
| S4_twist_s2 | 6 | 4 |
| S4_twist_s3 | 6 | 4 |
| S4_twist_s4 | 6 | 6 |
| S5_ring_s0 | 4 | 5 |
| S5_ring_s1 | 4 | 4 |
| S5_ring_s2 | 4 | 4 |
| S5_ring_s3 | 4 | 4 |
| S5_ring_s4 | 6 | 4 |
| S6_star3_s0 | 4 | 4 |
| S6_star3_s1 | 6 | 4 |
| S6_star3_s2 | 6 | 4 |
| S6_star3_s3 | 6 | 6 |
| S6_star3_s4 | 6 | 6 |
| S7_ahole_s0 | 4 | 6 |
| S7_ahole_s1 | 4 | 5 |
| S7_ahole_s2 | 6 | 4 |
| S7_ahole_s3 | 4 | 4 |
| S7_ahole_s4 | 6 | 5 |
| S8_dhole_s0 | 4 | 4 |
| S8_dhole_s1 | 4 | 4 |
| S8_dhole_s2 | 6 | 4 |
| S8_dhole_s3 | 4 | 4 |
| S8_dhole_s4 | 6 | 4 |
| S9_hole150_s0 | 6 | 6 |
| S9_hole150_s1 | 6 | 5 |
| S9_hole150_s2 | 6 | 4 |
| S9_hole150_s3 | 6 | 6 |
| S9_hole150_s4 | 6 | 4 |

## 6. Representational capacity: weighted error against the ground-truth variogram `eps_gamma_ref` (main metric of this section)

Synthetic fields have an analytic ground-truth variogram; `eps_gamma_ref` = `sqrt(Sum w (gamma_model−gamma_true)^2)`, smaller is better. The table gives three-split means per task (this quantity does not depend on the split, so the three rows are identical).

| Task | Mat | Mat_prime | Mats | Mats_prime | IsoS | IsoS_prime | AniS | AniS_prime | Best model |
|---|---|---|---|---|---|---|---|---|---|
| S1_ellipse_s0 | 0.20392 | 0.20218 | 0.20167 | 0.20220 | 0.28188 | 0.27008 | 0.20350 | 0.20324 | Mats |
| S1_ellipse_s1 | 0.23780 | 0.23161 | 0.24289 | 0.24116 | 0.27815 | 0.26730 | 0.23652 | 0.23471 | Mat_prime |
| S1_ellipse_s2 | 0.14030 | 0.13762 | 0.13763 | 0.13630 | 0.19759 | 0.20379 | 0.13667 | 0.13566 | AniS_prime |
| S1_ellipse_s3 | 0.18735 | 0.18049 | 0.18611 | 0.18375 | 0.24809 | 0.23908 | 0.16473 | 0.16412 | AniS_prime |
| S1_ellipse_s4 | 0.06275 | 0.05869 | 0.06719 | 0.06304 | 0.19337 | 0.19282 | 0.06080 | 0.05851 | AniS_prime |
| S2_matern_s0 | 0.10612 | 0.09173 | 0.10532 | 0.09446 | 0.16302 | 0.15386 | 0.11664 | 0.11218 | Mat_prime |
| S2_matern_s1 | 0.06155 | 0.05194 | 0.06252 | 0.05508 | 0.10585 | 0.10278 | 0.07330 | 0.06819 | Mat_prime |
| S2_matern_s2 | 0.15776 | 0.06362 | 0.13177 | 0.12962 | 0.08511 | 0.09309 | 0.11887 | 0.11969 | Mat_prime |
| S2_matern_s3 | 0.05172 | 0.05113 | 0.05251 | 0.05393 | 0.10559 | 0.09578 | 0.06653 | 0.06573 | Mat_prime |
| S2_matern_s4 | 0.10047 | 0.09885 | 0.10056 | 0.10457 | 0.16118 | 0.14536 | 0.11323 | 0.11112 | Mat_prime |
| S3_cross_s0 | 0.26297 | 0.23378 | 0.24577 | 0.24179 | 0.26467 | 0.25071 | 0.23256 | 0.22779 | AniS_prime |
| S3_cross_s1 | 0.19237 | 0.19177 | 0.18995 | 0.18701 | 0.21330 | 0.19878 | 0.17932 | 0.17961 | AniS |
| S3_cross_s2 | 0.09959 | 0.09990 | 0.11657 | 0.11282 | 0.09863 | 0.10229 | 0.10811 | 0.10042 | IsoS |
| S3_cross_s3 | 0.12756 | 0.12501 | 0.10154 | 0.09956 | 0.15333 | 0.14308 | 0.10417 | 0.09991 | Mats_prime |
| S3_cross_s4 | 0.07385 | 0.09121 | 0.04227 | 0.03991 | 0.11293 | 0.10744 | 0.04040 | 0.03732 | AniS_prime |
| S4_twist_s0 | 0.11226 | 0.12399 | 0.09991 | 0.10726 | 0.09409 | 0.08853 | 0.06386 | 0.07298 | AniS |
| S4_twist_s1 | 0.11457 | 0.12673 | 0.10229 | 0.11273 | 0.07725 | 0.07827 | 0.07193 | 0.07434 | AniS |
| S4_twist_s2 | 0.11049 | 0.12379 | 0.11469 | 0.12202 | 0.09547 | 0.07944 | 0.08112 | 0.09394 | IsoS_prime |
| S4_twist_s3 | 0.11103 | 0.12276 | 0.09789 | 0.10465 | 0.07850 | 0.08482 | 0.06477 | 0.07266 | AniS |
| S4_twist_s4 | 0.12561 | 0.14049 | 0.11626 | 0.12990 | 0.13576 | 0.12632 | 0.09005 | 0.09944 | AniS |
| S5_ring_s0 | 0.12155 | 0.12968 | 0.10290 | 0.11039 | 0.06882 | 0.06065 | 0.07153 | 0.08094 | IsoS_prime |
| S5_ring_s1 | 0.12306 | 0.13022 | 0.10569 | 0.10495 | 0.03811 | 0.05912 | 0.06282 | 0.08619 | IsoS |
| S5_ring_s2 | 0.11465 | 0.12983 | 0.13819 | 0.13604 | 0.04141 | 0.03988 | 0.10000 | 0.11078 | IsoS_prime |
| S5_ring_s3 | 0.11601 | 0.13107 | 0.09746 | 0.10722 | 0.03033 | 0.03299 | 0.05920 | 0.07890 | IsoS |
| S5_ring_s4 | 0.11872 | 0.13238 | 0.10033 | 0.11038 | 0.09972 | 0.09261 | 0.06427 | 0.07881 | AniS |
| S6_star3_s0 | 0.23176 | 0.21426 | 0.23225 | 0.22986 | 0.24649 | 0.23303 | 0.23593 | 0.23178 | Mat_prime |
| S6_star3_s1 | 0.16155 | 0.15966 | 0.17416 | 0.16644 | 0.17916 | 0.16650 | 0.16111 | 0.16147 | Mat_prime |
| S6_star3_s2 | 0.16210 | 0.09275 | 0.14598 | 0.13724 | 0.05298 | 0.06421 | 0.12613 | 0.12363 | IsoS |
| S6_star3_s3 | 0.07879 | 0.07930 | 0.07702 | 0.07900 | 0.10045 | 0.08758 | 0.07636 | 0.07392 | AniS_prime |
| S6_star3_s4 | 0.08342 | 0.07076 | 0.07711 | 0.06972 | 0.10800 | 0.09772 | 0.08104 | 0.07825 | Mats_prime |
| S7_ahole_s0 | 0.10372 | 0.12914 | 0.08985 | 0.11261 | 0.05645 | 0.07258 | 0.06989 | 0.10549 | IsoS |
| S7_ahole_s1 | 0.10550 | 0.14197 | 0.10076 | 0.11719 | 0.05194 | 0.06496 | 0.07702 | 0.10188 | IsoS |
| S7_ahole_s2 | 0.10165 | 0.13007 | 0.09101 | 0.11375 | 0.06252 | 0.06660 | 0.06851 | 0.11445 | IsoS |
| S7_ahole_s3 | 0.10382 | 0.13467 | 0.09365 | 0.11500 | 0.06364 | 0.07289 | 0.07364 | 0.11405 | IsoS |
| S7_ahole_s4 | 0.10189 | 0.13438 | 0.09233 | 0.11722 | 0.06798 | 0.06388 | 0.06874 | 0.10565 | IsoS_prime |
| S8_dhole_s0 | 0.09214 | 0.12351 | 0.08803 | 0.12355 | 0.02550 | 0.02598 | 0.04053 | 0.08113 | IsoS |
| S8_dhole_s1 | 0.09392 | 0.13374 | 0.08921 | 0.13369 | 0.02642 | 0.02545 | 0.04677 | 0.08902 | IsoS_prime |
| S8_dhole_s2 | 0.09065 | 0.11917 | 0.07888 | 0.10015 | 0.03774 | 0.02674 | 0.03980 | 0.09134 | IsoS_prime |
| S8_dhole_s3 | 0.09236 | 0.11488 | 0.08029 | 0.09874 | 0.05201 | 0.05672 | 0.05072 | 0.08337 | AniS |
| S8_dhole_s4 | 0.09025 | 0.11338 | 0.07830 | 0.10944 | 0.03407 | 0.02735 | 0.03605 | 0.07153 | IsoS_prime |
| S9_hole150_s0 | 0.09419 | 0.12556 | 0.08394 | 0.10690 | 0.02491 | 0.02903 | 0.04341 | 0.08311 | IsoS |
| S9_hole150_s1 | 0.09568 | 0.13553 | 0.08427 | 0.11642 | 0.02675 | 0.02765 | 0.04881 | 0.09058 | IsoS |
| S9_hole150_s2 | 0.09156 | 0.12038 | 0.08336 | 0.10127 | 0.03679 | 0.02760 | 0.04036 | 0.09223 | IsoS_prime |
| S9_hole150_s3 | 0.09293 | 0.11570 | 0.08633 | 0.09938 | 0.05068 | 0.05629 | 0.05052 | 0.08363 | AniS |
| S9_hole150_s4 | 0.09127 | 0.11444 | 0.07959 | 0.11045 | 0.03166 | 0.02689 | 0.03670 | 0.07229 | IsoS_prime |

Cross-task `eps_gamma_ref` medians: Mat 0.10550; Mat_prime 0.12556; Mats 0.09991; Mats_prime 0.11261; IsoS 0.08511; IsoS_prime 0.08482; AniS 0.07193; AniS_prime 0.09223.

| Criterion | Mat | Mat_prime | Mats | Mats_prime | IsoS | IsoS_prime | AniS | AniS_prime |
|---|---|---|---|---|---|---|---|---|
| `eps_gamma_ref` best-model wins | 0/45 | 8/45 | 1/45 | 2/45 | 11/45 | 9/45 | 8/45 | 6/45 |
| Independent evaluation-point RMSE best-model wins | 1/45 | 8/45 | 6/45 | 27/45 | 0/45 | 0/45 | 0/45 | 3/45 |

| Criterion | Mat | Mat_prime | Mats | Mats_prime | IsoS | IsoS_prime | AniS | AniS_prime |
|---|---|---|---|---|---|---|---|---|
| RMSE **robust** wins (best − runner-up > three-split standard deviation) | 0/45 | 3/45 | 3/45 | 20/45 | 0/45 | 0/45 | 0/45 | 3/45 |

Nominally best but not above the noise: S1_ellipse_s0, S1_ellipse_s2, S1_ellipse_s4, S2_matern_s1, S2_matern_s2, S2_matern_s3, S4_twist_s0, S4_twist_s1, S5_ring_s0, S5_ring_s3, S6_star3_s4, S7_ahole_s0, S8_dhole_s0, S8_dhole_s3, S8_dhole_s4, S9_hole150_s4; tasks with a runner-up relative `eps_gamma_ref` difference <3% (near tie): S1_ellipse_s0, S1_ellipse_s1, S1_ellipse_s2, S1_ellipse_s3, S1_ellipse_s4, S2_matern_s0, S2_matern_s3, S2_matern_s4, S3_cross_s0, S3_cross_s1, S3_cross_s2, S3_cross_s3, S4_twist_s2, S6_star3_s1, S6_star3_s4, S8_dhole_s0, S8_dhole_s3, S9_hole150_s3. Neither class **may** be cited as a strong win; once all five seeds are available, use cross-seed consistent wins instead.

**How to read this** (three conventions, no conversion between them):

1. If the two win tables disagree, "expressing the variogram / true structure well" is decoupled from "predicting independent evaluation points accurately"; both tables must be shown side by side when locating the paper's central claim, never only one.
2. "Smallest cross-task median" (here `AniS`) and "most per-field best-model wins" (here `IsoS`) have different denominators and disagree; the median must not be used to claim that a model family is generally superior.
3. In this batch the spectral framework (AniS/AniS') accounts for 14/45 of the `eps_gamma_ref` wins, and the Matern family (Mat/Mat'/Mats/Mats') for 42/45 of the independent evaluation-point RMSE wins; relative to the best model in each field, `AniS'` exceeds it by a median +28.54% in `eps_gamma_ref` and +20.63% in `rmse_eval`. These are **nominal** wins; whether they support a strong conclusion is decided by the robustness check in the table above.

