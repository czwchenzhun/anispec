# Table S7 "lag count": recomputation and correction note

## Definition

- Printed values such as `1545--1652` came from `n_lags = (prob.weights > 0).sum()` in the original sample-size scan; the corrected values are recomputed from `outputs/stage3/dem_sample_size_baseline.json` with `scripts/stage3/lag_effective.py`.
- `prob.weights = loss_weights(n(h), dxy, cell, hmax_frac=0.5)`, where `n(h)` comes from the zero-padded FFT cross-correlation of `variogram_map_masked`; the `n` scheme of `loss_weights` sets `w = n(h) * taper(|h|)`.
- The quantity is therefore **the number of lag-grid cells with positive weight in the half map** (number of fitting constraints), not the number of point pairs `C(n,2)`; these are different quantities.
- FFT rounding, however, turns `n(h)` values that should be 0 into about +/-1e-15; the `n > 0` test treats positive rounding noise as valid pairs, inflating the small-sample levels by roughly one order of magnitude.
- Correct definition: the true number of effective lag vectors is the number of half-map grid cells with `n(h) >= 1` and `0 < |h| < hmax`; `hmax = 0.5*min(ny,nx)*cell`, and the taper vanishes at `|h| = hmax`.

## Per-window recomputation (si recovered bit-exactly from the contaminated value at n=32, split=[0, 1, 2])

| Window | shape | n | Original n_lags | Reproduced contaminated value | True effective lags | Geometric upper bound | Distinct lag vectors in half map | C(n,2) | Noise cells |
|---|---|---|---|---|---|---|---|---|---|
| D1_loess | 125x128 | 32 | 1626 | 1626 | 125 | 3132 | 239 | 496 | 7779 |
| D1_loess | 125x128 | 128 | 2158 | 2158 | 1466 | 3132 | 3244 | 8128 | 5678 |
| D1_loess | 125x128 | 512 | 3132 | 3132 | 3132 | 3132 | 12810 | 130816 | 2080 |
| D1_loess | 125x128 | 2048 | 3132 | 3132 | 3132 | 3132 | — | 2096128 | 249 |
| D1_loess | 125x128 | 8192 | 3132 | 3132 | 3132 | 3132 | — | 33550336 | 0 |
| D2_qilian | 130x128 | 32 | 1652 | 1652 | 92 | 3275 | 204 | 496 | 8053 |
| D2_qilian | 130x128 | 128 | 2207 | 2207 | 1522 | 3275 | 3292 | 8128 | 6654 |
| D2_qilian | 130x128 | 512 | 3275 | 3275 | 3275 | 3275 | 12914 | 130816 | 2528 |
| D2_qilian | 130x128 | 2048 | 3275 | 3275 | 3275 | 3275 | — | 2096128 | 150 |
| D2_qilian | 130x128 | 8192 | 3275 | 3275 | 3275 | 3275 | — | 33550336 | 2 |
| D3_nemount | 140x128 | 32 | 1588 | 1588 | 119 | 3275 | 225 | 496 | 8424 |
| D3_nemount | 140x128 | 128 | 2233 | 2233 | 1515 | 3275 | 3398 | 8128 | 7138 |
| D3_nemount | 140x128 | 512 | 3275 | 3275 | 3275 | 3275 | 13714 | 130816 | 1741 |
| D3_nemount | 140x128 | 2048 | 3275 | 3275 | 3275 | 3275 | — | 2096128 | 330 |
| D3_nemount | 140x128 | 8192 | 3275 | 3275 | 3275 | 3275 | — | 33550336 | 16 |
| D4_shills | 140x128 | 32 | 1545 | 1545 | 117 | 3275 | 258 | 496 | 8598 |
| D4_shills | 140x128 | 128 | 2196 | 2196 | 1365 | 3275 | 3332 | 8128 | 6786 |
| D4_shills | 140x128 | 512 | 3275 | 3275 | 3273 | 3275 | 13806 | 130816 | 1485 |
| D4_shills | 140x128 | 2048 | 3275 | 3275 | 3275 | 3275 | — | 2096128 | 30 |
| D4_shills | 140x128 | 8192 | 3275 | 3275 | 3275 | 3275 | — | 33550336 | 12 |

## Four-window ranges (to replace the second column of Table S7)

| n | Original table (contaminated) | Corrected (true effective lag vectors) |
|---|---|---|
| 32 | 1545--1652 | 92--125 |
| 128 | 2158--2233 | 1365--1522 |
| 512 | 3132--3275 | 3132--3275 |
| 2048 | 3132--3275 | 3132--3275 |
| 8192 | 3132--3275 | 3132--3275 |

## Effect on the fitted numerical results

- D1_loess, n=32: after normalisation the sum of positive noise weights is `5.83e-16` and of negative weights `6.88e-16`; the largest positive rounding of `n(h)` at zero-pair cells is `7.49e-16`. Relative to a total weight of 1 this is <1e-12, so `eps_*` / RMSE and other result numbers are unchanged; only the reported lag count is contaminated.
- D2_qilian, n=32: after normalisation the sum of positive noise weights is `8.65e-16` and of negative weights `8.76e-16`; the largest positive rounding of `n(h)` at zero-pair cells is `6.41e-16`. Relative to a total weight of 1 this is <1e-12, so `eps_*` / RMSE and other result numbers are unchanged; only the reported lag count is contaminated.
- D3_nemount, n=32: after normalisation the sum of positive noise weights is `5.85e-16` and of negative weights `6.3e-16`; the largest positive rounding of `n(h)` at zero-pair cells is `5.47e-16`. Relative to a total weight of 1 this is <1e-12, so `eps_*` / RMSE and other result numbers are unchanged; only the reported lag count is contaminated.
- D4_shills, n=32: after normalisation the sum of positive noise weights is `6.04e-16` and of negative weights `7.01e-16`; the largest positive rounding of `n(h)` at zero-pair cells is `1.08e-15`. Relative to a total weight of 1 this is <1e-12, so `eps_*` / RMSE and other result numbers are unchanged; only the reported lag count is contaminated.

## Sources and items that cannot be recomputed

- Sources: `outputs/stage3/dem_sample_size_baseline.json` (shape / cell_m / split / original n_lags), `krigax/src/krigax/variogram/empirical.py`, `krigax.fitting.Problem.from_mask`, and `scripts/stage3/lag_effective.py` (recomputation of the effective lag count).
- Mask protocol: `rng_e = default_rng(9000+si)` takes a 25% evaluation set; `rng_s = default_rng(2027+100*split)` permutes the training pool and takes the first n.
- This recomputation depends only on the mask and shape; `n(h)` is independent of the field values z, so no DEM tiles are read.
- Items that cannot be recomputed: none.

## Conclusion and impact

- The second column of Table S7 should use the "corrected" ranges above; the lag count is the number of lag-vector grid cells with observed pairs, not the number of point pairs $n(n-1)/2$.
- At $n\ge512$ the old values equal the geometric upper bound of grid cells inside the $h_{\max}$ window, so that level is unaffected by FFT rounding noise.
- Noise weights are <1e-12 after normalisation and do not change `eps_*` / RMSE or other result numbers; they affect only the lag count reported in the table.

