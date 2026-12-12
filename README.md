# Submission package overview

[![DOI](https://zenodo.org/badge/github/1481607474.svg)](https://doi.org/10.5281/zenodo.25113240)

This directory contains the reproducible materials for *Differentiable anisotropic variogram fitting and kriging from non-negative spectra*. It provides the printed-table numerical contract, the source of a general-purpose geostatistical package, a paper-specific adapter layer, experiment scripts, all raw result tables, and the minimal data needed to redraw the figures. The full manuscript text is submitted separately through the editorial system and is not published in this repository.

## 1. Package layout

| Path | Contents |
|---|---|
| `manuscript/` | `tables_contract.tex`: the six printed tables, extracted verbatim as the numerical contract read by `scripts/verify_results.py`, and the printed figures in `figs/` (7 referenced figures, 1 auxiliary figure, and 1 editable SVG source). To keep the unpublished manuscript private, no full text, bibliography, CAS template files or build script are distributed here; the full text is submitted separately through the editorial system. |
| `data/` | Minimal Copernicus DEM GLO-30 native pixel blocks, window manifest, and tools for rebuilding and checking tiles from the public product |
| `krigax/` | Source snapshot of the general-purpose geostatistical package v0.1.0, with license, `NOTICE`, and built-in tests; can be installed independently or run directly without installation |
| `paperlib/` | Paper-specific adapter layer: DEM reading, S1–S9 synthetic fields, data structures, and shared plotting styles |
| `scripts/` | Organized by stage: `stage1/` fitting and long tables, `stage2/` spatialization and figure generation, `stage3/` independent checks such as morphology |
| `notebooks/` | Six group-level aggregate notebooks and two spatial-field readers; all display results as inline tables and figures |
| `outputs/` | `stage1/` per-field raw long tables (including `stage1/synth/raw_all.csv`), `stage2/spatial/` four-window spatial results, `stage3/` morphology, ablation and verification results |
| `requirements.txt` | Exact dependency versions used for every reported number |
| `.github/workflows/verify.yml` | Continuous integration: fresh checkout, then `python reproduce.py` |

## 2. Environment and dependencies

- **Exact environment used for all reported results**: Python 3.13.14, NumPy **2.5.2**, SciPy **1.16.3**, JAX **0.12.0** and jaxlib **0.12.0** on the x86_64 CPU backend (no GPU required); Python ≥ 3.11 is required by SciPy 1.16. Install with `python -m pip install -r requirements.txt`. On a fresh copy of this repository, `python reproduce.py` completes, `python scripts/verify_results.py` reports 563 table checks with 0 failures, and all 12 `krigax` tests pass.
- **Read-only verification** (`python reproduce.py`, `python scripts/verify_results.py`) needs `numpy`, `scipy`, `jax` and `jaxlib`: the verification chain imports the `krigax` package, whose classical variogram models are written with `jax.numpy`. Neither command refits a model or redraws a figure. Run both commands in the environment created from `requirements.txt`: a bare Python installation without `jax`/`jaxlib` cannot import the package, and Python 3.10 cannot host SciPy ≥ 1.16.
- Figure redrawing additionally requires `matplotlib` and `tifffile`; rebuilding the DEM from public tiles additionally requires `imagecodecs`. Notebooks additionally require `pandas`, `nbconvert`, `nbformat` and `ipykernel`. `pytest` is needed only for the package's own tests.
- The `krigax` test suite is sensitive to the numerical stack. The two failures reported by the editorial office are reproducible under the earlier development stack (Python 3.10.22 / NumPy 2.1.3 / SciPy 1.15.1 / JAX 0.6.2): `test_variogram_builder_and_empirical_curve` and `test_interpolators_jax_vs_numpy`, both exercising `VariogramBuilder`, raise `ValueError: output array is read-only` in `scipy.optimize._lsq.common.scale_for_robust_loss_function`, because SciPy 1.15.x forwards the read-only array returned by `np.asarray(jax_array)` into an in-place update. SciPy 1.16 uses an internal vectorised function that copies the residual array, so all twelve tests pass under the pinned environment above. The problem is confined to classical spherical-model fitting and does not affect `reproduce.py` or any number printed in the manuscript. Particle-swarm search followed by weighted least squares is non-convex, so refitting on a different numerical stack can reach a different local optimum for the nested Matérn baseline and change individual comparisons; the bundled result files are the source of truth for the printed numbers.

## 3. Reproduction workflow

The sole source of truth for the printed numbers is the per-field raw long tables in `outputs/stage1/`, and the spatial results are governed by the data in `outputs/stage2/spatial/`. `python reproduce.py` runs only the bundled DEM inventory check and the table recomputation; `python reproduce.py --list` prints the full dependency-ordered command sequence without executing it. The two default checks do not refit any model; the full sequence contains one fitting step (step 2b):

1. **Numerical layer**: the six group notebooks read the bundled long tables, recompute the aggregates, and display them as inline tables and figures.
2. **Spatial fields**: `stage2_spatial_fields.py` and `stage2_spatial_windows.py` reuse the bundled results by default; they refit only when explicitly passed `--refit`. `regen_spatial_mats.py` regenerates the nested Matérn prediction fields and their metrics for all eight windows from a single fitting run, so the NPZ archives, the per-window result files and `stage2_spatial_windows.json` share one source; `verify_results.py` recomputes the Mats RMSE from each stored prediction field and checks it against the printed table value. The fits were produced under the exact environment listed in §2.
3. **Figures**: each printed figure has a single generator script; see `python reproduce.py --list` for the commands. Figure scripts redraw from bundled data without refitting. Redrawing overwrites the corresponding PNGs in `manuscript/figs/`.
4. **Morphology section**: `tab:dem_morph` prints both tiers of `dem_morphology_density.json`: the sparse rows use 64 conditioning points and the dense rows about 25% of grid points. `fit_dem_morphology_density.py --models Mats` refits only the nested Matérn rows in place, leaving the other three families untouched; `check_dem_correlations.py` and `check_structure_tensor.py` produce the rank-correlation and morphology diagnostics quoted in the text.

The notebooks include their rendered tables and figures, so they can be inspected without starting a kernel; executing the cells recomputes every displayed value from the bundled data.

## 4. Data and code availability

DEM data come from the public Copernicus DEM GLO-30 product; synthetic fields are generated from analytic spectra with fixed random seeds and do not depend on external data.

All raw result tables are version-controlled in this repository. The per-field long tables under `outputs/stage1/` (e.g. `outputs/stage1/synth/raw_all.csv`) are the source of truth for every printed number; `outputs/stage2/spatial/` holds the four-window spatial results, and `outputs/stage3/` holds the morphology, ablation and verification results. `manuscript/` holds the printed-table numerical contract and all printed figures. Neither directory is excluded by `.gitignore`; only the full manuscript text (`manuscript/manuscript.tex`) and its author-side build script (`manuscript/build_cag.sh`) are deliberately excluded, and the full text is supplied to the editorial office separately.

For editorial verification, `scripts/verify_results.py` reads the six tabular environments in `manuscript/tables_contract.tex` and compares every printed value with a recomputation from the bundled raw files. That is why `python reproduce.py` completes on a fresh clone even though the full manuscript text is not published here.

- Repository: <https://github.com/czwchenzhun/anispec.git>
- Versioned release accompanying this submission (tag `v1.0.0`): <https://github.com/czwchenzhun/anispec/tree/v1.0.0>
- Permanent citable archive of this version (Zenodo v1.0.0 DOI): <https://doi.org/10.5281/zenodo.25113241>
- `krigax` source package: <https://github.com/czwchenzhun/krigax.git>

On a fresh clone, `python reproduce.py` recomputes all printed tables from the bundled raw files and exits 0; the same command runs in CI on every push (`.github/workflows/verify.yml`). `outputs/stage3/_dem_morphology_scan.json`, `_dem_morphology_shortlist.json` and the `*_rerun.json` / `*_wls.json` files are intermediate window-selection and independent-WLS diagnostics, not sources of printed numbers.
