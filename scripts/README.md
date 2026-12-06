# The `scripts/` directory

This directory keeps only scripts used directly or indirectly by the main
manuscript. Each script's module header documents the corresponding figure or
table, the claim it supports, its inputs and outputs, and the run command.

See `reproduce.py --list` for the full execution order; the entry point for
verifying the main manuscript's tables is `python scripts/verify_results.py`.

**Naming convention**: script names, output artifact names, and directory names
all use semantic names, with no section numbers or experiment numbers;
section correspondence is written only in the script header comments. Group
names follow "data family + purpose": `synth`, `alpha`, `synth_hole`,
`dem_windows`, `dem_size`, `dem_morph`.

## Directory organization

| Path | Responsibility | Corresponding manuscript item |
|---|---|---|
| `stage1/` | Fitting, aggregation, and derivation for the five sections of the results chapter, orchestrated by `run_experiments.py` | Source of truth for the raw long tables |
| `stage2/` | Four-window spatialization scripts and scripts generating the main manuscript figures | `tab:sparse_map`, 7 figures cited in the main text |
| `stage3/` | Supplementary comparisons for the morphology section, ablation diagnostics, and lag-count verification | `tab:dem_morph`, `fig:B:ablation`, lag-count convention in the main text |

The ten files in `stage1/` are divided by responsibility: `stage_progress.py`
provides console progress; `fit_kernel.py` is the shared kernel;
`fit_rest.py` / `fit_dem_size.py` fit according to the experimental protocols;
`report_rest.py` / `report_dem_size.py` / `derive_tables.py` aggregate or derive
from the per-field CSVs; `run_experiments.py` fixes the command order;
`stage1_archive.py` rebuilds the index. Resolution of grouped directories is
centralized in `stage1_paths.py`. Routine verification does not require
re-running the fits; use the bundled long tables directly.

## Sole generators of the figures

| Generator / function | Current main-manuscript item |
|---|---|
| `figs_paper.py::workflow` | `fig:workflow` (`fig01_workflow.png`) |
| `figs_paper.py::fig03_synth` | `fig:B:cases` (`fig03_synthetic_cases.png`) |
| `figs_dem.py::fig_spatial` | `fig:spatial` (`fig_spatial.png`) |
| `figs_dem.py::fig17_dem_morph` | `fig:dem_morph` (`fig17_dem_morph.png`) |
| `stage2_figs_summary.py::fig04` | `fig:synth_results` (`fig04_synthetic_results.png`) |
| `stage2_figs_summary.py::fig09` | `fig:B:ablation` (`fig09_ablation.png`) |
| `stage2_figs_hole.py` | `fig:B:hole` (`fig05_hole_effect.png`) |

Publication figures are written to `manuscript/figs/`; vector proofs and
auxiliary figures are stored separately in `outputs/stage2/figs_paper/`.
Neither is a pure runtime output artifact; both are on the delivery manifest.
The numbered entry points in the scripts, such as `fig01_workflow` / `fig04` /
`fig13`, are additional entry points, invoked only with an explicit `--only`;
the default entry point generates only the figures listed in the table above.

## Spatialization and morphology section

`stage2_spatial_fields.py` produces D1, and `stage2_spatial_windows.py` completes
D2–D4 and writes `stage2_spatial_windows.json` (the source of truth for the
annotations in table `tab:sparse_map` and figure `fig:spatial`); the order of
these two steps is fixed. `notebooks/spatial_fields_D1.ipynb` and
`notebooks/spatial_fields_D2_D4.ipynb` are interactive readers for the bundled
fields (input elevation and residual, kriged estimates, kriging variance,
signed error and metrics); the corresponding `.py` files are the executable
source of truth.

`regen_spatial_mats.py` regenerates the nested Matérn prediction fields and
their metrics for all eight spatialised windows from a single fitting run,
keeping the NPZ archives, the per-window result files and
`stage2_spatial_windows.json` consistent. It is the sole generator of those
Mats fields; `verify_results.py` recomputes their RMSE and checks it against
`tab:sparse_map` cell by cell.

Following the same protocol as spatialization, `fit_dem_morphology_density.py`
estimates the variogram separately with sparse 64 points and dense 25%
conditioning points at each of eight morphology windows, fits the four model
families separately, and produces `outputs/stage3/dem_morphology_density.json`;
`check_dem_morphology_density.py` recomputes both settings printed in table
`tab:dem_morph`.
This protocol separates the density effect from fitting differences, and shows
that the advantage of anisotropy over the spectral baseline narrows at the
dense end.

`fit_dem_morphology_anis_wls.py`, `fit_dem_morphology_mats.py`, and
`fit_dem_morphology_isos_baseline.py` generate independent WLS comparison
results. `dem_morphology_scan.py` / `dem_morphology_sites.py` maintain the
window list; `lag_effective.py` recomputes the effective lag counts listed in
the main-text section "Joint determination of sampling size and comparison
model capacity". `check_dem_tables.py` recomputes the same lag-count ranges
from `dem_sample_size_baseline.json`. `ablation.py` produces only the `basis`
section of `ablation.json` required by panel (b) of `fig:B:ablation`.

## Diagnostics quoted in the text

| Generator | Result file | Manuscript consumer |
|---|---|---|
| `stage3/check_dem_correlations.py` | `outputs/stage3/dem_correlations.json` | rank correlations, figure-panel `p` values, win counts and the clean-protocol cross-check |
| `stage3/check_structure_tensor.py` | `outputs/stage3/structure_tensor.json` | per-window banding ratios in appendix `tab:A:tensor` |

## Two result-file generators

| Generator | Result file | Manuscript consumer |
|---|---|---|
| `stage3/regen_sample_size_early.py` | `outputs/stage3/sample_size_early.json` | learning-curve panel (c) of `fig:B:ablation` |
| `stage3/regen_dem_sample_size_baseline.py` | `outputs/stage3/dem_sample_size_baseline.json` | effective lag ranges in `tab:sparse_n` via `lag_effective.py` |

Both scripts implement the experimental protocol (seeds, model set,
learning rates, evaluation splits) and write to a `.regen/` directory by
default so the bundled source of truth is never overwritten; use `--out` to
choose another destination. Each accepts reduced `--cases` / `--ns` / `--sites`
/ `--splits` arguments for a quick smoke test. The full runs take minutes to
hours and can differ slightly across JAX/compiler versions; the bundled
JSON remains the source of truth for all printed numbers.

## Runtime conventions

All paths are derived from the script locations and contain no machine-specific
absolute paths. The source of truth for numbers is the per-field raw long
tables in `outputs/stage1/`; the fitting scripts are non-idempotent and take
hours to run, so routine verification requires only
`python reproduce.py` and `python scripts/verify_results.py`.
