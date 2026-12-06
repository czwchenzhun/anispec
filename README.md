# Submission package overview

This directory contains the manuscript and reproducible materials for *Differentiable anisotropic variogram fitting and kriging from non-negative spectra*. It provides the submission manuscript, the source of a general-purpose geostatistical package, a paper-specific adapter layer, experiment scripts, result data, and the minimal data needed to redraw the figures.

## 1. Manuscript

The submission manuscript is `manuscript/manuscript.tex`, typeset in the Elsevier CAS single-column layout and compiled with pdfLaTeX + BibTeX. The corresponding PDF is included for convenience; the `.tex` source is authoritative for any edits. The main text contains 4 figures and 3 tables, and the appendix contains 3 figures and 3 tables. The template class, style files, `cas-refs.bib` bibliography, and all printed figures are bundled, so compilation requires no external resources.

Run the following from `manuscript/`:

```bash
pdflatex manuscript.tex && bibtex manuscript \
  && pdflatex manuscript.tex && pdflatex manuscript.tex
```

Compilation uses only standard TeX commands; no scripts need to be run and no figures need to be regenerated.

## 2. Package layout

| Path | Contents |
|---|---|
| `manuscript/` | Submission source and PDF, CAS template class/style files and bibliography, and printed figures in `figs/` (7 referenced figures, 1 auxiliary figure, and 1 editable SVG source) |
| `data/` | Minimal Copernicus DEM GLO-30 native pixel blocks, window manifest, and tools for rebuilding and checking tiles from the public product |
| `krigax/` | Source snapshot of the general-purpose geostatistical package v0.1.0, with license, `NOTICE`, and built-in tests; can be installed independently or run directly without installation |
| `paperlib/` | Paper-specific adapter layer: DEM reading, S1–S9 synthetic fields, data structures, and shared plotting styles |
| `scripts/` | Organized by stage: `stage1/` fitting and long tables, `stage2/` spatialization and figure generation, `stage3/` independent checks such as morphology |
| `notebooks/` | Six group-level aggregate notebooks and two spatial-field readers; all display results as inline tables and figures |
| `outputs/` | `stage1/` per-field raw long tables, `stage2/spatial/` four-window spatial results, `stage3/` morphology and ablation results |

## 3. Environment and dependencies

- Numerical recomputation: Python 3.10+ with `numpy`, `scipy`, `jax`, and `jaxlib`.
- Figure redrawing: additionally `matplotlib` and `tifffile`; rebuilding the DEM from public tiles additionally requires `imagecodecs`.
- Running notebooks: additionally `pandas`, `matplotlib`, `jupyter`, `nbconvert`, `nbformat`, and `ipykernel`.
- Experiments use the JAX CPU backend by default; no GPU is required. The scripts add `krigax/src` to the module search path, so `krigax` need not be installed to run them; `pytest` is needed only for the package's own tests.

## 4. Reproduction workflow

The sole source of truth for the printed numbers is the per-field raw long tables in `outputs/stage1/`, and the spatial results are governed by the data in `outputs/stage2/spatial/`. `python reproduce.py` runs only the bundled DEM inventory check and the table recomputation; `python reproduce.py --list` prints the full dependency-ordered command sequence without executing it. The two default checks do not refit any model; the full sequence contains one fitting step (step 2b):

1. **Numerical layer**: the six group notebooks read the bundled long tables, recompute the aggregates, and display them as inline tables and figures.
2. **Spatial fields**: `stage2_spatial_fields.py` and `stage2_spatial_windows.py` reuse the bundled results by default; they refit only when explicitly passed `--refit`. `regen_spatial_mats.py` regenerates the nested Matérn prediction fields and their metrics for all eight windows from a single fitting run, so the NPZ archives, the per-window result files and `stage2_spatial_windows.json` share one source; `verify_results.py` recomputes the Mats RMSE from each stored prediction field and checks it against the printed table value. The fits were verified under Python 3.13, JAX 0.12.0, SciPy 1.16.3 and NumPy 2.5.2 on the CPU backend. Particle-swarm search followed by weighted least squares is non-convex, so a different numerical stack can reach a different local optimum for the nested Matérn baseline and change individual comparisons; the bundled result files are the source of truth for the printed numbers.
3. **Figures**: each printed figure has a single generator script; see `python reproduce.py --list` for the commands. Figure scripts redraw from bundled data without refitting. Redrawing overwrites the corresponding PNGs in `manuscript/figs/`.
4. **Morphology section**: `tab:dem_morph` prints both tiers of `dem_morphology_density.json`: the sparse rows use 64 conditioning points and the dense rows about 25% of grid points. `fit_dem_morphology_density.py --models Mats` refits only the nested Matérn rows in place, leaving the other three families untouched; `check_dem_correlations.py` and `check_structure_tensor.py` produce the rank-correlation and morphology diagnostics quoted in the text.

The notebooks include their rendered tables and figures, so they can be inspected without starting a kernel; executing the cells recomputes every displayed value from the bundled data.

## 5. Data and code availability

DEM data come from the public Copernicus DEM GLO-30 product; synthetic fields are generated from analytic spectra with fixed random seeds and do not depend on external data. The complete repository (data, notebooks, experiment scripts, and `krigax` source) is available at:

- <https://github.com/czwchenzhun/anispec.git>
- `krigax` source package: <https://github.com/czwchenzhun/krigax.git>
