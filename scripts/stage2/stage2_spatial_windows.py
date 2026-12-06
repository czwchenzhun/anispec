# -*- coding: utf-8 -*-
"""Main manuscript spatial experiment - Step 2: D2-D4 windows and four-window summary.

Corresponding to the four-window numbers of table tab:sparse_map and the D1 panel of fig:spatial in the manuscript;
  stage2_spatial_windows.json is the source of truth for the four-window summary in Table 1 and Figure 3 annotations.

Supporting arguments
  D2-D4 are bit-for-bit consistent with the D1 protocol (same seed=11 prefix, 25% dense / 64-point sparse,
  same four conventional-calibration model families, same δ=0.02 and convergence criterion), enabling side-by-side comparison across windows.

Data sources
  Input: D2/D3/D4 windows from paperlib.dem.dem_field, and the two D1 JSON files
    produced in Step 1;
    Output: stage2_{dense,sparse}_<site>.npz, stage2_spatial_{dense,sparse}_<site>.json
    and stage2_spatial_windows.json (four-window summary).

Usage
  python scripts/stage2/stage2_spatial_windows.py            # reuse bundled results by default
  python scripts/stage2/stage2_spatial_windows.py --refit    # refit D2-D4

Prerequisites and cost
  Must run after stage2_spatial_fields.py (D1 reuses existing artefacts and is not rerun).
  PSO is sensitive to the numerical environment, and the printed numbers take the bundled results as the source of truth; --refit is only for protocol development
  and may not reproduce them bit-for-bit. notebooks/spatial_fields_D2_D4.ipynb is the reading version; this file is the source of truth for execution.
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'krigax', 'src'))

import jax.numpy as jnp
from paperlib import dem
from krigax import kriging

import stage2_spatial_fields as S

OUT = os.path.join(ROOT, 'outputs', 'stage2', 'spatial')
CELL_M, NGRID = 120.0, 128
SEED = S.SEED
DELTA = S.DELTA
MODELS = S.MODELS

# The four windows' southwest corners match the 24-window list in dem_bundle.py; D1 and D2-D4 share the same protocol.
SITES = [
    ('D1_loess', 108.35, 35.35),
    ('D2_qilian', 97.35, 38.50),
    ('D3_nemount', 126.35, 43.35),
    ('D4_shills', 113.85, 25.35),
]


def run_site(site, lon, lat, fh):
    """Run the dense and sparse groups for a single window, returning metrics for both groups."""
    f = dem.dem_field(lon, lat, cell_m=CELL_M, n=NGRID,
                      detrend='quadratic')
    raw = np.asarray(f.z_raw, dtype=np.float64)
    ny, nx = raw.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    Xall = np.stack([f.x[xx.ravel()], f.y[yy.ravel()]], 1)
    rng = np.random.default_rng(SEED)
    dense_idx = rng.choice(ny * nx, size=int(0.25 * ny * nx), replace=False)
    sparse_idx = rng.choice(dense_idx, size=64, replace=False)
    S.log(fh, 'FIELD %s (%.2f,%.2f) shape=%s cell_km=%.6f dense=%d sparse=%d subset=%s'
          % (site, lon, lat, raw.shape, f.cell_km, len(dense_idx),
             len(sparse_idx), bool(np.all(np.isin(sparse_idx, dense_idx)))))

    recs = {}
    for grp, idx in (('dense', dense_idx), ('sparse', sparse_idx)):
        mask = np.zeros(ny * nx, dtype=bool)
        mask[idx] = True
        mask2 = mask.reshape(ny, nx)
        z, trend, sigma = S.detrend_from_samples(raw, mask2)
        zflat = z.ravel()
        vz = float(np.var(zflat[mask]))
        floor = DELTA * vz
        masked = S.Problem.from_mask(z, f.cell_km, mask2, n_loocv=600,
                                      k_nbr=24, seed=0)
        prob = S.VariogramProblem.from_arrays(
            masked.gamma_emp, masked.weights, masked.dxy, masked.X, masked.z,
            k_nbr=24, cell=float(f.cell_km))
        S.log(fh, '%s %s n_cond=%d n_eval=%d Var(z|cond)=%.6f floor=%.6f'
              % (site, grp, int(mask.sum()), int((~mask).sum()), vz, floor))
        t0 = time.time()
        local = S.fit_four(prob, f.cell_km, floor, S.BUDGET, fh, (ny, nx))
        S.log(fh, '%s %s fit done %.1fs' % (site, grp, time.time() - t0))

        Xtr, ztr = Xall[idx], zflat[idx]
        arrays = dict(raw=raw.astype(np.float32), z=z.astype(np.float32),
                      mask=mask2, trend=trend.astype(np.float32),
                      sigma=np.array(sigma), cell_km=np.array(f.cell_km),
                      cond_idx=np.asarray(idx, dtype=np.int64))
        metrics = {}
        cmean = float(np.mean(ztr))
        rmse_const = float(np.sqrt(np.mean((cmean - zflat[~mask]) ** 2)))
        for mname in MODELS:
            b = local[mname]
            pred, var = S.krige_grid(b['model'], b['params'], Xtr, ztr, Xall)
            arrays['%s__pred' % mname] = pred.reshape(ny, nx).astype(np.float32)
            arrays['%s__var' % mname] = var.reshape(ny, nx).astype(np.float32)
            e = pred[~mask] - zflat[~mask]
            rmse = float(np.sqrt(np.mean(e ** 2)))
            vm = float(np.mean(var[~mask]))
            metrics[mname] = dict(
                K=(b['K'] if b['K'] is not None else 'NA'),
                rmse=rmse, krig_var_mean=vm,
                absolute_imp=100.0 * (rmse_const - rmse) / rmse_const,
                tau2=float(b['model'].nugget(b['params'])),
                runtime_s=round(b['runtime'], 2))
            S.log(fh, '%s %s %-5s K=%-4s RMSE=%.6f var=%.6f abs=%.3f%%' %
                  (site, grp, mname, metrics[mname]['K'], rmse, vm,
                   metrics[mname]['absolute_imp']))
        for mname in MODELS:
            metrics[mname]['paired_imp'] = (
                100.0 * (metrics[mname]['rmse'] - metrics['Mat']['rmse']) /
                metrics['Mat']['rmse'])
        np.savez_compressed(
            os.path.join(OUT, 'stage2_%s_%s.npz' % (grp, site)), **arrays)
        recs[grp] = dict(
            site=site, group=grp, grid=[ny, nx], cell_km=float(f.cell_km),
            delta=DELTA, seed=SEED, lon0=lon, lat0=lat,
            n_cond=int(mask.sum()), n_eval=int((~mask).sum()),
            sigma=sigma, var_cond=vz, rmse_const=rmse_const,
            calib='WLS', alpha=1.0, models=S.LABELS,
            budget=S.BUDGET, metrics=metrics)
        with io.open(os.path.join(OUT, 'stage2_spatial_%s_%s.json' % (grp, site)),
                    'w', encoding='utf-8', newline='\n') as fp:
            json.dump(recs[grp], fp, ensure_ascii=False, indent=1)
        S.log(fh, '%s %s written' % (site, grp))
    return recs


def d1_from_existing():
    """Reuse existing D1 artefacts without refitting; read metrics back from the two existing JSON files."""
    recs = {}
    for grp in ('dense', 'sparse'):
        p = os.path.join(OUT, 'stage2_spatial_%s.json' % grp)
        with io.open(p, encoding='utf-8') as fh:
            d = json.load(fh)
        recs[grp] = dict(site='D1_loess', group=grp, grid=d['grid'],
                         cell_km=d['cell_km'], delta=d['delta'], seed=d['seed'],
                         lon0=SITES[0][1], lat0=SITES[0][2],
                         n_cond=d['n_cond'], n_eval=d['n_eval'],
                         sigma=d['sigma'], var_cond=d['var_cond'],
                         rmse_const=d['rmse_const'], calib='WLS', alpha=1.0,
                         models=S.LABELS, budget=S.BUDGET, metrics=d['metrics'])
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refit', action='store_true',
                    help='refit D2-D4; by default reuse the bundled results (source of truth for printed numbers)')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    archived = [os.path.join(OUT, 'stage2_spatial_windows.json')]
    for grp in ('dense', 'sparse'):
        archived += [os.path.join(OUT, 'stage2_%s_%s.npz' % (grp, s))
                     for s in ('D2_qilian', 'D3_nemount', 'D4_shills')]
        archived += [os.path.join(OUT, 'stage2_spatial_%s_%s.json' % (grp, s))
                     for s in ('D2_qilian', 'D3_nemount', 'D4_shills')]
    if not args.refit and all(os.path.exists(p) for p in archived):
        print('D2–D4 spatial results reused; pass --refit to recompute fits')
        return
    fh = io.open(os.path.join(OUT, '_windows_log.txt'), 'w', encoding='utf-8',
                 newline='\n')
    t0 = time.time()
    summary = {'D1_loess': d1_from_existing()}
    for site, lon, lat in SITES[1:]:
        summary[site] = run_site(site, lon, lat, fh)
    with io.open(os.path.join(OUT, 'stage2_spatial_windows.json'), 'w',
                 encoding='utf-8', newline='\n') as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1)
    S.log(fh, 'ALL DONE %.1fs' % (time.time() - t0))
    fh.close()
    print('four-window spatial fields written to', OUT)


if __name__ == '__main__':
    main()
