# -*- coding: utf-8 -*-
"""Regenerate the nested-Matern layer of the eight spatialised DEM windows.

The Mats baseline is fitted by particle-swarm search followed by weighted
least squares. The search is non-convex, so the bundled NPZ prediction fields,
the per-window result files and the four-window summary must all come from the
same fitting run. This module rebuilds that layer for the four windows x two
conditioning tiers and rewrites, in place:

    outputs/stage2/spatial/stage2_{dense,sparse}*.npz       Mats__pred, Mats__var
    outputs/stage2/spatial/stage2_spatial_{dense,sparse}*.json   metrics.Mats
    outputs/stage2/spatial/stage2_spatial_windows.json            metrics.Mats

All other model families, the raw fields, the masks and the conditioning
indices are left unchanged in value. Running this module again in the
environment listed in README.md reproduces the bundled values.

Usage
    python scripts/stage2/regen_spatial_mats.py

Cost
    Eight particle-swarm fits plus kriging, roughly ten minutes on CPU.
"""
from __future__ import annotations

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
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'stage2'))

from paperlib import dem
from krigax.fitting.calibrate import fit_variogram

import stage2_spatial_fields as S

OUT = os.path.join(ROOT, 'outputs', 'stage2', 'spatial')
SITES = (
    ('D1_loess', 108.35, 35.35, 'stage2_%s.npz', 'stage2_spatial_%s.json', 'D1__'),
    ('D2_qilian', 97.35, 38.50, 'stage2_%s_D2_qilian.npz',
     'stage2_spatial_%s_D2_qilian.json', ''),
    ('D3_nemount', 126.35, 43.35, 'stage2_%s_D3_nemount.npz',
     'stage2_spatial_%s_D3_nemount.json', ''),
    ('D4_shills', 113.85, 25.35, 'stage2_%s_D4_shills.npz',
     'stage2_spatial_%s_D4_shills.json', ''),
)


def jload(path):
    with io.open(path, encoding='utf-8') as fh:
        return json.load(fh)


def jdump(path, obj):
    with io.open(path, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)


def group_indices(shape):
    ny, nx = shape
    rng = np.random.default_rng(S.SEED)
    dense = rng.choice(ny * nx, size=int(0.25 * ny * nx), replace=False)
    sparse = rng.choice(dense, size=64, replace=False)
    return (('dense', dense), ('sparse', sparse))


def fit_mats(z, mask2, cell_km, budget):
    vz = float(np.var(z.ravel()[mask2.ravel()]))
    floor = S.DELTA * vz
    masked = S.Problem.from_mask(z, cell_km, mask2, n_loocv=600,
                                 k_nbr=24, seed=0)
    prob = S.VariogramProblem.from_arrays(
        masked.gamma_emp, masked.weights, masked.dxy, masked.X, masked.z,
        k_nbr=24, cell=float(cell_km))
    t = time.time()
    mats = fit_variogram(prob, model='nested_matern', method='pso',
                         ks=S.KS, nus=S.NUS, selection='bestWLS',
                         cell=cell_km, floor=floor,
                         pso_particles=budget['particles'],
                         pso_iters=budget['iters'],
                         restarts=budget['restarts'], evaluate=False)
    return mats, floor, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true',
                    help='compute and report without writing any file')
    args = ap.parse_args()

    summary_path = os.path.join(OUT, 'stage2_spatial_windows.json')
    summary = jload(summary_path)
    report = []

    for site, lon, lat, npz_pattern, json_pattern, prefix in SITES:
        f = dem.dem_field(lon, lat, cell_m=S.CELL_M if hasattr(S, 'CELL_M')
                          else 120.0, n=128, detrend='quadratic')
        raw = np.asarray(f.z_raw, dtype=np.float64)
        ny, nx = raw.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        Xall = np.stack([f.x[xx.ravel()], f.y[yy.ravel()]], 1)

        for group, idx in group_indices((ny, nx)):
            mask = np.zeros(ny * nx, dtype=bool)
            mask[idx] = True
            mask2 = mask.reshape(ny, nx)
            z, trend, sigma = S.detrend_from_samples(raw, mask2)
            zflat = z.ravel()
            mats, floor, elapsed = fit_mats(z, mask2, f.cell_km, S.BUDGET)
            pred, var = S.krige_grid(mats.model, mats.params, Xall[idx],
                                     zflat[idx], Xall)
            rmse = float(np.sqrt(np.mean((pred[~mask] - zflat[~mask]) ** 2)))
            vm = float(np.mean(var[~mask]))
            tau2 = float(mats.model.nugget(mats.params))

            npz_path = os.path.join(OUT, npz_pattern % group)
            json_path = os.path.join(OUT, json_pattern % group)
            rec = jload(json_path)
            rc = float(rec['rmse_const'])
            mat_rmse = float(rec['metrics']['Mat']['rmse'])
            new_mats = dict(
                K=int(mats.K), rmse=rmse, krig_var_mean=vm,
                rmse_const=rc,
                absolute_imp=100.0 * (rc - rmse) / rc,
                tau2=tau2, n_steps='NA',
                runtime_s=round(elapsed, 2),
                paired_imp=100.0 * (rmse - mat_rmse) / mat_rmse)
            old = dict(rec['metrics']['Mats'])
            report.append(dict(site=site, group=group,
                               old_rmse=old['rmse'], new_rmse=rmse,
                               old_K=old['K'], new_K=int(mats.K),
                               old_var=old['krig_var_mean'], new_var=vm,
                               seconds=round(elapsed, 1)))
            print('%-11s %-6s K %s->%d  RMSE %.6f->%.6f  var %.4f->%.4f  %.1fs'
                  % (site, group, old['K'], int(mats.K), old['rmse'], rmse,
                     old['krig_var_mean'], vm, elapsed), flush=True)

            if args.dry_run:
                continue
            with np.load(npz_path) as d:
                arrays = {k: d[k] for k in d.files}
            arrays[prefix + 'Mats__pred'] = pred.reshape(ny, nx).astype(np.float32)
            arrays[prefix + 'Mats__var'] = var.reshape(ny, nx).astype(np.float32)
            np.savez_compressed(npz_path, **arrays)

            rec['metrics']['Mats'] = new_mats
            rec['metrics']['Mats']['paired_imp'] = new_mats['paired_imp']
            jdump(json_path, rec)
            summary[site][group]['metrics']['Mats'] = new_mats

    if not args.dry_run:
        jdump(summary_path, summary)
    print('done (%d fits)' % len(report), flush=True)


if __name__ == '__main__':
    main()
