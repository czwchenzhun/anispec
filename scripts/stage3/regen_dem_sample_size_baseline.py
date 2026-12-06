# -*- coding: utf-8 -*-
"""Regenerate the DEM sample-size scan that supplies the lag-count column of tab:sparse_n.

The file ``outputs/stage3/dem_sample_size_baseline.json`` has
180 rows = 4 sites x 3 models (Mat1, Mat2, AniS) x 3 splits x 9 n levels. It is
read by ``scripts/stage3/lag_effective.py::dem_lag_ranges`` to back out each
site's point-selection protocol; the resulting effective lag ranges are
independent-recomputed by ``scripts/verify_results.py`` against the printed
table. This script generates that table from the bundled DEM tiles.

Protocol
  Fixed evaluation set (25% of grid points) shared by all n and all splits;
  conditioning points drawn as nested prefixes from the remaining 75% pool;
  full-window quadratic detrend and standardization; alpha = 0.7, delta = 0.05,
  convergence tol = 2e-3, k = 24 LOOCV, k = 32 local ordinary kriging.
  The model named Spec here is written as AniS in the result file.

Data sources / output
  Input: bundled DEM tiles via paperlib/dem.py.
  Output: one row per (site, split, n, model) with these fields:
    site, desc, lon0, lat0, split, n, model, n_eval, n_pool, n_lags, loocv_n,
    cell_m, shape, delta, var_z, n_steps, tau2, eps_emp, eps_emp_ref, eps_ref,
    emp_dev_ref, loocv_rmse, rmse_eval, rmse_const, krig_var_mean, norm_rmse, secs.
  Default output is a .regen/ directory; the bundled result is never overwritten.

Running
  python scripts/stage3/regen_dem_sample_size_baseline.py
  python scripts/stage3/regen_dem_sample_size_baseline.py --sites D1_loess --ns 32,128 --splits 0 --out /tmp/regen.json

Prerequisites and cost
  Requires JAX; full run is hour-scale. Fixed seeds make the protocol
  reproducible, but small numerical differences across JAX/compiler versions
  are possible; the bundled JSON remains the source of truth for the printed
  numbers.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'krigax', 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'stage3'))
import jax.numpy as jnp  # noqa: E402
from paperlib import dem  # noqa: E402
from krigax import models, fitting as fit, kriging, variogram as vg  # noqa: E402
from lag_effective import lag_counts  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, 'outputs', 'stage3', '.regen',
                           'dem_sample_size_baseline.json')
SITES = [
    ('D1_loess', 108.35, 35.35, 'loess plateau (gullied)'),
    ('D2_qilian', 97.35, 38.50, 'Qilian / Qaidam'),
    ('D3_nemount', 126.35, 43.35, 'northeastern mountains'),
    ('D4_shills', 113.85, 25.00, 'southern hills'),
]
MODELS = ('Mat1', 'Mat2', 'Spec')  # written as AniS in the result file
LR = {'Mat1': 2e-2, 'Mat2': 2e-2, 'Spec': 4e-2}
ARCHIVE_NAME = {'Mat1': 'Mat1', 'Mat2': 'Mat2', 'Spec': 'AniS'}


def build_models(shape, cell):
    N = int(2 ** np.ceil(np.log2(1.4 * max(shape))))
    return {
        'Mat1': models.MaternModel(n_comp=1, nus=(1.5,)),
        'Mat2': models.MaternModel(n_comp=2, nus=(0.5, 1.5)),
        'Spec': models.SpectralModel(N=N, dh=cell, window='hann', n_ang=12),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sites', default='',
                    help='comma-separated site prefixes; empty runs all four')
    ap.add_argument('--ns', default='32,64,128,256,512,1024,2048,4096,8192')
    ap.add_argument('--splits', type=int, default=2)
    ap.add_argument('--robust-splits', type=int, default=0)
    ap.add_argument('--robust-ns', default='64,512,4096')
    ap.add_argument('--split-offset', type=int, default=0)
    ap.add_argument('--frac-eval', type=float, default=0.25)
    ap.add_argument('--seed-eval', type=int, default=9000)
    ap.add_argument('--delta', type=float, default=0.05)
    ap.add_argument('--loocv', type=int, default=600)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--out', default=DEFAULT_OUT)
    args = ap.parse_args()

    NS = [int(v) for v in args.ns.split(',')]
    RNS = [int(v) for v in args.robust_ns.split(',')] if args.robust_ns else []
    sel = [s for s in SITES if not args.sites or s[0] in args.sites.split(',')]
    FJSON = args.out
    rows = []
    if os.path.exists(FJSON):
        with io.open(FJSON, encoding='utf-8') as fh:
            rows = json.load(fh)

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(FJSON)), exist_ok=True)
        with io.open(FJSON, 'w', encoding='utf-8') as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=1, default=float)

    t_all = time.time()
    for si, (name, lon0, lat0, desc) in enumerate(sel):
        f = dem.dem_field(lon0, lat0, cell_m=120.0, n=128,
                          detrend='quadratic')
        z0 = np.asarray(f.z, dtype=np.float64)
        ny, nx = z0.shape
        cell = float(f.cell_km)
        vz = float(np.var(z0))
        nall = ny * nx
        rng_e = np.random.default_rng(args.seed_eval + si)
        perm_e = rng_e.permutation(nall)
        n_eval = int(round(args.frac_eval * nall))
        ev_flat = np.sort(perm_e[:n_eval])
        pool = perm_e[n_eval:]
        ev_i, ev_j = np.unravel_index(ev_flat, (ny, nx))
        Xev = np.stack([ev_j * cell, ev_i * cell], 1)
        zev = z0[ev_i, ev_j]
        gam_ref, n_full = vg.variogram_map(z0)
        dxy, _ = vg.lag_vectors(ny, nx, cell)
        w_ref = np.asarray(vg.loss_weights(n_full, dxy, cell,
                                          hmax_frac=0.5), dtype=np.float64)
        w_ref /= w_ref.sum()
        print('\n' + '=' * 78, flush=True)
        print('%s %s grid=%s cell=%.1f m n_eval=%d n_pool=%d Var(z0)=%.4f'
              % (name, desc, z0.shape, cell * 1000, n_eval, len(pool), vz),
              flush=True)

        for split_raw in range(args.splits + args.robust_splits):
            split = split_raw + args.split_offset
            ns_run = NS if split_raw < args.splits else RNS
            rng_s = np.random.default_rng(2027 + 100 * split)
            order = pool[rng_s.permutation(len(pool))]
            for n in ns_run:
                n = int(min(n, len(order)))
                flat = order[:n]
                mask = np.zeros((ny, nx), dtype=bool)
                mask.ravel()[flat] = True
                ti, tj = np.where(mask)
                Xtr = np.stack([tj * cell, ti * cell], 1)
                ztr = z0[ti, tj]
                prob = fit.Problem.from_mask(z0, cell, mask,
                                             n_loocv=args.loocv, k_nbr=24,
                                             seed=split)
                w_n = np.asarray(prob.weights, dtype=np.float64)
                g_emp = np.asarray(prob.gamma_emp, dtype=np.float64)
                n_lags = lag_counts(z0.shape, cell, mask)[0]
                emp_dev_ref = float(np.sqrt(np.sum(w_ref *
                                                   (g_emp - gam_ref) ** 2)))
                const_pred = float(ztr.mean())
                rmse_const = float(np.sqrt(np.mean((const_pred - zev) ** 2)))
                loocv_n = int(len(prob.X))
                Xtr_j, ztr_j = jnp.asarray(Xtr), jnp.asarray(ztr)
                mset = build_models(z0.shape, cell)
                for mname in MODELS:
                    if any(r.get('site') == name and r.get('split') == split
                           and r.get('n') == n
                           and r.get('model') == ARCHIVE_NAME[mname]
                           for r in rows):
                        continue
                    t0 = time.time()
                    m = mset[mname]
                    mf = models.NuggetFloor(m, args.delta * vz)
                    p, h = fit.fit_until_converged(
                        mf, m.init_params(seed=0), prob, alpha=0.7,
                        lr=LR[mname], chunk=400, max_chunks=6, tol=2e-3,
                        verbose=False)
                    g = np.asarray(mf.gamma(p, prob.dxy), dtype=np.float64)
                    eps_emp = float(np.sqrt(np.sum(w_n * (g - g_emp) ** 2)))
                    eps_emp_ref = float(np.sqrt(np.sum(w_ref *
                                                       (g - g_emp) ** 2)))
                    eps_ref = float(np.sqrt(np.sum(w_ref *
                                                   (g - gam_ref) ** 2)))
                    tau2 = float(mf.nugget(p))
                    lo = kriging.loocv(mf, p, prob.X, prob.z, k=24)
                    pred = np.empty(n_eval)
                    var = np.empty(n_eval)
                    for s in range(0, n_eval, args.batch):
                        sl = slice(s, min(s + args.batch, n_eval))
                        pm, pv = kriging.krige(mf, p, Xtr_j, ztr_j,
                                               jnp.asarray(Xev[sl]), k=32)
                        pred[sl] = np.asarray(pm)
                        var[sl] = np.asarray(pv)
                    ee = pred - zev
                    vv = np.maximum(var, 1e-12)
                    rmse = float(np.sqrt(np.mean(ee ** 2)))
                    rows.append(dict(
                        site=name, desc=desc, lon0=lon0, lat0=lat0,
                        split=split, n=n, model=ARCHIVE_NAME[mname],
                        n_eval=int(n_eval), n_pool=int(len(pool)),
                        n_lags=n_lags, loocv_n=loocv_n,
                        cell_m=float(cell * 1000), shape=[ny, nx],
                        delta=args.delta, var_z=vz,
                        n_steps=int(h['steps']), tau2=tau2,
                        eps_emp=eps_emp, eps_emp_ref=eps_emp_ref,
                        eps_ref=eps_ref, emp_dev_ref=emp_dev_ref,
                        loocv_rmse=float(lo['rmse']), rmse_eval=rmse,
                        rmse_const=rmse_const,
                        krig_var_mean=float(np.mean(vv)),
                        norm_rmse=float(np.sqrt(np.mean(ee ** 2 / vv))),
                        secs=time.time() - t0))
                    save()
                    print('   %-5s split=%d n=%5d lags=%4d eps_emp=%.4f '
                          'eps_ref=%.4f loo=%.4f RMSE=%.4f const=%.4f '
                          'tau2=%.3f (%4d steps, %.0fs)'
                          % (ARCHIVE_NAME[mname], split, n, n_lags,
                             eps_emp, eps_ref, rows[-1]['loocv_rmse'],
                             rmse, rmse_const, tau2, rows[-1]['n_steps'],
                             rows[-1]['secs']), flush=True)
    print('\nDONE %.1f min -> %s' % ((time.time() - t_all) / 60, FJSON))


if __name__ == '__main__':
    main()
