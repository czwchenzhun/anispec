# -*- coding: utf-8 -*-
"""Generate the regular WLS calibration results for AniS needed by table tab:dem_morph in the main manuscript.

Background
----------
The AniS column of table tab:dem_morph in the main manuscript uses the regular WLS rows
  (``calib='wls_adam'``, alpha=1.0), following the same protocol as the Mat/Mats comparisons.
  This script generates results for 8 windows using the same Problem and the same
  set of three-split evaluation sets.

Output
------
``outputs/stage3/dem_morphology_windows_anis_wls.json``
    one row per (case, restart), with fields compatible with the other morphology results.

Running
-------
    python scripts/stage3/fit_dem_morphology_anis_wls.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'krigax', 'src'))

import jax
import jax.numpy as jnp

from paperlib import dem
from krigax import fitting as fit
from krigax import kriging
from krigax import models

warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'outputs', 'stage3')
DEFAULT_SITES = os.path.join(OUT, 'dem_morphology_sites.json')
DEFAULT_OUT = os.path.join(OUT,
                           'dem_morphology_windows_anis_wls.json')


def make_split(x, y, z, seed):
    """25% conditioning / every-other-point evaluation split, consistent with the morphology-section protocol."""
    ny, nx = z.shape
    rng = np.random.default_rng(seed)
    flat = rng.choice(ny * nx, size=int(0.25 * ny * nx), replace=False)
    ti, tj = np.unravel_index(flat, (ny, nx))
    Xtr = np.stack([x[tj], y[ti]], 1)
    ztr = z[ti, tj]
    pi, pj = np.mgrid[0:ny:2, 0:nx:2]
    pi_f, pj_f = pi.ravel(), pj.ravel()
    keep = ~np.isin(pi_f * nx + pj_f, flat)
    pi_f, pj_f = pi_f[keep], pj_f[keep]
    Xpr = np.stack([x[pj_f], y[pi_f]], 1)
    return Xtr, ztr, Xpr, z[pi_f, pj_f]


def perturbed_init_spec(m, restart):
    """Parameterization for the second spectral starting point."""
    p0 = m.init_params(seed=restart)
    if restart == 0:
        return p0
    rng = np.random.default_rng(5100 + restart)
    p0['log_w'] = jnp.asarray(
        np.asarray(p0['log_w']) +
        rng.normal(0.0, 0.5, len(np.asarray(p0['log_w']))))
    if 'raw_t' in p0:
        p0['raw_t'] = jnp.asarray(
            np.asarray(p0['raw_t']) +
            rng.normal(0.0, 0.8, len(np.asarray(p0['raw_t']))))
    return p0


def calibrate_wls(mf, p0, prob, lr=4e-2):
    """Regular AniS WLS: alpha=1, with Adam plus the convergence criterion."""
    p, h = fit.fit_until_converged(
        mf, p0, prob, alpha=1.0, lr=lr, chunk=400, max_chunks=6,
        tol=2e-3, verbose=False)
    info = dict(nfev=int(h['steps']), njev=int(h['steps']),
                cost=float('nan'), optimality=float('nan'), status=0,
                steps=int(h['steps']), chunks=int(h['chunks']))
    return p, info


def evaluate(mf, p, prob, w, g_ref, splits, batch=256):
    fn07, aux07 = fit.make_loss(mf, prob, alpha=0.7)
    fn10, _ = fit.make_loss(mf, prob, alpha=1.0)
    g = np.asarray(mf.gamma(p, prob.dxy), dtype=np.float64)
    eps = float(np.sqrt(np.sum(w * (g - g_ref) ** 2)))
    lo = kriging.loocv(mf, p, prob.X, prob.z, k=24)
    rmses, consts, n_ev, n_cond = [], [], 0, 0
    for Xtr, ztr, Xev, zev in splits:
        Xtr_j = jnp.asarray(Xtr)
        ztr_j = jnp.asarray(ztr)
        Xev_j = jnp.asarray(Xev)
        pred = np.empty(len(zev))
        for s in range(0, len(zev), batch):
            sl = slice(s, min(s + batch, len(zev)))
            pm, _ = kriging.krige(mf, p, Xtr_j, ztr_j, Xev_j[sl], k=32)
            pred[sl] = np.asarray(pm)
        rmses.append(float(np.sqrt(np.mean((pred - zev) ** 2))))
        consts.append(float(np.sqrt(np.mean(
            (float(np.mean(ztr)) - zev) ** 2))))
        n_ev, n_cond = len(zev), len(ztr)
    a = aux07(p)
    return dict(loss_joint=float(fn07(p)), loss_wls=float(fn10(p)),
                loss_var=float(a['lv']), loss_loocv=float(a['ll']),
                eps_gamma=eps, loocv_rmse=float(lo['rmse']),
                rmse_eval=float(np.mean(rmses)),
                rmse_eval_std=float(np.std(rmses)),
                rmse_eval_splits=[float(v) for v in rmses],
                rmse_const=float(np.mean(consts)),
                tau2=float(mf.nugget(p)),
                n_eval=n_ev, n_cond=n_cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sites', default=DEFAULT_SITES)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--case', default='', help='run only the specified cases, comma-separated')
    ap.add_argument('--restarts', type=int, default=2)
    ap.add_argument('--splits', type=int, default=3)
    ap.add_argument('--delta', type=float, default=0.05)
    ap.add_argument('--batch', type=int, default=256)
    args = ap.parse_args()

    with open(args.sites, encoding='utf-8') as fh:
        sites = json.load(fh)
    cases = [x for x in args.case.split(',') if x]
    if cases:
        sites = [s for s in sites if s['name'] in cases]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    if os.path.exists(args.out):
        with open(args.out, encoding='utf-8') as fh:
            rows = json.load(fh)

    def save():
        with open(args.out, 'w', encoding='utf-8') as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=1, default=float)

    t_all = time.time()
    for s in sites:
        name = s['name']
        f = dem.dem_field(s['lon0'], s['lat0'], cell_m=120.0, n=128,
                          detrend='quadratic')
        z = np.asarray(f.z, dtype=np.float64)
        cell = float(f.cell_km)
        x = np.asarray(f.x)
        y = np.asarray(f.y)
        prob = fit.Problem.build(f, n_loocv=600, k_nbr=24, seed=0)
        w = np.asarray(prob.weights, dtype=np.float64)
        g_ref = np.asarray(prob.gamma_emp, dtype=np.float64)
        splits = [make_split(x, y, z, 11 + k)
                  for k in range(args.splits)]
        vz = float(np.var(z))
        delta = args.delta
        N = int(2 ** np.ceil(np.log2(1.4 * max(z.shape))))

        print('\n' + '=' * 78, flush=True)
        print('%s grid=%s n_cond=%d n_eval=%d Var=%.4f'
              % (name, z.shape, len(splits[0][1]), len(splits[0][3]), vz),
              flush=True)

        for restart in range(args.restarts):
            if any(r.get('case') == name and r.get('model') == 'AniS'
                   and r.get('calib') == 'wls_adam'
                   and r.get('restart') == restart for r in rows):
                print('   skip AniS wls_adam r=%d' % restart, flush=True)
                continue
            t0 = time.time()
            m = models.SpectralModel(N=N, dh=cell, window='hann', n_ang=12)
            p0 = perturbed_init_spec(m, restart)
            mf = models.NuggetFloor(m, delta * vz)
            p, info = calibrate_wls(mf, p0, prob)
            ev = evaluate(mf, p, prob, w, g_ref, splits, args.batch)
            rec = dict(case=name, kind='dem', label=s.get('label', ''),
                       model='AniS', K=0, restart=restart,
                       calib='wls_adam', nus=[],
                       n_params=int(m.n_params),
                       n_splits=len(splits), delta=delta,
                       cell_km=cell, shape=[z.shape[0], z.shape[1]],
                       secs=time.time() - t0, solver=info,
                       params=m.describe(p), **ev)
            rows.append(rec)
            save()
            print('   AniS wls_adam r=%d eps=%.4f RMSE=%.4f const=%.4f '
                  '(%.0fs)'
                  % (restart, ev['eps_gamma'], ev['rmse_eval'],
                     ev['rmse_const'], rec['secs']), flush=True)

    print('\nDONE total %.1f min -> %s'
          % ((time.time() - t_all) / 60, args.out), flush=True)


if __name__ == '__main__':
    main()
