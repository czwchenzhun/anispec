# -*- coding: utf-8 -*-
"""Generate the regular WLS baseline for Mats on the morphological-differentiation windows (PSO searches K, WLS selects K).

Background
----------
Table tab:dem_morph in the main manuscript presents Mat and Mats in separate columns rather
  than merging them into a single classical baseline. The result file contains only K=2/4 WLS rows
  for Mat; this script generates the Mats rows for 8 windows following the main-text protocol
  for regular Mats WLS.

Protocol
--------
  dem_field(lon0, lat0, cell_m=120, n=128, detrend='quadratic')
  Problem.build(f, n_loocv=600, k_nbr=24, seed=0)
  delta = 0.05 * Var(z)
  make_split(seed=11+s), s=0..2
  fit_variogram(model='nested_matern', method='pso', ks=2..6,
                selection='bestWLS', nus=NUS, floor=delta*Var(z),
                particles=24, iters=150, restarts=2, seed=0)

Output
------
  outputs/stage3/dem_morphology_mats_wls.json

Running
-------
  python scripts/stage3/fit_dem_morphology_mats.py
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

import jax.numpy as jnp

from paperlib import dem
from krigax import fitting as fit
from krigax import kriging
from krigax.fitting.pso import MaternBounds

warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'outputs', 'stage3')
DEFAULT_SITES = os.path.join(OUT, 'dem_morphology_sites.json')
DEFAULT_OUT = os.path.join(OUT, 'dem_morphology_mats_wls.json')

KS = (2, 3, 4, 5, 6)
NUS = {
    2: (0.5, 1.5),
    3: (0.5, 1.5, 2.5),
    4: (0.5, 1.5, 2.5, 'gau'),
    5: (0.5, 0.5, 1.5, 2.5, 'gau'),
    6: (0.5, 0.5, 1.5, 2.5, 'gau', 1.5),
}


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
    ap.add_argument('--case', default='')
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
        if any(r.get('case') == name and r.get('model') == 'Mats'
               for r in rows):
            print('skip %s' % name, flush=True)
            continue
        t0 = time.time()
        f = dem.dem_field(s['lon0'], s['lat0'], cell_m=120.0, n=128,
                          detrend='quadratic')
        z = np.asarray(f.z, dtype=np.float64)
        cell = float(f.cell_km)
        x = np.asarray(f.x)
        y = np.asarray(f.y)
        prob = fit.Problem.build(f, n_loocv=600, k_nbr=24, seed=0)
        vz = float(np.var(z))
        w = np.asarray(prob.weights, dtype=np.float64)
        g_ref = np.asarray(prob.gamma_emp, dtype=np.float64)
        # fit_nested_pso needs ess_w for AIC/BIC; protocol.Problem does not carry this
        # attribute, so add it using the same formula as VariogramProblem.ess_w
        # (without changing the variogram or the weights).
        prob.ess_w = float(w.sum() ** 2 / max(np.sum(w * w), 1e-30))
        splits = [make_split(x, y, z, 11 + k)
                  for k in range(args.splits)]
        N = int(2 ** np.ceil(np.log2(1.4 * max(z.shape))))

        # fit_variogram(method='pso') derives bounds internally from prob.cell; the
        # Problem.build used in this section does not carry a cell attribute, so we supply
        # bounds explicitly using the same formula and call fit_nested_pso directly, keeping
        # the protocol consistent with the Mats of stage2_spatial_fields.
        bounds = MaternBounds.from_cell(cell, scale=float(np.std(z)),
                                        n_cells=max(z.shape))
        pso = fit.fit_nested_pso(
            prob, ks=KS, nus=NUS, floor=args.delta * vz, bounds=bounds,
            selection='bestWLS', pso_particles=24, pso_iters=150,
            max_nfev=180, restarts=2, seed=0, verbose=False)
        chosen = pso['selected']
        mf, p, K = chosen['model'], chosen['params'], int(chosen['K'])
        ev = evaluate(mf, p, prob, w, g_ref, splits, args.batch)
        rec = dict(case=name, kind='dem', label=s.get('label', ''),
                   model='Mats', K=K, restart=0, calib='wls_ls',
                   nus=list(NUS[K]), n_params=int(mf.n_params),
                   n_splits=len(splits), delta=args.delta, cell_km=cell,
                   shape=[z.shape[0], z.shape[1]], secs=time.time() - t0,
                   solver=dict(solver='memetic-PSO+bestWLS', K=K),
                   **ev)
        rows.append(rec)
        save()
        print('%-12s K=%d eps=%.4f RMSE=%.4f const=%.4f (%.0fs)'
              % (name, K, ev['eps_gamma'], ev['rmse_eval'],
                 ev['rmse_const'], rec['secs']), flush=True)

    print('\nDONE total %.1f min -> %s'
          % ((time.time() - t_all) / 60, args.out), flush=True)


if __name__ == '__main__':
    main()
