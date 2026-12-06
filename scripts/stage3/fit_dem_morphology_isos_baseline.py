# -*- coding: utf-8 -*-
"""Generate and verify the isotropic Shapiro--Botha (IsoS) baseline for table tab:dem_morph in the main manuscript.

Background
----------
The output ``dem_morphology_isos_baseline_protocol.json`` is generated with
  ``--node-mode protocol`` and supplies the main-manuscript table.
  Both share the Problem, delta, and three-split evaluation points with Mat/AniS; this output is
  used to verify baseline consistency.

Protocol (consistent with regular AniS WLS)
------------------------------------------------------------
  dem_field(lon0, lat0, cell_m=120, n=128, detrend='quadratic')
  Problem.build(f, n_loocv=600, k_nbr=24, seed=0)
  delta = 0.05 * Var(z)
  make_split(seed=11+s), s=0..2
  ShapiroBothaModel(n_freq=30) + NNLS closed-form weights (no nugget floor in the fit)
  apply NuggetFloor(m, 0.05*Var(z)) at evaluation time

Output
------
  outputs/stage3/dem_morphology_isos_baseline_rerun.json

Running
-------
  python scripts/stage3/fit_dem_morphology_isos_baseline.py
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
from krigax import models
from krigax.fitting.calibrate import fit_variogram

warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'outputs', 'stage3')
DEFAULT_SITES = os.path.join(OUT, 'dem_morphology_sites.json')
DEFAULT_OUT = os.path.join(OUT,
                           'dem_morphology_isos_baseline_rerun.json')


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sites', default=DEFAULT_SITES)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--case', default='')
    ap.add_argument('--n-freq', type=int, default=30)
    ap.add_argument('--t-min', type=float, default=1e-3)
    ap.add_argument('--t-max', type=float, default=0.3)
    ap.add_argument('--node-mode', choices=('log', 'roots', 'protocol'),
                    default='log',
                    help='protocol = t range derived by fit_variogram from cell/N')
    ap.add_argument('--rmax', type=float, default=0.0,
                    help='maximum lag in roots mode; 0 means take the maximum of prob.dxy')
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
        if any(r.get('case') == name and r.get('model') == 'IsoS'
               for r in rows):
            print('skip %s' % name, flush=True)
            continue
        t0 = time.time()
        f = dem.dem_field(s['lon0'], s['lat0'], cell_m=120.0, n=128,
                          detrend='quadratic')
        z = np.asarray(f.z, dtype=np.float64)
        x = np.asarray(f.x)
        y = np.asarray(f.y)
        prob = fit.Problem.build(f, n_loocv=600, k_nbr=24, seed=0)
        vz = float(np.var(z))
        w = np.asarray(prob.weights, dtype=np.float64)
        g_ref = np.asarray(prob.gamma_emp, dtype=np.float64)
        splits = [make_split(x, y, z, 11 + k)
                  for k in range(args.splits)]
        N = int(2 ** np.ceil(np.log2(1.4 * max(z.shape))))

        if args.node_mode == 'protocol':
            # Exactly consistent with the main experimental chain fit_variogram(model='shapiro_botha'):
            # make_model takes t_lo=2π/(N*cell), t_hi=π/cell, then NNLS.
            res = fit_variogram(
                prob, model='shapiro_botha', method='nnls', N=N,
                cell=float(f.cell_km), floor=args.delta * vz,
                evaluate=False)
            mf, p = res.model, res.params
            m = mf
        else:
            m = models.ShapiroBothaModel(
                n_freq=args.n_freq, t_range=(args.t_min, args.t_max))
            if args.node_mode == 'roots':
                from scipy.special import jn_zeros
                hmax = args.rmax if args.rmax > 0 else float(
                    np.max(np.linalg.norm(np.asarray(prob.dxy), axis=1)))
                m.t = jn_zeros(0, args.n_freq) / hmax
            p = models.fit_nnls(m, prob)
            mf = models.NuggetFloor(m, args.delta * vz)

        fn07, aux07 = fit.make_loss(mf, prob, alpha=0.7)
        fn10, _ = fit.make_loss(mf, prob, alpha=1.0)
        g = np.asarray(mf.gamma(p, prob.dxy), dtype=np.float64)
        eps = float(np.sqrt(np.sum(w * (g - g_ref) ** 2)))
        lo = kriging.loocv(mf, p, prob.X, prob.z, k=24)
        rmses, consts = [], []
        for Xtr, ztr, Xev, zev in splits:
            Xtr_j = jnp.asarray(Xtr)
            ztr_j = jnp.asarray(ztr)
            Xev_j = jnp.asarray(Xev)
            pred = np.empty(len(zev))
            for i in range(0, len(zev), args.batch):
                sl = slice(i, min(i + args.batch, len(zev)))
                pm, _ = kriging.krige(mf, p, Xtr_j, ztr_j, Xev_j[sl], k=32)
                pred[sl] = np.asarray(pm)
            rmses.append(float(np.sqrt(np.mean((pred - zev) ** 2))))
            consts.append(float(np.sqrt(np.mean(
                (float(np.mean(ztr)) - zev) ** 2))))
        a = aux07(p)
        rec = dict(case=name, label=s.get('label', ''), model='IsoS',
                   K=0, calib='nnls', restart=0,
                   n_params=int(m.n_params), n_splits=len(splits),
                   delta=args.delta, n_freq=args.n_freq,
                   t_range=[args.t_min, args.t_max],
                   node_mode=args.node_mode,
                   loss_joint=float(fn07(p)), loss_wls=float(fn10(p)),
                   loss_var=float(a['lv']), loss_loocv=float(a['ll']),
                   eps_gamma=eps, loocv_rmse=float(lo['rmse']),
                   rmse_eval=float(np.mean(rmses)),
                   rmse_eval_std=float(np.std(rmses)),
                   rmse_eval_splits=[float(v) for v in rmses],
                   rmse_const=float(np.mean(consts)),
                   tau2=float(mf.nugget(p)),
                   n_eval=len(splits[-1][3]),
                   n_cond=len(splits[0][1]),
                   secs=time.time() - t0)
        rows.append(rec)
        save()
        print('%-12s eps=%.4f loocv=%.4f RMSE=%.4f const=%.4f (%.0fs)'
              % (name, eps, rec['loocv_rmse'], rec['rmse_eval'],
                 rec['rmse_const'], rec['secs']), flush=True)

    print('\nDONE total %.1f min -> %s'
          % ((time.time() - t_all) / 60, args.out), flush=True)


if __name__ == '__main__':
    main()
