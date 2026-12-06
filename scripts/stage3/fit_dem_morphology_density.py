# -*- coding: utf-8 -*-
"""Main-manuscript §3.5 morphological differentiation: four-family comparison under sparse/dense dual conditioning.

This corresponds to the eight-window, four-family RMSE values in table tab:dem_morph and
  fig:dem_morph in the manuscript.

Supporting claim
  Following the conventions of the spatialized experiment (stage2_spatial_fields.py), each
  conditioning level estimates its own trend surface, standardized scale, and empirical
  variogram, then fits the four families separately, interpolates at that level's conditioning
  points, and evaluates at the remaining grid points. The density effect therefore has two
  components, "calibration information content" and "number of conditioning points for
  interpolation", and is bit-for-bit consistent with the sparse/dense experimental protocol of
  main-text §3.4.

Data sources
  Input: the eight window coordinates in outputs/stage3/dem_morphology_sites.json;
    output: outputs/stage3/dem_morphology_density.json, one row per
    (case, model, density), with fields compatible with the other morphology results.

Running
  python scripts/stage3/fit_dem_morphology_density.py
  python scripts/stage3/fit_dem_morphology_density.py --case M1_ridge,M4_grid
  python scripts/stage3/fit_dem_morphology_density.py --models Mats

Prerequisites and cost
  Requires JAX; about 6 minutes per level for the four families (dominated by 2 AniS restarts
  and Mats PSO), and about 100 minutes for two levels × eight windows. Rows are written to
  the result file one by one, so the run can be interrupted and resumed.
"""
from __future__ import annotations

import argparse
import json
import math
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
from krigax.fitting.problem import VariogramProblem
from krigax.fitting.protocol import Problem
from krigax.fitting.calibrate import fit_variogram
from krigax.fitting.losses import fit_until_converged, make_loss
from krigax.fitting.pso import MaternBounds
from krigax.models import make_model, NuggetFloor
from krigax import kriging

warnings.filterwarnings('ignore')

OUT = os.path.join(ROOT, 'outputs', 'stage3')
DEFAULT_SITES = os.path.join(OUT, 'dem_morphology_sites.json')
DEFAULT_OUT = os.path.join(OUT, 'dem_morphology_density.json')

SEED = 11
DELTA = 0.05
N_SPARSE = 64
LR = {'Mat': 2e-2, 'AniS': 4e-2}
KS = (2, 3, 4, 5, 6)
NUS = {
    2: (0.5, 1.5),
    3: (0.5, 1.5, 2.5),
    4: (0.5, 1.5, 2.5, 'gau'),
    5: (0.5, 0.5, 1.5, 2.5, 'gau'),
    6: (0.5, 0.5, 1.5, 2.5, 'gau', 1.5),
}
BUDGET = dict(N=256, particles=24, iters=150, restarts=2, n_starts=2,
              conv=dict(chunk=400, max_chunks=12, tol=2e-3))


def detrend_from_samples(raw, mask):
    """Bit-for-bit consistent with stage2_spatial_fields.detrend_from_samples."""
    ny, nx = raw.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    sel = mask.ravel()
    X = np.column_stack([xx.ravel()[sel], yy.ravel()[sel]]).astype(float)
    z = raw.ravel()[sel].astype(float)
    A = np.column_stack([np.ones(len(X)), X[:, 0], X[:, 1],
                         X[:, 0] ** 2, X[:, 1] ** 2, X[:, 0] * X[:, 1]])
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    full = np.column_stack([np.ones(ny * nx), xx.ravel(), yy.ravel(),
                            xx.ravel() ** 2, yy.ravel() ** 2,
                            xx.ravel() * yy.ravel()])
    trend = (full @ coef).reshape(ny, nx)
    resid = raw - trend
    sigma = float(np.std(resid[mask]))
    return resid, trend, sigma


def grad_fit(name, prob, key, alpha, lr, cell, scale, floor, N, conv,
             n_starts, log):
    m = make_model(key, cell=cell, N=N, scale=scale)
    mf = NuggetFloor(m, floor)
    vt, ng = scale ** 2, 0.05 * scale ** 2
    fn10, _ = make_loss(mf, prob, alpha=1.0)
    recs = []
    for r in range(n_starts):
        p0 = m.init_params(var_target=vt, nugget=ng, seed=r)
        if r and key == 'spectral':
            rng = np.random.default_rng(5100 + r)
            w = np.asarray(p0['log_w'])
            p0['log_w'] = jnp.asarray(
                w + rng.normal(0.0, 0.5, w.size))
            if 'raw_t' in p0:
                t = np.asarray(p0['raw_t'])
                p0['raw_t'] = jnp.asarray(t + rng.normal(0.0, 0.8, t.size))
        p, info = fit_until_converged(mf, p0, prob, alpha=alpha, lr=lr,
                                      **conv)
        recs.append((float(fn10(p)), p, int(info.get('steps', 0))))
    _, p, steps = min(recs, key=lambda t: t[0])
    return mf, p, steps


def fit_four(prob, cell, floor, grid_shape, log, models):
    """The morphology section's four families; the fitting protocol follows the
    morphology section, with the Problem built from each level's conditioning points.
    ``models`` selects which families are fitted, so a single numerically
    sensitive baseline can be refitted without disturbing the other rows."""
    out = {}
    scale = float(np.std(np.asarray(prob.z)) or 1.0)
    N = int(2 ** math.ceil(math.log2(1.4 * max(grid_shape))))
    conv = BUDGET['conv']

    for name, key in (('Mat', 'matern'), ('AniS', 'spectral')):
        if name not in models:
            continue
        t = time.time()
        mf, p, steps = grad_fit(name, prob, key, 1.0, LR[name], cell,
                                scale, floor, N, conv, BUDGET['n_starts'],
                                log)
        out[name] = dict(model=mf, params=p, K=None, steps=steps,
                         runtime=time.time() - t)

    if 'IsoS' in models:
        t = time.time()
        isos = fit_variogram(prob, model='shapiro_botha', method='nnls', N=N,
                             cell=cell, floor=floor, evaluate=False)
        out['IsoS'] = dict(model=isos.model, params=isos.params, K=None,
                           steps='', runtime=time.time() - t)

    if 'Mats' in models:
        t = time.time()
        # VariogramProblem.ess_w is a read-only derived attribute; instances
        # built by from_arrays already carry it.
        mats = fit_variogram(prob, model='nested_matern', method='pso', ks=KS,
                             nus=NUS, selection='bestWLS', cell=cell,
                             floor=floor, pso_particles=BUDGET['particles'],
                             pso_iters=BUDGET['iters'],
                             restarts=BUDGET['restarts'], evaluate=False)
        out['Mats'] = dict(model=mats.model, params=mats.params,
                           K=int(mats.K), steps='', runtime=time.time() - t)
    return out


def run_group(name, idx, raw, f, Xall, log, models):
    ny, nx = raw.shape
    mask = np.zeros(ny * nx, dtype=bool)
    mask[idx] = True
    mask2 = mask.reshape(ny, nx)
    z, trend, sigma = detrend_from_samples(raw, mask2)
    zflat = z.ravel()
    vz = float(np.var(zflat[mask]))
    floor = DELTA * vz
    masked = Problem.from_mask(z, f.cell_km, mask2, n_loocv=600,
                               k_nbr=24, seed=0)
    prob = VariogramProblem.from_arrays(
        masked.gamma_emp, masked.weights, masked.dxy, masked.X, masked.z,
        k_nbr=24, cell=float(f.cell_km))
    w = np.asarray(prob.weights, dtype=np.float64)
    g_ref = np.asarray(prob.gamma_emp, dtype=np.float64)
    log('  n_cond=%d n_eval=%d Var=%.6f floor=%.6f'
        % (int(mask.sum()), int((~mask).sum()), vz, floor))
    t0 = time.time()
    fits = fit_four(prob, f.cell_km, floor, (ny, nx), log, models)
    log('  fit done %.1fs' % (time.time() - t0))

    Xtr = Xall[idx]
    ztr = zflat[idx]
    cmean = float(np.mean(ztr))
    rmse_const = float(np.sqrt(np.mean((cmean - zflat[~mask]) ** 2)))

    recs = {}
    for mname in models:
        b = fits[mname]
        mf, p = b['model'], b['params']
        fn07, aux07 = make_loss(mf, prob, alpha=0.7)
        fn10, _ = make_loss(mf, prob, alpha=1.0)
        g = np.asarray(mf.gamma(p, prob.dxy), dtype=np.float64)
        eps = float(np.sqrt(np.sum(w * (g - g_ref) ** 2)))
        lo = kriging.loocv(mf, p, prob.X, prob.z, k=24)
        pred = np.empty(int((~mask).sum()))
        var = np.empty(int((~mask).sum()))
        for s in range(0, len(pred), 2048):
            sl = slice(s, min(s + 2048, len(pred)))
            pm, pv = kriging.krige(mf, p, jnp.asarray(Xtr),
                                   jnp.asarray(ztr),
                                   jnp.asarray(Xall[~mask][sl]), k=32)
            pred[sl] = np.asarray(pm)
            var[sl] = np.asarray(pv)
        rmse = float(np.sqrt(np.mean((pred - zflat[~mask]) ** 2)))
        a = aux07(p)
        recs[mname] = dict(
            n_cond=int(mask.sum()), n_eval=int((~mask).sum()),
            rmse_eval=rmse, krig_var_mean=float(np.mean(var)),
            rmse_const=rmse_const, eps_gamma=eps,
            loss_joint=float(fn07(p)), loss_wls=float(fn10(p)),
            loss_var=float(a['lv']), loss_loocv=float(a['ll']),
            loocv_rmse=float(lo['rmse']),
            tau2=float(mf.nugget(p)), K=b['K'], steps=b['steps'],
            secs=round(b['runtime'], 2))
        log('  %-5s K=%-4s RMSE=%.6f var=%.6f abs=%.2f%% eps=%.4f'
            % (mname, b['K'] if b['K'] is not None else 'NA', rmse,
               recs[mname]['krig_var_mean'],
               100.0 * (rmse_const - rmse) / rmse_const, eps))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sites', default=DEFAULT_SITES)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--case', default='')
    ap.add_argument('--n-sparse', type=int, default=N_SPARSE)
    ap.add_argument('--groups', default='sparse,dense')
    ap.add_argument('--models', default='',
                    help='comma-separated subset to refit in place; '
                         'the default fits all four families')
    args = ap.parse_args()

    with open(args.sites, encoding='utf-8') as fh:
        sites = json.load(fh)
    cases = [x for x in args.case.split(',') if x]
    if cases:
        sites = [s for s in sites if s['name'] in cases]
    groups = [g for g in args.groups.split(',') if g]
    selected = tuple(x for x in args.models.split(',') if x)
    models = selected or ('Mat', 'Mats', 'IsoS', 'AniS')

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
        # f.z is already the detrended, standardized field (Var≈1), consistent with the
        # morphology section and the spatialized practice;
        # f.z_raw is the untreated raw elevation, on the order of 1e5, and cannot be used
        # for variogram calibration.
        raw = np.asarray(f.z, dtype=np.float64)
        ny, nx = raw.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        Xall = np.column_stack([f.x[xx.ravel()], f.y[yy.ravel()]])
        rng = np.random.default_rng(SEED)
        flat = rng.choice(ny * nx, size=int(0.25 * ny * nx), replace=False)
        sparse_idx = rng.choice(flat, size=args.n_sparse, replace=False)
        idxs = {'dense': flat, 'sparse': sparse_idx}

        for group in groups:
            if not selected and any(r.get('case') == name and
                                    r.get('group') == group for r in rows):
                print('  skip %s %s' % (name, group), flush=True)
                continue
            print('\n' + '=' * 78, flush=True)
            print('%s / %s grid=%s' % (name, group, raw.shape), flush=True)
            metrics = run_group(name, idxs[group], raw, f, Xall,
                                lambda msg: print(msg, flush=True), models)
            for mname, ev in metrics.items():
                rec = dict(case=name, group=group,
                           kind='dem', label=s.get('label', ''),
                           model=mname, delta=DELTA,
                           cell_km=float(f.cell_km),
                           shape=[ny, nx], seed=SEED,
                           protocol='from_mask',
                           **ev)
                if selected:
                    pos = next((i for i, r in enumerate(rows)
                                if r.get('case') == name and
                                r.get('group') == group and
                                r.get('model') == mname), None)
                    if pos is None:
                        rows.append(rec)
                    else:
                        rows[pos] = rec
                else:
                    rows.append(rec)
            save()

    print('\nDONE total %.1f min -> %s'
          % ((time.time() - t_all) / 60, args.out), flush=True)


if __name__ == '__main__':
    main()
