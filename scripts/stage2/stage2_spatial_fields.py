# -*- coding: utf-8 -*-
"""Main manuscript spatial experiment - Step 1: pointwise interpolation fields for the D1 Loess Plateau window.

Corresponding to the two D1 rows of table tab:sparse_map and the D1 panel of fig:spatial in the manuscript; subsequently
  stage2_spatial_windows.py aggregates D2-D4 and writes stage2_spatial_windows.json.

Supporting arguments
  The sparse 64 conditioning points and dense 25% conditioning points come from the same seed=11 prefix;
  the trend surface and standardisation scale are each estimated only from each group's conditioning points, and evaluation points do not participate in calibration.

Data sources
  Input: paperlib.dem.dem_field(108.35, 35.35, cell_m=120, n=128);
    Output: outputs/stage2/spatial/stage2_{dense,sparse}.npz,
    stage2_spatial_{dense,sparse}.json and spatial_meta.json.

Usage
  python scripts/stage2/stage2_spatial_fields.py            # reuse bundled results by default
  python scripts/stage2/stage2_spatial_fields.py --refit    # refit D1

Prerequisites and cost
  This and stage2_spatial_windows.py are two stages of the same experiment: this step produces D1,
  and the next completes D2-D4 under the same protocol; the order of the two steps is fixed. PSO is sensitive to the numerical environment, and the printed numbers
  take the bundled results as the source of truth; --refit is only for protocol development and may not reproduce them bit-for-bit.
  notebooks/spatial_fields_D1.ipynb is the reading version; this file is the source of truth for execution.
"""
import argparse
import io
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'krigax', 'src'))

import jax.numpy as jnp
from paperlib import dem
from krigax.fitting.problem import VariogramProblem
from krigax.fitting.protocol import Problem
from krigax.fitting.calibrate import fit_variogram
from krigax.fitting.losses import fit_until_converged, make_loss
from krigax.models import make_model, NuggetFloor
from krigax import kriging

OUT = os.path.join(ROOT, 'outputs', 'stage2', 'spatial')
SITE = 'D1_loess'
LON, LAT, CELL_M, NGRID = 108.35, 35.35, 120.0, 128
SEED = 11
DELTA = 0.02
MODELS = ('Mat', 'Mats', 'IsoS', 'AniS')
LABELS = {'Mat': 'Mat', 'Mats': 'Mats(K)', 'IsoS': 'IsoS', 'AniS': 'AniS'}
LR = {'Mat': 2e-2, 'AniS': 4e-2}
KS = (2, 3, 4, 5, 6)
NUS = {
    2: (0.5, 1.5),
    3: (0.5, 1.5, 2.5),
    4: (0.5, 1.5, 2.5, 'gau'),
    5: (0.5, 0.5, 1.5, 2.5, 'gau'),
    6: (0.5, 0.5, 1.5, 2.5, 'gau', 1.5),
}
BUDGET = dict(particles=24, iters=150, restarts=2, N=256, n_starts=2,
              conv=dict(chunk=400, max_chunks=12, tol=2e-3))


def log(fh, text):
    fh.write(str(text) + '\n')
    fh.flush()


def detrend_from_samples(raw, mask, order=2):
    """The trend surface and standardisation coefficient are estimated only from conditioning points, then applied to the whole window."""
    ny, nx = raw.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    u = xx / max(nx - 1, 1)
    v = yy / max(ny - 1, 1)
    if order == 2:
        A = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v], -1)
    else:
        A = np.stack([np.ones_like(u), u, v], -1)
    coef, *_ = np.linalg.lstsq(A[mask], raw[mask], rcond=None)
    trend = np.tensordot(A, coef, axes=([-1], [0]))
    resid = raw - trend
    sigma = float(np.std(resid[mask]))
    return resid / sigma, trend, sigma


def perturbed_init(model, restart, var_target, nugget, spectral=False):
    """Two starting points with the same settings as the main experiment: r=0 default, r=1 Gaussian perturbation."""
    p0 = model.init_params(var_target=var_target, nugget=nugget,
                           seed=restart)
    if restart == 0:
        return p0
    if spectral:
        rng = np.random.default_rng(5100 + restart)
        w = np.asarray(p0['log_w'])
        p0['log_w'] = jnp.asarray(w + rng.normal(0.0, 0.5, w.size))
        if 'raw_t' in p0:
            t = np.asarray(p0['raw_t'])
            p0['raw_t'] = jnp.asarray(t + rng.normal(0.0, 0.8, t.size))
    else:
        rng = np.random.default_rng(4100 + restart)
        K = getattr(model, 'K', 1)
        for key, sc in (('raw_range', 0.9), ('raw_ratio', 0.9),
                        ('raw_sigma2', 0.6)):
            if key in p0:
                p0[key] = jnp.asarray(np.asarray(p0[key]) +
                                      rng.normal(0.0, sc, K))
    return p0


def conv_info(info):
    hist = (info or {}).get('hist') or []
    steps = (info or {}).get('steps')
    if not hist:
        return '', ''
    return (int(steps) if steps is not None else '',
            round(float(hist[-1]['rel']), 8))


def grad_fit(name, prob, model_key, alpha, lr, cell, scale, floor, N,
             conv, n_starts, fh):
    m = make_model(model_key, cell=cell, N=N, scale=scale)
    mf = NuggetFloor(m, floor)
    fn = make_loss(mf, prob, alpha=alpha)[0]
    recs = []
    for r in range(n_starts):
        p0 = perturbed_init(m, r, scale ** 2, 0.05 * scale ** 2,
                            spectral=(model_key == 'spectral'))
        t = time.time()
        p, info = fit_until_converged(mf, p0, prob, alpha=alpha, lr=lr,
                                      **conv)
        steps, rel = conv_info(info)
        recs.append(dict(start_id=r, alpha=alpha, lr=lr,
                         loss_wls=float(make_loss(mf, prob, alpha=1.0)[0](p)),
                         loss_target=float(fn(p)), steps=steps, rel=rel,
                         params=p, info=info, runtime=time.time() - t))
        log(fh, '      %-5s r=%d %6.1fs steps=%-5s rel=%-11s target=%.6f' %
            (name, r, recs[-1]['runtime'], steps, rel, recs[-1]['loss_target']))
    bi = min(range(len(recs)), key=lambda i: recs[i]['loss_target'])
    log(fh, '    %-5s selected r=%d' % (name, bi))
    return mf, recs[bi]


def fit_four(prob, cell, floor, budget, fh, grid_shape):
    """Fit only the four conventional-calibration models needed for the four spatial columns of the main text."""
    out = {}
    conv = budget['conv']
    N = int(budget['N'])
    n_starts = int(budget['n_starts'])
    scale = float(np.std(np.asarray(prob.z)) or 1.0)
    maxdim = max(grid_shape)
    N = int(2 ** math.ceil(math.log2(1.4 * maxdim)))

    for name, key in (('Mat', 'matern'), ('AniS', 'spectral')):
        t = time.time()
        mf, best = grad_fit(name, prob, key, 1.0, LR[name], cell, scale,
                            floor, N, conv, n_starts, fh)
        out[name] = dict(model=mf, params=best['params'], K=None,
                         selected_start=best['start_id'],
                         steps=best['steps'], runtime=time.time() - t)

    t = time.time()
    isos = fit_variogram(prob, model='shapiro_botha', method='nnls', N=N,
                       cell=cell, floor=floor, evaluate=False)
    out['IsoS'] = dict(model=isos.model, params=isos.params, K=None,
                     selected_start='NNLS', steps='', runtime=time.time() - t)
    log(fh, '    IsoS    %6.1fs NNLS' % out['IsoS']['runtime'])

    t = time.time()
    mats = fit_variogram(prob, model='nested_matern', method='pso', ks=KS,
                         nus=NUS, selection='bestWLS', cell=cell, floor=floor,
                         pso_particles=budget['particles'],
                         pso_iters=budget['iters'],
                         restarts=budget['restarts'], evaluate=False)
    out['Mats'] = dict(model=mats.model, params=mats.params, K=int(mats.K),
                       selected_start='PSO-bestWLS', steps='',
                       runtime=time.time() - t)
    log(fh, '    Mats  %6.1fs K=%d' % (out['Mats']['runtime'], out['Mats']['K']))
    return out


def krige_grid(model, params, Xtr, ztr, Xall, k=32, batch=2048):
    pred = np.empty(len(Xall))
    var = np.empty(len(Xall))
    for s in range(0, len(Xall), batch):
        sl = slice(s, min(s + batch, len(Xall)))
        pm, pv = kriging.krige(model, params, jnp.asarray(Xtr),
                               jnp.asarray(ztr), jnp.asarray(Xall[sl]), k=k)
        pred[sl] = np.asarray(pm)
        var[sl] = np.asarray(pv)
    return pred, var


def run_group(name, idx, raw, f, fits, Xall, zflat, bh, fh):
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
    # Problem.from_mask estimates the variogram only from conditioning points; convert to VariogramProblem for compatibility with PSO's ess_w.
    prob = VariogramProblem.from_arrays(
        masked.gamma_emp, masked.weights, masked.dxy, masked.X, masked.z,
        k_nbr=24, cell=float(f.cell_km))
    log(fh, '%s n_cond=%d n_eval=%d Var(z|cond)=%.6f floor=%.6f' %
        (name, int(mask.sum()), int((~mask).sum()), vz, floor))
    t0 = time.time()
    local = fit_four(prob, f.cell_km, floor, BUDGET, fh, (ny, nx))
    log(fh, '%s fit done %.1fs' % (name, time.time() - t0))

    Xtr = Xall[idx]
    ztr = zflat[idx]
    arrays = dict(
        D1__raw=raw.astype(np.float32), D1__z=z.astype(np.float32),
        D1__mask=mask2, D1__trend=trend.astype(np.float32),
        D1__sigma=np.array(sigma), D1__cell_km=np.array(f.cell_km),
        D1__cond_idx=np.asarray(idx, dtype=np.int64))
    metrics = {}
    cmean = float(np.mean(ztr))
    rmse_const = float(np.sqrt(np.mean((cmean - zflat[~mask]) ** 2)))
    for mname in MODELS:
        b = local[mname]
        pred, var = krige_grid(b['model'], b['params'], Xtr, ztr, Xall)
        arrays['D1__%s__pred' % mname] = pred.reshape(ny, nx).astype(np.float32)
        arrays['D1__%s__var' % mname] = var.reshape(ny, nx).astype(np.float32)
        e = pred[~mask] - zflat[~mask]
        rmse = float(np.sqrt(np.mean(e ** 2)))
        vm = float(np.mean(var[~mask]))
        tau2 = float(b['model'].nugget(b['params']))
        metrics[mname] = dict(
            K=(b['K'] if b['K'] is not None else 'NA'),
            rmse=rmse, krig_var_mean=vm, rmse_const=rmse_const,
            absolute_imp=100.0 * (rmse_const - rmse) / rmse_const,
            tau2=tau2, n_steps=(b['steps'] if b['steps'] != '' else 'NA'),
            runtime_s=round(b['runtime'], 2))
        log(fh, '%s %-5s K=%-4s RMSE=%.6f var=%.6f abs=%.3f%%' %
            (name, mname, metrics[mname]['K'], rmse, vm,
             metrics[mname]['absolute_imp']))
    for mname in MODELS:
        metrics[mname]['paired_imp'] = (
            100.0 * (metrics[mname]['rmse'] - metrics['Mat']['rmse']) /
            metrics['Mat']['rmse'])
    np.savez_compressed(os.path.join(OUT, 'stage2_%s.npz' % name), **arrays)
    rec = dict(field=SITE, group=name, grid=[ny, nx], cell_km=float(f.cell_km),
               delta=DELTA, seed=SEED, n_cond=int(mask.sum()),
               n_eval=int((~mask).sum()), sigma=sigma,
               var_cond=vz, rmse_const=rmse_const,
               models=LABELS, calib='WLS', alpha=1.0,
               budget=BUDGET, metrics=metrics)
    with io.open(os.path.join(OUT, 'stage2_spatial_%s.json' % name), 'w',
                 encoding='utf-8', newline='\n') as fp:
        json.dump(rec, fp, ensure_ascii=False, indent=1)
    log(fh, '%s written' % name)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refit', action='store_true',
                    help='refit D1; by default reuse the bundled NPZ/JSON results (source of truth for printed numbers)')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    archived = [os.path.join(OUT, f) for f in
                ('stage2_dense.npz', 'stage2_sparse.npz',
                 'stage2_spatial_dense.json', 'stage2_spatial_sparse.json')]
    if not args.refit and all(os.path.exists(p) for p in archived):
        print('D1 spatial results reused; pass --refit to recompute fits')
        return
    fh = io.open(os.path.join(OUT, '_spatial_log.txt'), 'w', encoding='utf-8',
                 newline='\n')
    t0 = time.time()
    f = dem.dem_field(LON, LAT, cell_m=CELL_M, n=NGRID,
                      detrend='quadratic')
    raw = np.asarray(f.z_raw, dtype=np.float64)
    ny, nx = raw.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    Xall = np.stack([f.x[xx.ravel()], f.y[yy.ravel()]], 1)
    rng = np.random.default_rng(SEED)
    flat = rng.choice(ny * nx, size=int(0.25 * ny * nx), replace=False)
    sparse_idx = rng.choice(flat, size=64, replace=False)
    log(fh, 'field %s cell_km=%.6f dense=%d sparse=%d subset=%s' %
        (raw.shape, f.cell_km, len(flat), len(sparse_idx),
         bool(np.all(np.isin(sparse_idx, flat)))))
    recs = {}
    for name, idx in (('dense', flat), ('sparse', sparse_idx)):
        recs[name] = run_group(name, idx, raw, f, None, Xall,
                               raw.ravel(), None, fh)
    meta = dict(field=SITE, source='stage2_spatial_fields.py',
                grid=[ny, nx], cell_km=float(f.cell_km), delta=DELTA,
                models=list(MODELS), labels=LABELS, budget=BUDGET,
                seed=SEED, n_dense=int(len(flat)), n_sparse=64,
                note=('same seed=11 prefix; the sparse 64 points are a subset of the dense 25% conditioning set;'
                      'the trend surface and standardisation scale of each group are estimated only from conditioning points of that group'))
    with io.open(os.path.join(OUT, 'spatial_meta.json'), 'w',
                 encoding='utf-8', newline='\n') as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=1)
    log(fh, 'ALL DONE %.1fs' % (time.time() - t0))
    fh.close()
    print('spatial fields written to', OUT)


if __name__ == '__main__':
    main()
