# -*- coding: utf-8 -*-
"""The dem_size group: a sample size scan in which the only quantity that changes is the number of conditioning points n.

Corresponding manuscript sections
  §3.4 Table tab:sparse_n (all values for nine levels); effective lag counts are listed in the same table.

Supporting arguments
  Trends in variogram fit error and independent-evaluation-point interpolation error for each method as n varies;
    spectral-representation effects and four-family joint-calibration effects are reported level by level; absolute quantities are not compared across levels.

Data sources
  Input: fixed evaluation sets for four DEM windows and two synthetic control fields;
    Output: STAGE1_OUT/dem_size/raw_<site>_n<n>.csv/.json, mats_<site>_n<n>.csv;
    written directly to outputs/stage1/dem_size.

Usage
  python scripts/stage1/fit_dem_size.py --site D1_loess --ns 32,128
    (for the full chain use python scripts/stage1/run_experiments.py --group dem_size)

Prerequisites and cost
  Not source-identical to the per-field independent splits of synth/synth_hole/dem_windows/dem_morph,
    hence a separate script.
  Non-idempotent and hour-scale; the evaluation point set is fixed while the training pool varies with n.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys

# --- In-package path resolution: all paths are derived from the script location, with no machine-specific absolute paths ---
_FIT_HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(os.path.dirname(_FIT_HERE))   # scripts/stage1 -> package root
WS = os.environ.get('STAGE1_WORKSPACE', os.path.dirname(PKG_DIR))
ROOT = PKG_DIR
for _p in (PKG_DIR, os.path.join(PKG_DIR, 'krigax', 'src'), _FIT_HERE, WS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import stage1_paths as P
OUT = P.for_group('dem_size')
import time
import traceback

sys.path.insert(0, WS)
import numpy as np
import jax.numpy as jnp
import stage_progress as progress
import fit_kernel as K
from krigax.fitting.problem import VariogramProblem
from krigax import variogram as vg
from krigax import kriging

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'krigax', 'src'))
from paperlib import dem


def _lag_counts(shape, cell, mask):
    """Effective lag-count convention; do not use (w > 0).sum(); this matches the verification chain."""
    ny, nx = shape
    z0 = np.zeros(shape, dtype=np.float64)  # n(h) is determined solely by the mask
    dxy, D = vg.lag_vectors(ny, nx, cell)
    hmax = 0.5 * min(ny, nx) * cell
    _, cnt = vg.variogram_map_masked(z0, mask)
    cnt = np.asarray(cnt, dtype=np.float64)
    w = np.asarray(vg.loss_weights(cnt, dxy, cell, hmax_frac=0.5))
    w = w / w.sum()
    win = (D > 0) & (D < hmax)
    return (int(((cnt >= 0.5) & win).sum()), int((w > 0).sum()),
            int(win.sum()), int(((cnt > 0) & (cnt < 0.5)).sum()))


os.makedirs(OUT, exist_ok=True)

BUDGET = dict(particles=24, iters=150, restarts=2, N=256, n_starts=2,
              conv=dict(chunk=400, max_chunks=12, tol=2e-3))
SITES = [('D1_loess', 108.35, 35.35), ('D2_qilian', 97.35, 38.50),
         ('D3_nemount', 126.35, 43.35), ('D4_shills', 113.85, 25.00)]
NS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
SPLITS = 1
FRAC_EVAL = 0.25
SEED_EVAL = 9000
N_LOOCV = 600

FIELDS45 = [
    'site', 'split', 'n', 'model', 'calib', 'alpha', 'K_selected', 'nus',
    'n_lags', 'loocv_n', 'n_eval', 'n_pool', 'delta', 'n_loocv',
    'eps_emp', 'eps_ref', 'emp_dev_ref', 'loss_wls', 'loss_joint',
    'loocv_rmse', 'rmse_eval', 'rmse_const', 'paired_imp', 'absolute_imp',
    'tau2', 'opt_steps', 'opt_rel', 'start_id', 'runtime_s', 'source_json',
]


def site_protocol(si, split, n, z0, cell):
    """Bit-for-bit reproduction of the evaluation set / training pool / nested-prefix point selection of dem_sample_size_baseline."""
    ny, nx = z0.shape
    nall = ny * nx
    rng_e = np.random.default_rng(SEED_EVAL + si)
    perm_e = rng_e.permutation(nall)
    n_eval = int(round(FRAC_EVAL * nall))
    ev_flat = np.sort(perm_e[:n_eval])
    pool = perm_e[n_eval:]
    ev_i, ev_j = np.unravel_index(ev_flat, (ny, nx))
    Xev = np.stack([ev_j * cell, ev_i * cell], 1)
    zev = z0[ev_i, ev_j]

    rng_s = np.random.default_rng(2027 + 100 * split)
    order = pool[rng_s.permutation(len(pool))]
    flat = order[:min(int(n), len(order))]
    mask = np.zeros((ny, nx), dtype=bool)
    mask.ravel()[flat] = True
    ti, tj = np.where(mask)
    Xtr = np.stack([tj * cell, ti * cell], 1)
    ztr = z0[ti, tj]
    return Xev, zev, Xtr, ztr, mask, len(pool), n_eval


def make_problem(z0, cell, mask, split):
    """Estimate the variogram and draw LOOCV points only from points inside the mask (same convention as protocol.from_mask),
    but return a `VariogramProblem` so that the v2 fit_all can be reused."""
    gamma, cnt = vg.variogram_map_masked(z0, mask)
    ny, nx = z0.shape
    dxy, _ = vg.lag_vectors(ny, nx, cell)
    w = np.asarray(vg.loss_weights(cnt, dxy, cell, hmax_frac=0.5),
                   dtype=np.float64)
    w = w / max(float(w.sum()), 1e-30)
    ii, jj = np.where(np.asarray(mask) > 0)
    rng = np.random.default_rng(split)
    if N_LOOCV < len(ii):
        sel = rng.choice(len(ii), size=N_LOOCV, replace=False)
        ii, jj = ii[sel], jj[sel]
    X = np.stack([jj * cell, ii * cell], axis=1)
    prob = VariogramProblem.from_arrays(
        gamma, w, dxy, X, z0[ii, jj], cell=cell, k_nbr=24, normalize=False)
    return prob, w, np.asarray(gamma, dtype=np.float64)


def reference(z0, cell):
    """Full-window reference variogram and fixed weights (the same yardstick across n)."""
    ny, nx = z0.shape
    g_ref, n_full = vg.variogram_map(z0)
    dxy, _ = vg.lag_vectors(ny, nx, cell)
    w_ref = np.asarray(vg.loss_weights(n_full, dxy, cell,
                                       hmax_frac=0.5), dtype=np.float64)
    w_ref = w_ref / max(float(w_ref.sum()), 1e-30)
    return np.asarray(g_ref, dtype=np.float64), w_ref


def paths(site, n):
    stem = 'raw_%s_n%d' % (site, n)
    return dict(csv=os.path.join(OUT, stem + '.csv'),
                mats=os.path.join(OUT, 'mats_%s_n%d.csv' % (site, n)),
                js=os.path.join(OUT, stem + '.json'),
                log=os.path.join(OUT, stem + '_log.txt'))


def run_task(si, site, lon0, lat0, split, n, force=False):
    p = paths(site, n)
    if not force and os.path.exists(p['js']):
        try:
            with io.open(p['js'], encoding='utf-8') as f:
                old = json.load(f)
            if (old.get('status') == 'ok'
                    and old.get('protocol_version') == K.PROTOCOL_VERSION):
                return 'SKIP'
        except Exception:
            pass
    fh = io.open(p['log'], 'w', encoding='utf-8')
    t0 = time.time()
    try:
        f = dem.dem_field(lon0, lat0, cell_m=120.0, n=128,
                          detrend='quadratic')
        z0 = np.asarray(f.z, dtype=np.float64)
        cell = float(f.cell_km)
        vz = float(np.var(z0))
        floor = K.DELTA * vz
        Xev, zev, Xtr, ztr, mask, n_pool, n_eval = site_protocol(
            si, split, n, z0, cell)
        # Evaluation and conditioning points are strictly disjoint (fixed-evaluation-set protocol of dem_sample_size_baseline)
        a = set(map(tuple, np.asarray(Xtr).round(5)))
        b = set(map(tuple, np.asarray(Xev).round(5)))
        assert not (a & b), 'eval/cond overlap'
        prob, w_n, g_emp = make_problem(z0, cell, mask, split)
        gam_ref, w_ref = reference(z0, cell)
        n_lags = _lag_counts(z0.shape, cell, mask)[0]
        emp_dev_ref = float(np.sqrt(np.sum(w_ref * (g_emp - gam_ref) ** 2)))
        K.log(fh, 'site=%s split=%d n=%d grid=%s cell=%.4f n_eval=%d '
              'n_pool=%d n_lags=%d loocv_n=%d floor=%.6f' %
              (site, split, n, z0.shape, cell, n_eval, n_pool, n_lags,
               len(prob.X), floor))

        fits = K.fit_all(prob, cell, floor, BUDGET, fh)
        rows = []
        progress.emit('Fitting complete; evaluating 8 models (LOOCV error + pointwise kriging)')
        for idx, name in enumerate(K.MODEL_ORDER, 1):
            progress.emit('Evaluating %d/8 %s' % (idx, name))
            b = fits[name]
            m, qp = b.model, b.params
            g = np.asarray(m.gamma(qp, prob.dxy), dtype=np.float64)
            eps_emp = float(np.sqrt(np.sum(w_n * (g - g_emp) ** 2)))
            eps_ref = float(np.sqrt(np.sum(w_ref * (g - gam_ref) ** 2)))
            fn10, _ = K.make_loss(m, prob, alpha=1.0)
            fn07, _ = K.make_loss(m, prob, alpha=K.ALPHA)
            lo = kriging.loocv(m, qp, prob.X, prob.z, k=24)
            pred = np.empty(len(zev))
            Xtr_j, ztr_j = jnp.asarray(Xtr), jnp.asarray(ztr)
            for s in range(0, len(zev), 256):
                sl = slice(s, min(s + 256, len(zev)))
                pm, _ = kriging.krige(m, qp, Xtr_j, ztr_j,
                                      jnp.asarray(Xev[sl]), k=32)
                pred[sl] = np.asarray(pm)
            rm = float(np.sqrt(np.mean((pred - zev) ** 2)))
            rc = float(np.sqrt(np.mean((float(np.mean(ztr)) - zev) ** 2)))
            b_mat = fits['Mat']
            gm = np.asarray(b_mat.model.gamma(b_mat.params, prob.dxy),
                            dtype=np.float64)
            # Mat's reference RMSE is computed separately once (same evaluation set)
            if name == 'Mat':
                rm_mat = rm
            rows.append(dict(
                site=site, split=split, n=int(n), model=name,
                calib=K.CALIB_OF[name], alpha=K.ALPHA_OF[name],
                K_selected=(b.K if name in ('Mats', 'Mats_prime') else 'NA'),
                nus=('/'.join(str(v) for v in K.NUS[b.K])
                     if name in ('Mats', 'Mats_prime') else ''),
                n_lags=n_lags, loocv_n=len(prob.X), n_eval=n_eval,
                n_pool=n_pool, delta=K.DELTA, n_loocv=N_LOOCV,
                eps_emp=round(eps_emp, 8), eps_ref=round(eps_ref, 8),
                emp_dev_ref=round(emp_dev_ref, 8),
                loss_wls=round(float(fn10(qp)), 8),
                loss_joint=round(float(fn07(qp)), 8),
                loocv_rmse=round(float(lo['rmse']), 8),
                rmse_eval=round(rm, 8), rmse_const=round(rc, 8),
                paired_imp='', absolute_imp=round(100.0 * (rm - rc) / rc, 6),
                tau2=round(float(m.nugget(qp)), 8),
                opt_steps=b.extra.get('opt_steps', ''),
                opt_rel=b.extra.get('opt_rel', ''),
                start_id=b.extra.get('start_id', 'NA'),
                runtime_s=round(b.runtime, 3),
                source_json=os.path.basename(p['js'])))
        # Paired improvement: change in RMSE relative to Mat at the same (site, split, n) (negative = more accurate)
        for r in rows:
            r['paired_imp'] = round(100.0 * (r['rmse_eval'] - rm_mat) /
                                    max(rm_mat, 1e-30), 6)
        with io.open(p['csv'], 'w', encoding='utf-8', newline='') as fo:
            wr = csv.DictWriter(fo, fieldnames=FIELDS45, lineterminator='\n')
            wr.writeheader()
            for r in rows:
                wr.writerow(r)

        # Per-K candidate table (the K value at each n can be checked)
        with io.open(p['mats'], 'w', encoding='utf-8', newline='') as fo:
            wr = csv.DictWriter(fo, fieldnames=['site', 'n', 'model', 'K',
                                                'loss_wls', 'loss_joint',
                                                'steps', 'rel', 'selected'],
                                lineterminator='\n')
            wr.writeheader()
            for name in ('Mats', 'Mats_prime'):
                for c in fits[name].extra.get('candidates', []):
                    if not (isinstance(c, dict) and 'K' in c):
                        continue
                    wr.writerow(dict(
                        site=site, n=n, model=name, K=int(c['K']),
                        loss_wls=round(float(c.get('loss_wls', 0.0)), 8),
                        loss_joint=('' if c.get('loss_joint') in (None, '')
                                    else round(float(c['loss_joint']), 8)),
                        steps=c.get('steps', ''),
                        rel=(round(float(c['rel']), 8)
                             if c.get('rel') not in (None, '') else ''),
                        selected=int(int(c['K']) == int(fits[name].K))))
        with io.open(p['js'], 'w', encoding='utf-8') as fo:
            json.dump(dict(status='ok', stage='stage1', group='dem_size',
                           site=site, split=split, n=int(n),
                           protocol_version=K.PROTOCOL_VERSION,
                           budget=BUDGET, delta=K.DELTA,
                           n_lags=n_lags, loocv_n=len(prob.X),
                           n_eval=n_eval, n_pool=n_pool,
                           emp_dev_ref=emp_dev_ref,
                           K_selected={x['model']: x['K_selected']
                                       for x in rows},
                           rmse_eval={x['model']: x['rmse_eval']
                                      for x in rows},
                           raw_rows=len(rows),
                           runtime_s=round(time.time() - t0, 2)),
                      fo, ensure_ascii=False, indent=1, default=float)
        K.log(fh, 'DONE %.1f min' % ((time.time() - t0) / 60))
        return 'OK %.1fmin' % ((time.time() - t0) / 60)
    except Exception:
        K.log(fh, 'FAIL\n' + traceback.format_exc())
        return 'FAIL'
    finally:
        fh.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--site', default='')
    ap.add_argument('--ns', default='')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    progress.start_heartbeat('dem_size sample size scan')
    try:
        run_size_scan(a)
    finally:
        progress.stop_heartbeat()


def run_size_scan(a):
    ns = tuple(int(v) for v in a.ns.split(',')) if a.ns else NS
    todo = []
    for si, (site, lo, la) in enumerate(SITES):
        if a.site and site not in a.site.split(','):
            continue
        for split in range(SPLITS):
            for n in ns:
                todo.append((si, site, lo, la, split, n))
    if a.limit:
        todo = todo[:a.limit]
    progress.emit('dem_size: %d tasks in total, conditioning-point sizes %s'
                  % (len(todo), ','.join(str(v) for v in ns)))
    spent = 0.0
    for i, t in enumerate(todo, 1):
        tag = progress.task_label(i, len(todo))
        label = '%s n=%d' % (t[1], t[5])
        progress.set_context('dem_size %s %s · eight-model fitting' % (tag, label))
        progress.emit('%s starting %s (eight models x one split)' % (tag, label))
        t0 = time.time()
        r = run_task(*t, force=a.force)
        spent += time.time() - t0
        progress.emit('%s %-20s %s, elapsed %s%s'
                      % (tag, label, r, progress.duration(time.time() - t0),
                         progress.eta_line(i, len(todo), spent)))


if __name__ == '__main__':
    main()
