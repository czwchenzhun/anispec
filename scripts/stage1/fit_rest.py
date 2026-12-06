# -*- coding: utf-8 -*-
"""Eight-model fitting for five groups: synth / alpha / synth_hole / dem_windows / dem_morph.

Corresponding manuscript sections
  synth        §3.1 nine structures x 5 seeds (appendix Table tab:A:synth);
  alpha        §3.2 α ablation (appendix Table tab:A:alpha);
  synth_hole   §3.1 discriminative structures (Figure fig:B:hole);
  dem_windows  §3.3 main comparison over 24 DEM windows (Table tab:sparse_map);
  dem_morph    §3.5 supplementary eight-window morphological comparison (Table tab:dem_morph).

Supporting arguments
  Structural expressiveness and independent-evaluation-point accuracy can be separated; the main comparison over four terrain regions
    and the morphologically contrasted windows all come from the same batch of eight-model fits, with no extra models or budgets.

Data sources
  Input: the bundled DEM and nine synthetic structures;
    Output: STAGE1_OUT/<group>/raw_*.csv and per-task JSON,
    with group directories given by stage1_paths.for_group.

Usage
  python scripts/stage1/fit_rest.py --group dem_windows --limit 8
    (for the full chain use python scripts/stage1/run_experiments.py --group dem_windows)

Prerequisites and cost
  Non-idempotent, requires JAX, and takes hours for the full run; --limit / --seed allow single-batch screening.
  The directory is specified by STAGE1_OUT and defaults to outputs/stage1.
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
OUT = P.root_out()
import time
import traceback

sys.path.insert(0, WS)
import numpy as np
import jax.numpy as jnp
import stage_progress as progress
import fit_kernel as K

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'krigax', 'src'))
from paperlib import synth, dem

os.makedirs(OUT, exist_ok=True)

BUDGET = dict(particles=24, iters=150, restarts=2, N=256, n_starts=2,
              conv=dict(chunk=400, max_chunks=12, tol=2e-3))

SYNTH_ALL = ('S1_ellipse', 'S2_matern', 'S3_cross', 'S4_twist',
             'S5_ring', 'S6_star3', 'S7_ahole', 'S8_dhole', 'S9_hole150')
HOLE_CASES = ('S5_ring', 'S7_ahole', 'S8_dhole', 'S9_hole150')
ALPHA_GRID = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
SEEDS = (0, 1, 2, 3, 4)


def dem_windows():
    """The 24 windows of the bundled minimal DEM data, following paperlib.dem.window_sites() bit-for-bit."""
    return [(n, lo, la) for n, lo, la, _ in dem.window_sites()]


def build_tasks(group):
    """Return [(task_id, kind, key, seed)]; key is a synthetic-field name or (lon0, lat0)."""
    if group == 'synth':
        return [('%s_s%d' % (c, s), 'synth', c, s)
                for s in SEEDS for c in SYNTH_ALL]
    if group == 'synth_hole':
        return [('%s_s%d' % (c, s), 'synth', c, s)
                for s in SEEDS for c in HOLE_CASES]
    if group == 'dem_windows':
        return [(n, 'dem', (lo, la), 0) for n, lo, la in dem_windows()]
    if group == 'dem_morph':
        # Eight morphological windows: the first and last in each of four regions, covering both ends of relief and morphology
        w = dem_windows()
        pick = []
        for reg in ('D1_loess', 'D2_qilian', 'D3_nemount', 'D4_shills'):
            sub = [q for q in w if q[0].startswith(reg + '_')]
            pick += [sub[0], sub[-1]] if len(sub) >= 2 else sub
        return [(n, 'dem', (lo, la), 0) for n, lo, la in pick]
    raise ValueError('unknown group %r' % group)


def load_field(kind, key, seed):
    if kind == 'synth':
        case = synth.make_case(key, seed=seed)
        z = np.asarray(case['z'], dtype=np.float64)
        cell = float(case['dh'])
        x = np.arange(z.shape[1]) * cell
        y = np.arange(z.shape[0]) * cell
        dxy = np.asarray(K.VariogramProblem.from_grid(
            z, cell=cell, n_loocv=10, seed=0).dxy)
        g_ref = np.asarray(synth.gamma_true(case, dxy))
        return z, cell, x, y, g_ref, float(np.var(z))
    lon0, lat0 = key
    f = dem.dem_field(lon0, lat0, cell_m=120.0, n=128,
                      detrend='quadratic')
    z = np.asarray(f.z, dtype=np.float64)
    return (z, float(f.cell_km), np.asarray(f.x), np.asarray(f.y),
            None, float(np.var(z)))


def paths(group, tid):
    eout = P.for_group(group)
    # File names contain only the task id, not a section number; group directory names are given in stage1_paths.GROUPS.
    stem = 'raw_%s' % tid
    return dict(csv=os.path.join(eout, stem + '.csv'),
                mats=os.path.join(eout, 'mats_%s.csv' % tid),
                js=os.path.join(eout, stem + '.json'),
                log=os.path.join(eout, stem + '_log.txt'))


def run_task(group, task, force=False):
    tid, kind, key, seed = task
    p = paths(group, tid)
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
        z, cell, x, y, g_ref, vz = load_field(kind, key, seed)
        floor = K.DELTA * vz
        n_loocv = 400 if kind == 'synth' else 600
        prob = K.VariogramProblem.from_grid(z, cell=cell, n_loocv=n_loocv,
                                            k_nbr=24, seed=0)
        splits = [K.make_split(x, y, z, seed=11 + s) for s in range(3)]
        for s, (Xtr, ztr, Xev, zev) in enumerate(splits):
            a = set(map(tuple, np.asarray(Xtr).round(5)))
            b = set(map(tuple, np.asarray(Xev).round(5)))
            assert not (a & b), 'split %d: eval/cond overlap' % s
        w = np.asarray(prob.weights, dtype=np.float64)
        g_emp = np.asarray(prob.gamma_emp, dtype=np.float64)
        K.log(fh, 'group=%s task=%s kind=%s key=%s seed=%s grid=%s '
              'n_loocv=%d floor=%.6f' %
              (group, tid, kind, key, seed, z.shape, n_loocv, floor))
        fits = K.fit_all(prob, cell, floor, BUDGET, fh)
        rows, evals = K.rows_for_case(group, tid, kind, fits, prob, splits,
                                      w, g_ref, g_emp,
                                      os.path.basename(p['js']), fh,
                                      delta=K.DELTA, n_loocv=n_loocv)
        K.write_csv(p['csv'], rows)
        assert len(rows) == 24

        # Per-K candidate table for Mats / Mats′ (K values and selection basis can be checked)
        with io.open(p['mats'], 'w', encoding='utf-8', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=['task', 'model', 'K',
                                               'loss_wls', 'loss_joint',
                                               'steps', 'rel', 'selected'],
                                lineterminator='\n')
            wr.writeheader()
            for name in ('Mats', 'Mats_prime'):
                b = fits[name]
                for c in b.extra.get('candidates', []):
                    if not (isinstance(c, dict) and 'K' in c):
                        continue
                    wr.writerow(dict(
                        task=tid, model=name, K=int(c['K']),
                        loss_wls=round(float(c.get('loss_wls', 0.0)), 8),
                        loss_joint=('' if c.get('loss_joint') in (None, '')
                                    else round(float(c['loss_joint']), 8)),
                        steps=c.get('steps', ''),
                        rel=(round(float(c['rel']), 8)
                             if c.get('rel') not in (None, '') else ''),
                        selected=int(int(c['K']) == int(b.K))))

        payload = dict(status='ok', stage='stage1_rest', group=group,
                       task=tid, kind=kind, key=list(key) if kind == 'dem'
                       else key, seed=seed,
                       protocol_version=K.PROTOCOL_VERSION,
                       budget=BUDGET, delta=K.DELTA, n_loocv=n_loocv,
                       grid=list(z.shape), cell=cell, var_z=vz,
                       K_selected={n: (fits[n].K if n in
                                       ('Mats', 'Mats_prime') else None)
                                   for n in K.MODEL_ORDER},
                       summary=K.summary(evals), raw_rows=len(rows),
                       runtime_s=round(time.time() - t0, 2))
        with io.open(p['js'], 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=1,
                      default=float)
        K.log(fh, 'DONE %.1f min' % ((time.time() - t0) / 60))
        return 'OK %.1fmin' % ((time.time() - t0) / 60)
    except Exception:
        K.log(fh, 'FAIL\n' + traceback.format_exc())
        return 'FAIL'
    finally:
        fh.close()


# ---------------------------------------------------------------- alpha
def run_alpha(tid, kind, key, force=False):
    """Sweep alpha for the AniS family: same spectral model, same start, same convergence criterion; only alpha varies.

    α=1.0 is AniS and α=0.7 is AniS′; both endpoints share their source with the model-capacity determination main table
    (a single start and a scan-specific budget are used here, which the main text must state; the official numbers at both
    endpoints follow the main table's best-of-2-starts selection).
    """
    eout = P.for_group('alpha')
    p = dict(csv=os.path.join(eout, 'raw_%s.csv' % tid),
             js=os.path.join(eout, 'raw_%s.json' % tid),
             log=os.path.join(eout, 'raw_%s_log.txt' % tid))
    if not force and os.path.exists(p['js']):
        try:
            with io.open(p['js'], encoding='utf-8') as f:
                if json.load(f).get('status') == 'ok':
                    return 'SKIP'
        except Exception:
            pass
    fh = io.open(p['log'], 'w', encoding='utf-8')
    t0 = time.time()
    try:
        z, cell, x, y, g_ref, vz = load_field(kind, key, 0)
        floor = K.DELTA * vz
        n_loocv = 400 if kind == 'synth' else 600
        prob = K.VariogramProblem.from_grid(z, cell=cell, n_loocv=n_loocv,
                                            k_nbr=24, seed=0)
        splits = [K.make_split(x, y, z, seed=11 + s) for s in range(3)]
        w = np.asarray(prob.weights, dtype=np.float64)
        g_emp = np.asarray(prob.gamma_emp, dtype=np.float64)
        scale = float(np.std(np.asarray(prob.z)) or 1.0)
        from krigax.models import make_model, NuggetFloor
        m = make_model('spectral', cell=cell, N=BUDGET['N'], scale=scale)
        mf = NuggetFloor(m, floor)
        p0 = K.perturbed_init(m, 0, scale ** 2, 0.05 * scale ** 2,
                              spectral=True)
        rows = []
        for a in ALPHA_GRID:
            t = time.time()
            q, info = K.fit_until_converged(mf, p0, prob, alpha=float(a),
                                            lr=K.LR_OF['AniS'],
                                            **BUDGET['conv'])
            b = K.Baseline('Spec_a%.2f' % a, mf, q, None, time.time() - t)
            scal, per = K.evaluate_one(b, prob, splits, w, g_ref, g_emp)
            steps, rel = K.conv_info(info)
            rows.append(dict(case=tid, kind=kind, alpha=a,
                             n_loocv=n_loocv, floor_delta=K.DELTA,
                             loss_wls=round(scal['loss_wls'], 8),
                             loss_joint=round(scal['loss_joint'], 8),
                             eps_gamma_ref=('' if scal['eps_gamma_ref']
                                            is None else
                                            round(scal['eps_gamma_ref'], 8)),
                             eps_gamma_emp=round(scal['eps_gamma_emp'], 8),
                             loocv_rmse=round(scal['loocv_rmse'], 8),
                             rmse_eval=round(float(np.mean(
                                 [u['rmse_eval'] for u in per])), 8),
                             rmse_const=round(float(np.mean(
                                 [u['rmse_const'] for u in per])), 8),
                             tau2=round(scal['tau2'], 8),
                             opt_steps=steps, opt_rel=rel,
                             runtime_s=round(b.runtime, 3)))
            K.log(fh, 'alpha=%.2f steps=%s rel=%s L10=%.6f L07=%.6f '
                  'eps_ref=%s rmse=%.5f' %
                  (a, steps, rel, rows[-1]['loss_wls'],
                   rows[-1]['loss_joint'], rows[-1]['eps_gamma_ref'],
                   rows[-1]['rmse_eval']))
        fields = list(rows[0])
        with io.open(p['csv'], 'w', encoding='utf-8', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            wr.writeheader()
            for r in rows:
                wr.writerow(r)
        with io.open(p['js'], 'w', encoding='utf-8') as f:
            json.dump(dict(status='ok', stage='stage1_rest',
                           group='alpha', task=tid, kind=kind,
                           protocol_version=K.PROTOCOL_VERSION,
                           alpha_grid=list(ALPHA_GRID), budget=BUDGET,
                           rows=rows, runtime_s=round(time.time() - t0, 2)),
                      f, ensure_ascii=False, indent=1, default=float)
        K.log(fh, 'DONE %.1f min' % ((time.time() - t0) / 60))
        return 'OK %.1fmin' % ((time.time() - t0) / 60)
    except Exception:
        K.log(fh, 'FAIL\n' + traceback.format_exc())
        return 'FAIL'
    finally:
        fh.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', required=True, choices=list(P.GROUPS),
                    help='output group directory (see scripts/stage1/stage1_paths.py)')
    ap.add_argument('--limit', type=int, default=0, help='maximum number of tasks to run in this group')
    ap.add_argument('--seed', type=int, default=-1,
                    help='only run tasks with the given seed (synthetic groups only)')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    progress.start_heartbeat('%s fitting' % a.group)
    try:
        return run_group(a)
    finally:
        progress.stop_heartbeat()


def run_group(a):
    if a.group == 'alpha':
        tasks = [('S3_cross', 'synth', 'S3_cross'),
                 ('D1_loess', 'dem', (108.35, 35.35))]
        todo = tasks[:a.limit] if a.limit else tasks
        progress.emit('alpha group: %d alpha-scan tasks in total, 7 alpha values per field' %
                      len(todo))
        spent = 0.0
        for i, (tid, kind, key) in enumerate(todo, 1):
            tag = progress.task_label(i, len(todo))
            progress.set_context('%s %s %s · alpha scan' % (a.group, tag, tid))
            progress.emit('%s starting %s' % (tag, tid))
            t0 = time.time()
            r = run_alpha(tid, kind, key, force=a.force)
            spent += time.time() - t0
            progress.emit('%s %-12s %s, elapsed %s%s'
                          % (tag, tid, r, progress.duration(time.time() - t0),
                             progress.eta_line(i, len(todo), spent)))
        return
    tasks = build_tasks(a.group)
    done, todo = [], []
    for t in tasks:
        p = paths(a.group, t[0])
        ok = False
        if not a.force and os.path.exists(p['js']):
            try:
                with io.open(p['js'], encoding='utf-8') as f:
                    ok = (json.load(f).get('protocol_version')
                          == K.PROTOCOL_VERSION)
            except Exception:
                pass
        (done if ok else todo).append(t)
    progress.emit('%s group: %d tasks in total, %d completed (skipped), %d to run'
                  % (a.group, len(tasks), len(done), len(todo)))
    if a.seed >= 0:
        todo = [t for t in todo if t[3] == a.seed]
        progress.emit('seed filter = %d -> %d to run' % (a.seed, len(todo)))
    if a.limit:
        todo = todo[:a.limit]
        progress.emit('--limit -> %d to run' % len(todo))
    spent = 0.0
    for i, t in enumerate(todo, 1):
        tag = progress.task_label(i, len(todo))
        progress.set_context('%s %s %s · eight-model fitting'
                             % (a.group, tag, t[0]))
        progress.emit('%s starting %s (eight models x three splits)' % (tag, t[0]))
        t0 = time.time()
        r = run_task(a.group, t, force=a.force)
        spent += time.time() - t0
        progress.emit('%s %-20s %s, elapsed %s%s'
                      % (tag, t[0], r, progress.duration(time.time() - t0),
                         progress.eta_line(i, len(todo), spent)))


if __name__ == '__main__':
    main()
