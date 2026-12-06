# -*- coding: utf-8 -*-
"""Eight-model fitting kernel shared by §3.1-§3.5 (library module, not run standalone).

Corresponding manuscript sections
  §2.1-§2.3 methods (spectral dictionary, empirical variogram, joint objective, nugget floor, kriging);
    §2.3 baselines and evaluation protocol; §3.1-§3.5 all experiments.

Supporting arguments
  Four model families x two calibration targets (α=1 / 0.7) are compared on the same evaluation set, against the same constant-mean
    baseline and the same floor δ=0.02·Var(z), so that the "calibration target" is the only isolated factor.

Data sources
  Input: data/dem_native_windows.npz and the nine synthetic structures from paperlib/synth.py;
    Output: fitting results are returned to callers, which write them to disk as per-field CSV/JSON files.

Usage
  Scheduled by run_experiments.py, or imported by:
    fit_rest.py / fit_dem_size.py / report_*.py /
    derive_tables.py.

Prerequisites and cost
  Requires JAX and the bundled krigax source; routine simulations are run through these entry points, and this file writes no data.
"""
from __future__ import annotations

import io
import os
import sys

# --- In-package path resolution: all paths are derived from the script location, with no machine-specific absolute paths ---
_FIT_HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(os.path.dirname(_FIT_HERE))   # scripts/stage1 -> package root
WS = os.environ.get('STAGE1_WORKSPACE', os.path.dirname(PKG_DIR))
ROOT = PKG_DIR
OUT = os.environ.get('STAGE1_OUT', os.path.join(ROOT, 'outputs', 'stage1'))
for _p in (PKG_DIR, os.path.join(PKG_DIR, 'krigax', 'src'), _FIT_HERE, WS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import json
import time
import math
import csv

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'krigax', 'src'))
os.makedirs(OUT, exist_ok=True)

import numpy as np
import jax.numpy as jnp
import stage_progress as progress
from paperlib import synth, dem
from krigax.fitting.problem import VariogramProblem
from krigax.fitting.calibrate import fit_variogram
from krigax.fitting.losses import fit_until_converged, make_loss
from krigax.models import make_model, NuggetFloor
from krigax.models._core import softplus_inv
from krigax import kriging

ALPHA = 0.7
DELTA = 0.02          # common nugget-floor coefficient, floor = DELTA * Var(z)
KS = (2, 3, 4, 5, 6)
NUS = {
    2: (0.5, 1.5),
    3: (0.5, 1.5, 2.5),
    4: (0.5, 1.5, 2.5, 'gau'),
    5: (0.5, 0.5, 1.5, 2.5, 'gau'),
    6: (0.5, 0.5, 1.5, 2.5, 'gau', 1.5),
}
MODEL_ORDER = ('Mat', 'Mat_prime', 'Mats', 'Mats_prime',
               'IsoS', 'IsoS_prime', 'AniS', 'AniS_prime')
PROTOCOL_VERSION = 2
N_STARTS = 2           # 2 starts for each of the four gradient families, same convention as the package-wide protocol
# Per-family learning rates follow the package-wide protocol (Matern 2e-2, spectral 4e-2); the joint-refinement path follows the package default.
LR_OF = dict(Mat=2e-2, Mat_prime=2e-2,
             AniS=4e-2, AniS_prime=4e-2,
             IsoS='NA', IsoS_prime=3e-2,
             Mats='NA', Mats_prime=3e-2)
# Unprimed / primed differ **only in the calibration target**: the Mat and AniS families share the same Adam + convergence criterion,
# with alpha set to 1.0 / 0.7 only; this way Section 4.6 isolates purely the "joint calibration" factor.
# IsoS's NNLS and Mats's PSO are solvers intrinsic to those model families (see the report's convention notes).
CALIB_OF = dict(Mat='adam_wls', Mat_prime='joint',
                Mats='pso_wls', Mats_prime='pso_joint',
                IsoS='nnls', IsoS_prime='joint',
                AniS='adam_wls', AniS_prime='joint')
ALPHA_OF = dict(Mat=1.0, Mat_prime=ALPHA, Mats=1.0, Mats_prime=ALPHA,
                IsoS=1.0, IsoS_prime=ALPHA, AniS=1.0, AniS_prime=ALPHA)
# Start-point convention: written into the raw table so reviewers can check whether unprimed/primed models use the same starts and the same budget.
_INIT_GRAD = '2starts(default+perturbed)'
INIT_OF = dict(Mat=_INIT_GRAD, Mat_prime=_INIT_GRAD,
               Mats='pso', Mats_prime='pso_wls_candidate',
               IsoS='convex_nnls', IsoS_prime='nnls_solution',
               AniS=_INIT_GRAD, AniS_prime=_INIT_GRAD)

FIELDS = [
    'group', 'case', 'kind', 'split', 'seed', 'n_cond', 'n_eval',
    'model', 'calib', 'alpha', 'floor_delta', 'n_loocv',
    'K_search', 'K_selected', 'nus', 'n_params',
    'init_from', 'n_starts', 'start_id', 'lr', 'opt_steps', 'opt_rel',
    'eps_gamma_ref', 'eps_gamma_emp', 'loss_wls', 'loss_joint',
    'loocv_rmse', 'rmse_eval', 'rmse_const', 'paired_imp', 'absolute_imp',
    'tau2', 'runtime_s', 'source_json',
]
START_FIELDS = ['case', 'model', 'start_id', 'alpha', 'lr', 'loss_wls',
                'loss_joint', 'steps', 'rel', 'runtime_s', 'selected']


def log(fh, s):
    """Write the per-task log and mirror the same line to the console.

    On-disk content is verbatim identical to before (same line, same newline and flush); the console only gets an extra
    concise copy so that each start and each model completion produces visible feedback.
    """
    text = str(s)
    fh.write(text + '\n')
    fh.flush()
    progress.emit(text.strip(), prefix='  ')


def make_case(name):
    """Return (z, cell, x, y, g_ref, is_real, vz), using the package-wide protocol."""
    if name.startswith('S'):
        case = synth.make_case(name, seed=0)
        z = np.asarray(case['z'], dtype=np.float64)
        cell = float(case['dh'])
        x = np.arange(z.shape[1]) * cell
        y = np.arange(z.shape[0]) * cell
        dxy = np.asarray(VariogramProblem.from_grid(
            z, cell=cell, n_loocv=10, seed=0).dxy)
        g_ref = np.asarray(synth.gamma_true(case, dxy))
        return z, cell, x, y, g_ref, False, float(np.var(z))
    KEY = {
        'D1_loess': (108.35, 35.35), 'D2_qilian': (97.35, 38.50),
        'D3_nemount': (126.35, 43.35), 'D4_shills': (113.85, 25.00),
    }
    f = dem.dem_field(KEY[name][0], KEY[name][1], cell_m=120.0, n=128,
                      detrend='quadratic')
    z = np.asarray(f.z, dtype=np.float64)
    return (z, float(f.cell_km), np.asarray(f.x), np.asarray(f.y),
            None, True, float(np.var(z)))


def make_split(x, y, z, seed=11):
    """Disjoint splits that are bit-for-bit identical to the package-wide protocol."""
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


class Baseline:
    """Common result container for one fit."""

    def __init__(self, name, model, params, K, runtime, extra=None):
        self.name = name
        self.model = model
        self.params = params
        self.K = K
        self.runtime = runtime
        self.extra = extra or {}


def conv_info(info):
    """Extract (total steps, final relative improvement) from an Adam convergence record; non-Adam paths return ('', '')."""
    hist = (info or {}).get('hist') or []
    steps = (info or {}).get('steps')
    if not hist:
        return '', ''
    return (int(steps) if steps is not None else '',
            round(float(hist[-1]['rel']), 8))


def perturbed_init(model, restart, var_target, nugget, spectral=False):
    """Start-point perturbation that is bit-for-bit consistent with the package-wide protocol.

    r=0 is the default initialization; r>0 adds Gaussian noise to the raw parameters. Spectral models perturb log_w / raw_t,
    Matern perturbs raw_range / raw_ratio / raw_sigma2.
    """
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


def grad_fit(name, prob, model_key, alpha, lr, cell, scale, floor, N,
             conv, n_starts, fh):
    """Multi-start training for one gradient family: select the best start by that family's own loss, without looking at the evaluation set."""
    m = make_model(model_key, cell=cell, N=N, scale=scale)
    mf = NuggetFloor(m, floor)
    vt, ng = scale ** 2, 0.05 * scale ** 2
    fn10, _ = make_loss(mf, prob, alpha=1.0)
    fn07, _ = make_loss(mf, prob, alpha=ALPHA)
    recs = []
    for r in range(n_starts):
        p0 = perturbed_init(m, r, vt, ng, spectral=(model_key == 'spectral'))
        t = time.time()
        p, info = fit_until_converged(mf, p0, prob, alpha=alpha, lr=lr, **conv)
        steps, rel = conv_info(info)
        recs.append(dict(model=name, start_id=r, alpha=alpha, lr=lr,
                         loss_wls=float(fn10(p)), loss_joint=float(fn07(p)),
                         steps=steps, rel=rel,
                         runtime_s=round(time.time() - t, 3),
                         params=p, info=info))
        log(fh, '      %-11s r=%d %6.1fs steps=%-5s rel=%-11s '
            'L10=%.6f L07=%.6f' %
            (name, r, recs[-1]['runtime_s'], steps, rel,
             recs[-1]['loss_wls'], recs[-1]['loss_joint']))
    key = 'loss_wls' if alpha == 1.0 else 'loss_joint'
    bi = min(range(len(recs)), key=lambda i: recs[i][key])
    for i, q in enumerate(recs):
        q['selected'] = int(i == bi)
    log(fh, '    %-11s selected r=%d by %s=%.6f' %
        (name, bi, key, recs[bi][key]))
    return mf, recs[bi], recs


def fit_all(prob, cell, floor, budget, fh):
    """Fit the same VariogramProblem under the 8-model protocol and return {name: Baseline}.

    Unprimed / primed differ only in ``alpha``: same starts, same lr, same Adam + convergence criterion.
    ``Baseline.extra['starts']`` holds all start records for the four gradient families.
    """
    out = {}
    conv = budget['conv']
    N = budget['N']
    n_starts = int(budget.get('n_starts', N_STARTS))
    scale = float(np.std(np.asarray(prob.z)) or 1.0)

    def put(name, model, params, K, t0, **extra):
        # n_starts: gradient families = 2 Adam starts; Mats = 2 PSO restarts; IsoS = a single convex NNLS solve
        ns = (n_starts if name in ('Mat', 'Mat_prime', 'AniS', 'AniS_prime')
              else (budget['restarts'] if name in ('Mats', 'Mats_prime')
                    else 1))
        e = dict(init_from=INIT_OF[name], lr=LR_OF[name],
                 n_starts=ns, start_id='NA', opt_steps='', opt_rel='')
        e.update(extra)
        out[name] = Baseline(name, model, params, K, time.time() - t0, e)
        log(fh, '    %-11s %6.1fs  K=%-4s steps=%-6s rel=%s' %
            (name, out[name].runtime, K,
             e.get('opt_steps', ''), e.get('opt_rel', '')))

    # 1) Four gradient families: 2 starts each, per-family lr, best start selected by each family's own training objective
    for idx, (name, key, alpha) in enumerate(
            (('Mat', 'matern', 1.0), ('Mat_prime', 'matern', ALPHA),
             ('AniS', 'spectral', 1.0), ('AniS_prime', 'spectral', ALPHA)), 1):
        progress.emit('Model %d/8 starting %s (%d starts x Adam, at most %d steps per start)'
                      % (idx, name, n_starts,
                         conv['chunk'] * conv['max_chunks']))
        t = time.time()
        mf, best, recs = grad_fit(name, prob, key, alpha, LR_OF[name],
                                  cell, scale, floor, N, conv, n_starts, fh)
        put(name, mf, best['params'], None, t,
            info=best['info'], starts=recs, start_id=best['start_id'],
            opt_steps=best['steps'], opt_rel=best['rel'])

    # 2) IsoS: NNLS gives the WLS global optimum; IsoS' converts that solution to a differentiable parameterization and then refines jointly
    progress.emit('Model 5/8 starting IsoS (convex NNLS solve with a 30-frequency J0 basis)')
    t = time.time()
    isos = fit_variogram(prob, model='shapiro_botha', method='nnls', N=N,
                       cell=cell, floor=floor, evaluate=False)
    put('IsoS', isos.model, isos.params, None, t, info=isos.info)
    p = np.asarray(isos.params['p'], dtype=np.float64)
    tau = np.asarray(isos.params['tau2'], dtype=np.float64)
    p0 = dict(raw_p=jnp.asarray(softplus_inv(p)),
              raw_tau2=jnp.asarray(softplus_inv(tau)))
    t = time.time()
    progress.emit('Model 6/8 starting IsoS_prime (joint-objective refinement from the NNLS solution)')
    p1, info = fit_until_converged(isos.model, p0, prob, alpha=ALPHA,
                                   lr=LR_OF['IsoS_prime'], **conv)
    steps, rel = conv_info(info)
    put('IsoS_prime', isos.model, p1, None, t, info=info,
        opt_steps=steps, opt_rel=rel)

    # 3) Mats: PSO searches K=2..6, selecting K by pure WLS
    progress.emit('Model 7/8 starting Mats (PSO searches K=2..6: %d particles x %d iterations x '
                  '%d restarts, usually the slowest step for this field)'
                  % (budget['particles'], budget['iters'], budget['restarts']))
    t = time.time()
    mats = fit_variogram(prob, model='nested_matern', method='pso', ks=KS,
                         nus=NUS, selection='bestWLS', cell=cell, floor=floor,
                         pso_particles=budget['particles'],
                         pso_iters=budget['iters'], restarts=budget['restarts'],
                         evaluate=False)
    put('Mats', mats.model, mats.params, mats.K, t,
        info=mats.info, candidates=mats.candidates, by_rule=mats.by_rule)

    # 4) Mats': reuse Mats's WLS-refined solution at each K, refine by the joint objective, then select K by the joint objective
    progress.emit('Model 8/8 starting Mats_prime (joint refinement at each K, then select K by the joint objective)')
    t = time.time()
    best = None
    cand_rows = []
    for c in mats.candidates:
        m, q0, K = c['model'], c['params'], int(c['K'])
        progress.emit('  Mats_prime refining K=%d' % K)
        q1, cinfo = fit_until_converged(m, q0, prob, alpha=ALPHA,
                                        lr=LR_OF['Mats_prime'], **conv)
        fn, _ = make_loss(m, prob, alpha=ALPHA)
        val = float(fn(q1))
        cs, cr = conv_info(cinfo)
        cand_rows.append(dict(K=K, loss_wls=float(c['loss_wls']),
                              loss_joint=val, steps=cs, rel=cr))
        if best is None or val < best[0]:
            best = (val, K, m, q1, cs, cr)
    put('Mats_prime', best[2], best[3], best[1], t,
        candidates=cand_rows, selection='bestJoint',
        opt_steps=best[4], opt_rel=best[5])
    return out


def evaluate_one(b, prob, splits, w, g_ref, g_emp, batch=256):
    """Return per-split metrics plus field-level scalar metrics."""
    m, p = b.model, b.params
    fn07, aux07 = make_loss(m, prob, alpha=ALPHA)
    fn10, _ = make_loss(m, prob, alpha=1.0)
    g = np.asarray(m.gamma(p, prob.dxy), dtype=np.float64)
    eps_ref = (float(np.sqrt(np.sum(w * (g - g_ref) ** 2)))
               if g_ref is not None else None)
    eps_emp = float(np.sqrt(np.sum(w * (g - g_emp) ** 2)))
    lo = kriging.loocv(m, p, prob.X, prob.z, k=24)
    scal = dict(eps_gamma_ref=eps_ref, eps_gamma_emp=eps_emp,
                loss_wls=float(fn10(p)), loss_joint=float(fn07(p)),
                loss_var=float(aux07(p)['lv']),
                loss_loocv=float(aux07(p)['ll']),
                loocv_rmse=float(lo['rmse']), tau2=float(m.nugget(p)))
    per = []
    for Xtr, ztr, Xev, zev in splits:
        Xtr_j, ztr_j, Xev_j = (jnp.asarray(Xtr), jnp.asarray(ztr),
                               jnp.asarray(Xev))
        pred = np.empty(len(zev))
        for s in range(0, len(zev), batch):
            sl = slice(s, min(s + batch, len(zev)))
            pm, _ = kriging.krige(m, p, Xtr_j, ztr_j, Xev_j[sl], k=32)
            pred[sl] = np.asarray(pm)
        rmse = float(np.sqrt(np.mean((pred - zev) ** 2)))
        const = float(np.sqrt(np.mean((float(np.mean(ztr)) - zev) ** 2)))
        per.append(dict(n_cond=len(ztr), n_eval=len(zev),
                        rmse_eval=rmse, rmse_const=const))
    return scal, per


def rows_for_case(group, case, kind, fits, prob, splits, w,
                  g_ref, g_emp, source_json, fh, delta=DELTA,
                  n_loocv=400):
    """Produce raw-table rows per (field, model, split); both conventions are reported side by side, with denominators stated."""
    evals = {}
    progress.emit('Fitting complete; evaluating 8 models: LOOCV error + kriging predictions over three splits')
    for idx, name in enumerate(MODEL_ORDER, 1):
        progress.emit('Evaluating %d/8 %s' % (idx, name))
        scal, per = evaluate_one(fits[name], prob, splits, w, g_ref, g_emp)
        evals[name] = (scal, per)

    rows = []
    for name in MODEL_ORDER:
        b = fits[name]
        scal, per = evals[name]
        # Paired improvement: RMSE improvement relative to Mat (pure WLS single structure) on the same split, negative = more accurate
        ref_mat = evals['Mat'][1]
        for s, q in enumerate(per):
            rm, rc = q['rmse_eval'], q['rmse_const']
            paired = 100.0 * (rm - ref_mat[s]['rmse_eval']) / \
                max(ref_mat[s]['rmse_eval'], 1e-30)
            absolute = 100.0 * (rm - rc) / max(rc, 1e-30)
            nus = ''
            if name in ('Mats', 'Mats_prime'):
                nus = '/'.join(str(v) for v in NUS[b.K])
            elif name == 'Mat' or name == 'Mat_prime':
                nus = '1.5'
            rows.append(dict(
                group=group, case=case, kind=kind, split=s, seed=11 + s,
                n_cond=q['n_cond'], n_eval=q['n_eval'],
                model=name, calib=CALIB_OF[name], alpha=ALPHA_OF[name],
                floor_delta=delta, n_loocv=n_loocv,
                K_search='2..6' if name in ('Mats', 'Mats_prime') else 'NA',
                K_selected=(b.K if name in ('Mats', 'Mats_prime') else 'NA'),
                nus=nus,
                n_params=int(getattr(b.model, 'n_params', 0)),
                init_from=b.extra.get('init_from', ''),
                n_starts=b.extra.get('n_starts', 1),
                start_id=b.extra.get('start_id', 'NA'),
                lr=b.extra.get('lr', 'NA'),
                opt_steps=b.extra.get('opt_steps', ''),
                opt_rel=b.extra.get('opt_rel', ''),
                eps_gamma_ref=('' if scal['eps_gamma_ref'] is None
                               else round(scal['eps_gamma_ref'], 8)),
                eps_gamma_emp=round(scal['eps_gamma_emp'], 8),
                loss_wls=round(scal['loss_wls'], 8),
                loss_joint=round(scal['loss_joint'], 8),
                loocv_rmse=round(scal['loocv_rmse'], 8),
                rmse_eval=round(rm, 8), rmse_const=round(rc, 8),
                paired_imp=round(paired, 6), absolute_imp=round(absolute, 6),
                tau2=round(scal['tau2'], 8),
                runtime_s=round(b.runtime, 3), source_json=source_json))
    return rows, evals


def write_csv(path, rows, fields=None):
    with io.open(path, 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=fields or FIELDS, lineterminator='\n')
        wr.writeheader()
        for r in rows:
            wr.writerow(r)


def start_rows(fits, case):
    """All start records for the four gradient families (excluding the params / info objects)."""
    out = []
    for name in ('Mat', 'Mat_prime', 'AniS', 'AniS_prime'):
        for q in fits[name].extra.get('starts', []):
            out.append({k: q[k] for k in START_FIELDS if k != 'case'})
            out[-1]['case'] = case
    return out


def summary(evals):
    """Field-level summary: means over three splits + both conventions side by side (different denominators, no conversion)."""
    out = {}
    for name in MODEL_ORDER:
        scal, per = evals[name]
        rm = float(np.mean([q['rmse_eval'] for q in per]))
        rc = float(np.mean([q['rmse_const'] for q in per]))
        ref = float(np.mean([q['rmse_eval'] for q in evals['Mat'][1]]))
        out[name] = dict(rmse_eval=rm, rmse_const=rc,
                         paired_imp_pct=100.0 * (rm - ref) / max(ref, 1e-30),
                         absolute_imp_pct=100.0 * (rm - rc) / max(rc, 1e-30),
                         eps_gamma_ref=scal['eps_gamma_ref'],
                         eps_gamma_emp=scal['eps_gamma_emp'],
                         loss_wls=scal['loss_wls'],
                         loss_joint=scal['loss_joint'],
                         loocv_rmse=scal['loocv_rmse'], tau2=scal['tau2'])
    return out
