# -*- coding: utf-8 -*-
"""Data source for the mechanism diagnostic in the main-manuscript appendix figure fig:B:ablation.

This corresponds to panel (b) of fig:B:ablation in the manuscript (number of spectral atoms M
  versus variogram error); panel (a) is replotted from the alpha group's long table
  raw_alpha.csv, and panel (c) is taken from sample_size_early.json -- neither is produced by
  this script. Table tab:A:alpha is likewise recomputed from the alpha group's long table,
  not by this script.

Supporting claim
  The degrees of freedom of the spectral dictionary have a saturation point; this diagnostic
  is not used to judge model quality.

Data sources
  Input: synthetic fields from paperlib/synth.py;
    output: the basis section of outputs/stage3/ablation.json (read by stage2_figs_summary.py).

Running
  python scripts/stage3/ablation.py

Prerequisites and cost
  Requires JAX, about 9 minutes;
  diagnostics and are not read by the current main-manuscript figures.
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'krigax', 'src'))
import jax.numpy as jnp
from paperlib import synth, data
from krigax import models, fitting as fit, kriging

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
OUT = os.path.join(ROOT, 'outputs', 'stage3')
os.makedirs(OUT, exist_ok=True)

STEPS = 300


def wiggle_index(m, p, cell, h0_frac=0.55, h1_frac=0.95):
    """Compute the RMS of the second difference of gamma over the long-lag segment along the E-W direction (normalized)"""
    ny_guess = 96
    hmax = h1_frac * ny_guess * cell
    hs = np.arange(h0_frac * ny_guess * cell, hmax, cell)
    dxy = np.stack([hs, np.zeros_like(hs)], 1)
    g = np.asarray(m.gamma(p, jnp.asarray(dxy)))
    d2 = np.diff(g, 2)
    return float(np.sqrt(np.mean(d2 ** 2)) / max(np.mean(g), 1e-9))


def run(model, prob, lr, steps=STEPS, alpha=0.7):
    p = model.init_params(seed=0)
    fn, _ = fit.make_loss(model, prob, alpha=alpha)
    p, h = fit.adam(fn, p, steps=steps, lr=lr, verbose=False)
    return p, h


out = {}

# ---------------------------------------------------------------- A. α
print('== A. Loss weight alpha ==')
rows = []
for case_name in ['S4_twist', 'S5_ring']:
    case = synth.make_case(case_name, seed=3)
    z, cell = case['z'], case['dh']
    prob = fit.Problem.from_arrays(z, cell, n_loocv=400, k_nbr=24)
    w = np.asarray(prob.weights)
    g_true = np.asarray(synth.gamma_true(case, np.asarray(prob.dxy)))
    N = int(2 ** np.ceil(np.log2(1.4 * max(z.shape))))
    for alpha in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]:
        m = models.SpectralModel(N=N, dh=cell, window='hann', n_ang=12)
        p, _ = run(m, prob, 4e-2, alpha=alpha)
        g = np.asarray(m.gamma(p, prob.dxy))
        lo = kriging.loocv(m, p, prob.X, prob.z, k=24)
        r = dict(case=case_name, alpha=alpha,
                 wrmse_true=float(np.sqrt(np.sum(w * (g - g_true) ** 2))),
                 loocv=lo['rmse'])
        rows.append(r)
        print('  %-10s alpha=%.1f  true=%.4f loocv=%.4f' %
              (case_name, alpha, r['wrmse_true'], r['loocv']), flush=True)
out['alpha'] = rows

# ---------------------------------------------------------------- B. Number of basis functions
print('\n== B. Spectral degrees of freedom (number of azimuth angles) ==')
rows = []
for case_name in ['S4_twist', 'S6_star3']:
    case = synth.make_case(case_name, seed=3)
    z, cell = case['z'], case['dh']
    prob = fit.Problem.from_arrays(z, cell, n_loocv=400, k_nbr=24)
    w = np.asarray(prob.weights)
    g_true = np.asarray(synth.gamma_true(case, np.asarray(prob.dxy)))
    N = int(2 ** np.ceil(np.log2(1.4 * max(z.shape))))
    for n_ang in [2, 4, 8, 12, 16, 24]:
        m = models.SpectralModel(N=N, dh=cell, window='hann', n_ang=n_ang)
        p, _ = run(m, prob, 4e-2)
        g = np.asarray(m.gamma(p, prob.dxy))
        lo = kriging.loocv(m, p, prob.X, prob.z, k=24)
        r = dict(case=case_name, n_ang=n_ang, M=m.sc.M, n_par=m.n_params,
                 wrmse_true=float(np.sqrt(np.sum(w * (g - g_true) ** 2))),
                 loocv=lo['rmse'])
        rows.append(r)
        print('  %-10s n_ang=%2d M=%3d  true=%.4f loocv=%.4f' %
              (case_name, n_ang, m.sc.M, r['wrmse_true'], r['loocv']), flush=True)
out['basis'] = rows

# ---------------------------------------------------------------- C. Window functions
print('\n== C. Window functions ==')
rows = []
for case_name in ['S1_ellipse', 'S5_ring']:
    case = synth.make_case(case_name, seed=3)
    z, cell = case['z'], case['dh']
    prob = fit.Problem.from_arrays(z, cell, n_loocv=400, k_nbr=24)
    w = np.asarray(prob.weights)
    g_true = np.asarray(synth.gamma_true(case, np.asarray(prob.dxy)))
    N = int(2 ** np.ceil(np.log2(1.4 * max(z.shape))))
    for win in ['none', 'hann', 'hann_radial']:
        m = models.SpectralModel(N=N, dh=cell, window=win, n_ang=12)
        p, _ = run(m, prob, 4e-2)
        g = np.asarray(m.gamma(p, prob.dxy))
        lo = kriging.loocv(m, p, prob.X, prob.z, k=24)
        r = dict(case=case_name, window=win,
                 wrmse_true=float(np.sqrt(np.sum(w * (g - g_true) ** 2))),
                 loocv=lo['rmse'], wiggle=wiggle_index(m, p, cell))
        rows.append(r)
        print('  %-10s win=%-12s true=%.4f loocv=%.4f wiggle=%.4f' %
              (case_name, win, r['wrmse_true'], r['loocv'], r['wiggle']), flush=True)
out['window'] = rows

with open(os.path.join(OUT, 'ablation.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('\nDONE -> outputs/stage3/ablation.json')
