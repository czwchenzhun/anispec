# -*- coding: utf-8 -*-
"""Main manuscript appendix figure: variograms of four model families along two principal axes for the S5/S7 hole and elliptical ring.

Corresponding to fig:B:hole in the manuscript (fig05_hole_effect.png): four panels (a--d) for the S5 ring and S7 elliptical ring;
  the "IsoS isotropic boundary" determination in §3.1 of the main text cites this figure, and the reproduced curves are written alongside the figure output.

Supporting arguments
  IsoS's J0 basis depends only on |h|, so both axes return the same curve; Mats and AniS can give different shapes on the two axes.
  This script refits S5/S7 under the same protocol as synth and does not read the synth_hole long table.

Data sources
  Input: S5/S7 synthetic fields from paperlib.synth;
    Output: fig05_hole_effect.png in outputs/stage2/figs_paper/ and manuscript/figs/, and
    hole_curves.json in outputs/stage2/figs_paper/.

Usage
  python scripts/stage2/stage2_figs_hole.py

Prerequisites and cost
  Requires JAX, about 3 minutes; this file is the sole generator of fig:B:hole.
"""
import io
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'krigax', 'src'))
from paperlib import synth
from krigax import fitting as fit
from krigax.fitting import VariogramProblem

OUT = os.path.join(ROOT, 'outputs', 'stage2', 'figs_paper')
FIG = os.path.join(ROOT, 'manuscript', 'figs')
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8.2,
                     'axes.titlesize': 8.6, 'legend.fontsize': 6.6,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'savefig.dpi': 300, 'figure.dpi': 120,
                     'axes.grid': True, 'grid.alpha': 0.22,
                     'grid.linewidth': 0.5, 'axes.linewidth': 0.7})

N, DH, DELTA = 96, 9.48, 0.02
KS = (2, 3, 4, 5, 6)
NUS = {
    2: (0.5, 1.5), 3: (0.5, 1.5, 2.5),
    4: (0.5, 1.5, 2.5, 'gau'),
    5: (0.5, 0.5, 1.5, 2.5, 'gau'),
    6: (0.5, 0.5, 1.5, 2.5, 'gau', 1.5),
}
COL = {'truth': '#111111', 'Mat': '#4C72B0', 'Mats': '#DD8452',
       'IsoS': '#55A868', 'AniS': '#C44E52'}
LB = {'truth': 'truth', 'Mat': 'Mat', 'Mats': 'Mats(K)',
      'IsoS': 'IsoS', 'AniS': 'AniS'}
CASE_LB = {'S5_ring': 'S5 ring (isotropic)', 'S7_ahole': 'S7 ellipse ring'}
# True design periods: S5 isotropic 240 km; S7 major axis 200 km, minor axis 125 km (30°)
TRUE_P = {
    'S5_ring': dict(u=240.0, v=240.0, u_ang=0.0),
    'S7_ahole': dict(u=200.0, v=125.0, u_ang=30.0),
}


def fit_four(case_name):
    """Fit four families on a single field under the pure-WLS protocol of synth, returning {model: (model_obj, params)}."""
    case = synth.make_case(case_name, N=N, dh=DH, seed=0)
    z = np.asarray(case['z'])
    prob = VariogramProblem.from_grid(z, cell=DH, n_loocv=400, k_nbr=24,
                                      hmax_frac=0.5, seed=0)
    floor = DELTA * float(np.var(z))
    kw = dict(cell=DH, N=256, floor=floor, seed=0)
    out = {}
    # Single-structure elliptical Matern, pure WLS
    out['Mat'] = fit.fit_variogram(prob, model='matern', method='wls', **kw)
    # Nested Matern, PSO searches K=2..6, bestWLS selects K
    out['Mats'] = fit.fit_variogram(
        prob, model='nested_matern', method='pso', ks=KS, nus=NUS,
        selection='bestWLS', pso_particles=24, pso_iters=150,
        restarts=2, **kw)
    # Shapiro–Botha, NNLS (isotropic J0 basis)
    out['IsoS'] = fit.fit_variogram(prob, model='shapiro_botha',
                                  method='nnls', **kw)
    # Non-negative anisotropic spectral dictionary, pure WLS
    out['AniS'] = fit.fit_variogram(prob, model='spectral',
                                    method='wls', **kw)
    return case, prob, out


def gamma_curve(case, fitted, ang_deg, hh):
    t = np.deg2rad(ang_deg)
    dxy = np.stack([hh * np.cos(t), hh * np.sin(t)], -1)
    truth = np.asarray(synth.gamma_true(case, dxy))
    curves = {'truth': truth}
    for name, res in fitted.items():
        curves[name] = np.asarray(res.model.gamma(res.params, dxy))
    return curves


def main():
    hh = np.arange(0, 420, 4.0)
    archive = {}
    fig, axes = plt.subplots(2, 2, figsize=(7.28, 3.72),
                             gridspec_kw={'hspace': 0.58, 'wspace': 0.24})
    for i, cn in enumerate(['S5_ring', 'S7_ahole']):
        print('[fit]', cn, flush=True)
        case, prob, fitted = fit_four(cn)
        p = TRUE_P[cn]
        archive[cn] = {
            'models': sorted(fitted.keys()),
            'K_selected': fitted['Mats'].K,
            'lag_km': [float(x) for x in hh],
            'axis_u_deg': p['u_ang'], 'axis_v_deg': p['u_ang'] + 90,
            'period_u_km': p['u'], 'period_v_km': p['v'],
            'gamma': {},
        }
        for j, (axkey, ang) in enumerate([('u', p['u_ang']),
                                          ('v', p['u_ang'] + 90)]):
            cv = gamma_curve(case, fitted, ang, hh)
            archive[cn]['gamma'][axkey] = {
                m: [float(x) for x in cv[m]] for m in ('truth', 'Mat', 'Mats', 'IsoS', 'AniS')
            }
            ax = axes[i, j]
            ax.plot(hh, cv['truth'], '-', color=COL['truth'], lw=1.6,
                    label='true' if (i == 0 and j == 0) else None)
            for m in ('Mat', 'Mats', 'IsoS', 'AniS'):
                ax.plot(hh, cv[m], '--', color=COL[m], lw=1.2,
                        label=LB[m] if (i == 0 and j == 0) else None)
            ax.set_xlim(0, 400); ax.set_ylim(bottom=0)
            ax.set_xlabel('lag (km)')
            if j == 0:
                ax.set_ylabel(r'$\gamma$ (%s)' % CASE_LB[cn].split()[0])
            ax.set_title('%s, %s axis' % (CASE_LB[cn], axkey), fontsize=8.2)
            pr = p[axkey]
            ax.text(0.97, 0.06, 'true period %d km' % int(pr),
                    transform=ax.transAxes, ha='right', fontsize=6.2,
                    style='italic')
    hh_, ll_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(hh_, ll_, fontsize=6.6, ncol=5, loc='upper center',
               bbox_to_anchor=(0.5, -0.005), frameon=False, handlelength=1.5,
               columnspacing=1.3)
    for ax, s in zip(axes.ravel(), ['(a)', '(b)', '(c)', '(d)']):
        ax.text(-0.13, 1.04, s, transform=ax.transAxes, fontsize=9,
                fontweight='bold', va='bottom', ha='left')
    name = 'fig05_hole_effect.png'
    fig.savefig(os.path.join(FIG, name), bbox_inches='tight', pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote', name, flush=True)

    ap = os.path.join(OUT, 'hole_curves.json')
    with io.open(ap, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump({'protocol': {'alpha': 1, 'delta': DELTA, 'N': 256,
                                'n_loocv': 400, 'k_nbr': 24, 'seed': 0},
                   'cases': archive}, fh, ensure_ascii=False, indent=1)
    print('wrote', os.path.relpath(ap, ROOT), flush=True)


if __name__ == '__main__':
    main()
