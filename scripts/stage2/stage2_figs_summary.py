# -*- coding: utf-8 -*-
"""Main manuscript conclusion figures: redrawn from the synth/alpha/dem_size raw long tables and result diagnostics.

Corresponding to fig:synth_results in the manuscript (fig04_synthetic_results.png): reference variogram error and independent evaluation point RMSE for the nine-structure, four-family conventional calibration;
  fig:B:ablation (fig09_ablation.png): alpha sweep, spectral atom count saturation and learning curves;
  tables tab:A:synth, tab:A:alpha and tab:sparse_n are all recomputed from the same long tables.

Supporting arguments
  Optimal variogram representation and optimal prediction do not coincide; alpha=0 is a degenerate solution; joint-calibration gains diverge with model capacity.

Data sources
  Input: outputs/stage1/synth/raw_all.csv, alpha/raw_alpha.csv,
    dem_size/raw_size.csv and outputs/stage3/ablation.json,
    outputs/stage3/sample_size_early.json;
    Output: PNG files with the same names in outputs/stage2/figs_paper/ and manuscript/figs/.

Usage
  python scripts/stage2/stage2_figs_summary.py --only fig04
  python scripts/stage2/stage2_figs_summary.py --only 9

Prerequisites and cost
  Neither function refits; both run in seconds. The default entry point generates only the main manuscript figures listed in this module header;
  fig04() and fig15() are additional entry points and are not called in the default reproduction chain.
"""
import csv
import io
import json
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA = os.path.join(ROOT, 'outputs', 'stage1')
OUT = os.path.join(ROOT, 'outputs', 'stage2', 'figs_paper')
FIG = os.path.join(ROOT, 'manuscript', 'figs')
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.unicode_minus': False,
                     'savefig.dpi': 300, 'figure.dpi': 120})

COL = {'Mat': '#4C72B0', 'Mats': '#DD8452', 'IsoS': '#55A868',
       'AniS': '#C44E52', 'AniS_prime': '#8172B3'}
LB = {'Mat': 'Mat', 'Mats': 'Mats(K)', 'IsoS': 'IsoS', 'AniS': 'AniS'}

# --- Main manuscript figures ---
# Recreate the plotting environment from a clean rcParams baseline (DPI 400 / font 8.5),
# ensuring the main manuscript PNGs are pixel-for-pixel identical.
FIGS = os.path.join(ROOT, 'manuscript', 'figs')
os.makedirs(FIGS, exist_ok=True)
RC = dict(matplotlib.rcParamsDefault)
RC.update({
    'font.size': 8.5, 'axes.labelsize': 8.5, 'axes.titlesize': 9.0,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.linewidth': 0.7, 'lines.linewidth': 1.3,
    'savefig.dpi': 400, 'figure.dpi': 120,
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'axes.unicode_minus': False,
})


def cag_save(fig, name):
    """Write only to the main manuscript figs directory."""
    p = os.path.join(FIGS, name)
    fig.savefig(p, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('->', p)


def rows(rel):
    with io.open(os.path.join(DATA, rel), encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, bbox_inches='tight', pad_inches=0.03)
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print('wrote', name)


def mean_std(rs, base, model, key):
    v = []
    for r in rs:
        if r['model'] != model or not r['case'].startswith(base):
            continue
        if r.get(key) in (None, '', 'nan'):
            continue
        v.append(float(r[key]))
    return (np.mean(v), np.std(v)) if v else (np.nan, 0.0)


def fig04():
    rs = rows('synth/raw_all.csv')
    cases = ['S1_ellipse', 'S2_matern', 'S3_cross', 'S4_twist', 'S5_ring',
             'S6_star3', 'S7_ahole', 'S8_dhole', 'S9_hole150']
    cl = [c.split('_')[0] for c in cases]
    mods = ['Mat', 'Mats', 'IsoS', 'AniS']
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.9))
    for ax, key, ylab in zip(axes, ['eps_gamma_ref', 'rmse_eval'],
                             ['Reference variogram error  $\\varepsilon_\\gamma$',
                              'Held-out interpolation RMSE']):
        xs = np.arange(len(cases)); w = 0.20
        for i, m in enumerate(mods):
            mu = [mean_std(rs, c, m, key)[0] for c in cases]
            sd = [mean_std(rs, c, m, key)[1] for c in cases]
            ax.bar(xs + (i - 1.5) * w, mu, w * 0.9, yerr=sd, capsize=1.2,
                   color=COL[m], label=LB[m], ecolor='#444',
                   error_kw=dict(lw=0.5))
        ax.set_xticks(xs); ax.set_xticklabels(cl, fontsize=7, rotation=30,
                                              ha='right')
        ax.set_ylabel(ylab); ax.grid(axis='y'); ax.grid(axis='x', visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, ncol=4, loc='upper center',
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout()
    save(fig, 'fig04_synthetic_results.png')


def fig04():
    """Main manuscript synthetic results figure (fig:synth_results): same source data as fig04.

    Only raises the legend to leave clearance (DPI 400 / figsize 9.2x3.1), merged as-is from
    cag_redraw_figs.fig04_legend_fix(). Writes only to manuscript/figs/.
    """
    with plt.rc_context(RC):
        with io.open(os.path.join(DATA, 'synth/raw_all.csv'),
                     encoding='utf-8') as fh:
            rs = list(csv.DictReader(fh))
        cases = ['S1_ellipse', 'S2_matern', 'S3_cross', 'S4_twist', 'S5_ring',
                 'S6_star3', 'S7_ahole', 'S8_dhole', 'S9_hole150']
        cl = [c.split('_')[0] for c in cases]
        mods = ['Mat', 'Mats', 'IsoS', 'AniS']
        col = {'Mat': '#4C72B0', 'Mats': '#DD8452',
               'IsoS': '#55A868', 'AniS': '#C44E52'}
        lab = {'Mat': 'Mat', 'Mats': 'Mats(K)', 'IsoS': 'IsoS', 'AniS': 'AniS'}

        def ms(base, model, key):
            v = [float(r[key]) for r in rs
                 if r['model'] == model and r['case'].startswith(base)
                 and r.get(key) not in (None, '', 'nan')]
            return (np.mean(v), np.std(v)) if v else (np.nan, 0.0)

        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.1))
        for ax, key, ylab in zip(axes, ['eps_gamma_ref', 'rmse_eval'],
                                 ['Reference variogram error  $\\varepsilon_\\gamma$',
                                  'Held-out interpolation RMSE']):
            xs = np.arange(len(cases)); w = 0.20
            for i, m in enumerate(mods):
                mu = [ms(c, m, key)[0] for c in cases]
                sd = [ms(c, m, key)[1] for c in cases]
                ax.bar(xs + (i - 1.5) * w, mu, w * 0.9, yerr=sd, capsize=1.2,
                       color=col[m], label=lab[m], ecolor='#444',
                       error_kw=dict(lw=0.5))
            ax.set_xticks(xs)
            ax.set_xticklabels(cl, fontsize=7, rotation=30, ha='right')
            ax.set_ylabel(ylab); ax.grid(axis='y'); ax.grid(axis='x', visible=False)
        h, l = axes[0].get_legend_handles_labels()
        # First reserve 16% space for the top legend, then place the legend above the plotting area
        fig.tight_layout(rect=(0, 0, 1, 0.84))
        fig.legend(h, l, fontsize=7.5, ncol=4, loc='upper center',
                   bbox_to_anchor=(0.5, 0.965), frameon=False)
        cag_save(fig, 'fig04_synthetic_results.png')


def fig15():
    """Joint determination of sample size and capacity: 2×3 panels, full eight-model comparison.

    Data are taken only from dem_size/raw_size.csv (split=0, single-split point estimate).
    (a)(b) eps_ref pure WLS/joint; (c)(d) interpolation RMSE pure WLS/joint;
    (e) spectral representation effect 100(c-S)/c (negative = not dominant); (f) joint-calibration effect for four families 100(m-m')/m.
    """
    rs = rows('dem_size/raw_size.csv')
    ns = sorted(set(int(r['n']) for r in rs))
    sites = sorted(set(r['site'] for r in rs))
    WLS = ['Mat', 'Mats', 'IsoS', 'AniS']
    JOINT = ['Mat_prime', 'Mats_prime', 'IsoS_prime', 'AniS_prime']
    LB2 = dict(LB)
    LB2.update({'Mat_prime': "Mat'", 'Mats_prime': "Mats'",
                'IsoS_prime': "IsoS'", 'AniS_prime': "AniS'"})
    COL2 = dict(COL)
    COL2.update({'Mat_prime': '#6E9BD1', 'Mats_prime': '#E9A97A',
                 'IsoS_prime': '#82BB8F', 'AniS_prime': '#8172B3'})
    V = {}
    for r in rs:
        V[(int(r['n']), r['site'], r['model'])] = {
            k: float(r[k]) for k in ('eps_ref', 'rmse_eval', 'rmse_const')
            if r.get(k) not in (None, '', 'nan')}

    def mean_4(n, model, key):
        return np.mean([V[(n, s, model)][key] for s in sites])

    def repr_effect(n, joint):
        vals = []
        for s in sites:
            fam = JOINT[:3] if joint else WLS[:3]
            c = min(V[(n, s, m)]['rmse_eval'] for m in fam)
            anis = V[(n, s, 'AniS_prime' if joint else 'AniS')]['rmse_eval']
            vals.append(100.0 * (c - anis) / c)
        return float(np.median(vals))

    def gain_effect(n, base):
        prime = {'Mat': 'Mat_prime', 'Mats': 'Mats_prime',
                 'IsoS': 'IsoS_prime', 'AniS': 'AniS_prime'}[base]
        return float(np.median([
            100.0 * (V[(n, s, base)]['rmse_eval'] -
                     V[(n, s, prime)]['rmse_eval']) /
            V[(n, s, base)]['rmse_eval'] for s in sites]))

    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.2))
    panels = [(axes[0, 0], 'eps_ref', WLS, '(a) Variogram error (WLS)'),
              (axes[0, 1], 'eps_ref', JOINT, "(b) Variogram error (joint)"),
              (axes[0, 2], 'rmse_eval', WLS, '(c) Held-out RMSE (WLS)'),
              (axes[1, 0], 'rmse_eval', JOINT, "(d) Held-out RMSE (joint)")]
    for ax, key, fam, title in panels:
        for m in fam:
            ax.plot(ns, [mean_4(n, m, key) for n in ns], marker='o', ms=3.2,
                    color=COL2[m], label=LB2[m], lw=1.2)
        if key == 'rmse_eval':
            ax.plot(ns, [np.mean([V[(n, s, 'AniS_prime')]['rmse_const']
                                  for s in sites]) for n in ns],
                    ls=':', color='#888888', lw=1.0, label='const mean')
        ax.set_title(title, fontsize=8.5)
        ax.grid(alpha=0.3)
        ax.set_ylabel(r'$\varepsilon_{\gamma,\rm ref}$' if key == 'eps_ref'
                      else 'RMSE')

    ax = axes[1, 1]
    ax.plot(ns, [repr_effect(n, False) for n in ns], marker='o', ms=3.4,
            color=COL['AniS'], label='AniS vs WLS best', lw=1.2)
    ax.plot(ns, [repr_effect(n, True) for n in ns], marker='s', ms=3.4,
            color=COL['AniS_prime'], label="AniS' vs joint best", lw=1.2)
    ax.axhline(0, color='#333333', lw=0.8)
    ax.set_title('(e) Spectral representation effect (%)', fontsize=8.5)
    ax.set_ylabel('100(c-S)/c'); ax.grid(alpha=0.3)

    ax = axes[1, 2]
    for base, c in [('Mat', COL['Mat']), ('Mats', COL['Mats']),
                    ('IsoS', COL['IsoS']), ('AniS', COL['AniS'])]:
        ax.plot(ns, [gain_effect(n, base) for n in ns], marker='o', ms=3.2,
                color=c, label='%s -> %s\'' % (LB[base], LB[base]), lw=1.2)
    ax.axhline(0, color='#333333', lw=0.8)
    ax.set_title("(f) Joint-calibration gain (%)", fontsize=8.5)
    ax.set_ylabel("100(m-m')/m"); ax.grid(alpha=0.3)

    for ax in axes.ravel():
        ax.set_xscale('log', base=2)
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns], fontsize=6.0, rotation=40,
                           ha='right')
        ax.set_xlabel('conditioning points  $n$', fontsize=7.5)
        ax.legend(fontsize=6.0, frameon=True, facecolor='white',
                  edgecolor='none', framealpha=1.0, ncol=2, loc='best')
    fig.tight_layout(pad=0.7, w_pad=0.8, h_pad=1.0)
    save(fig, 'fig15_dem_size.png')


def fig09():
    """(a) alpha α ablation; (b)(c) dictionary-capacity and learning-curve panels."""
    e2 = rows('alpha/raw_alpha.csv')
    with io.open(os.path.join(ROOT, 'outputs', 'stage3', 'ablation.json'),
                 encoding='utf-8') as fh:
        ab = json.load(fh)
    with io.open(os.path.join(ROOT, 'outputs', 'stage3', 'sample_size_early.json'),
                 encoding='utf-8') as fh:
        d4 = json.load(fh)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.6))
    a = axes[0]
    alphas = sorted(set(float(r['alpha']) for r in e2))
    for key, ls, mk, lab, col in (
            ('eps_gamma_ref', '-', 'o', 'variogram error', COL['AniS']),
            ('rmse_eval', '--', 's', 'held-out RMSE', COL['Mat'])):
        v = [np.mean([float(r[key]) for r in e2
                      if abs(float(r['alpha']) - t) < 1e-9
                      and r[key] not in ('', 'nan')]) for t in alphas]
        a.plot(alphas, v, ls, marker=mk, ms=3.2, color=col, label=lab)
    a.set_yscale('log'); a.axvline(0.7, color='#888', lw=0.8, ls=':')
    a.set_xlabel('loss weight  $\\alpha$'); a.set_ylabel('metric (log scale)')
    a.set_title('$\\alpha$ ablation', fontsize=8.5); a.grid(alpha=0.3)
    a.legend(fontsize=6.5, frameon=False, loc='upper right')

    b = axes[1]
    Ms = sorted(set(x['M'] for x in ab['basis']))
    for cn, mk, col in (('S4_twist', 'o', COL['AniS']),
                        ('S6_star3', 's', COL['Mat'])):
        v = [np.mean([x['wrmse_true'] for x in ab['basis']
                      if x['M'] == M and x['case'] == cn]) for M in Ms]
        b.plot(Ms, v, marker=mk, ms=3.2, color=col, label=cn)
    b.set_xlabel('number of spectral atoms  $M$')
    b.set_ylabel('variogram error'); b.set_title('frame size saturates', fontsize=8.5)
    b.legend(fontsize=6.3, frameon=False); b.grid(alpha=0.3)

    c = axes[2]
    ns = sorted(set(x['n'] for x in d4))
    for m, mk, col, lab in (('Mat1', 'o', COL['Mat'], 'Matérn'),
                            ('AniS22', 's', COL['AniS'], 'spectral')):
        v = [np.mean([x['wrmse_true'] for x in d4
                      if x['n'] == n and x['case'] == 'S5_ring'
                      and x['model'] == m]) for n in ns]
        c.plot(ns, v, marker=mk, ms=3.0, color=col, label=lab)
    c.set_xscale('log', base=2); c.set_xlabel('sample size  $n$')
    c.set_ylabel('variogram error (S5)'); c.set_title('learning curve', fontsize=8.5)
    c.legend(fontsize=6.3, frameon=False); c.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, 'fig09_ablation.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='fig04,9',
                    help='comma-separated: fig04 (fig:synth_results), 9 (fig:B:ablation);'
                         '4/15 are additional entry points, called only when explicitly specified')
    a = ap.parse_args()
    funcs = {'fig04': fig04, '9': fig09, '4': fig04, '15': fig15}
    for key in [x.strip() for x in a.only.split(',') if x.strip()]:
        funcs[key]()
