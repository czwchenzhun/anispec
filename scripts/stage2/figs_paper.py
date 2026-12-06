# -*- coding: utf-8 -*-
"""Main manuscript figures: methodological framework and spectra of six synthetic cases.

Corresponding to fig:workflow in the manuscript (fig01_workflow.png): illustration of the joint objective of the non-negative spectral framework;
  fig:B:cases (fig03_synthetic_cases.png): true spectral density and two-direction variograms of the six synthetic cases.

Supporting arguments
  A single inverse FFT yields the covariance table, variogram and leave-one-out error entering the same differentiable joint objective;
    non-elliptic structures have distinguishable representations in spectral space, but this does not directly translate into an accuracy advantage at independent evaluation points.

Data sources
  Input: synthetic fields from paperlib/synth.py;
    Output: PNG files with the same names in outputs/stage2/figs_paper/ and manuscript/figs/.

Usage
  python scripts/stage2/figs_paper.py --only 3
  python scripts/stage2/figs_paper.py --only workflow

Prerequisites and cost
  Neither function refits; both run in seconds. The default entry point uses only workflow();
  fig01_workflow() is an additional entry point and is not called in the default reproduction chain.
"""
import os, sys, io, re, json, shutil, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'krigax', 'src'))
from paperlib import synth, data
from krigax import models, fitting as fit
from paperlib.plotting import setup_font

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
OUT = os.path.join(ROOT, 'outputs')
FIG = os.path.join(OUT, 'stage2', 'figs_paper')
LATEXFIG = os.path.join(ROOT, 'manuscript', 'figs')
os.makedirs(FIG, exist_ok=True)
os.makedirs(LATEXFIG, exist_ok=True)

setup_font()
plt.rcParams.update({
    'font.size': 8.5, 'axes.labelsize': 8.5, 'axes.titlesize': 9.0,
    'legend.fontsize': 7.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.grid': True, 'grid.alpha': 0.22, 'grid.linewidth': 0.5,
    'axes.linewidth': 0.7, 'lines.linewidth': 1.3,
    'savefig.dpi': 400, 'figure.dpi': 120,
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
})

# single column 90 mm, double column 190 mm (Elsevier)
W1, W2 = 3.50, 7.28

# --- Main manuscript figures ---------------------------------------------
# Recreate the plotting environment from a clean rcParams baseline: this module calls
# setup_font() at the top and additionally changes grid/dpi/fonts; reusing those settings would change the main manuscript PNGs pixel by pixel.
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

C = {'Mat1': '#4c72b0', 'Mat2': '#55a868', 'Mat2Hole': '#8172b3',
     'AniS': '#c44e52', 'AniS22': '#937860', 'IsoS30': '#5c5c5c',
     'PM360': '#ccb974', 'truth': '#111111', 'emp': '#888888'}
LB = {'Mat1': 'Matérn (1 structure)', 'Mat2': 'Matérn (2 structures)',
      'Mat2Hole': 'Matérn + hole atom', 'AniS': 'AniS (wide atoms)',
      'AniS22': 'AniS (narrow atoms)', 'IsoS30': 'IsoS (Shapiro–Botha)',
      'PM360': 'Point-mass spectral'}
CASE_LB = {'S1_ellipse': 'S1 ellipse', 'S2_matern': 'S2 Matérn',
           'S3_cross': 'S3 cross', 'S4_twist': 'S4 twist',
           'S5_ring': 'S5 ring', 'S6_star3': 'S6 star3',
           'S7_ahole': 'S7 elliptical ring', 'S8_dhole': 'S8 damped ring',
           'S9_hole150': 'S9 short ring'}
ROI_LB = {'R1': 'R1 Plateau margin', 'R2': 'R2 Loess Plateau',
          'R3': 'R3 SE Hills'}


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    shutil.copy(p, os.path.join(LATEXFIG, name))
    print('->', p)


def tag(ax, s, x=-0.13, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold',
            va='bottom', ha='left')


# --------------------------------------------------------------------------
def fig01_workflow():
    """Schematic of the framework."""
    fig = plt.figure(figsize=(W2, 2.62))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 104); ax.set_ylim(0, 44); ax.axis('off')

    def box(x, y, w, h, txt, fc='#eef2f7', ec='#44546a', fs=7.1):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.8,
                                   zorder=2))
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center',
                fontsize=fs, zorder=3, linespacing=1.45)

    def arrow(p0, p1, ls='-', col='#44546a', lw=0.9):
        ax.annotate('', xy=p1, xytext=p0,
                    arrowprops=dict(arrowstyle='-|>', lw=lw, color=col,
                                    linestyle=ls, shrinkA=0, shrinkB=0,
                                    mutation_scale=8))

    y0, h = 26, 11
    box(1.5, y0, 13, h, 'Field\n$z(\\mathbf{s})$\n(regular grid)', '#f7f7f7')
    box(18, y0, 19, h,
        'Empirical\nvariogram map\n$\\hat\\gamma(\\mathbf{h})$, $n(\\mathbf{h})$\n'
        'FFT, no binning')
    box(40.5, y0, 19, h,
        'Non-negative\nspectral frame\n$S(\\mathbf{k})=\\sum_i\\lambda_i'
        '\\varphi_i(\\mathbf{k})$\n$\\lambda_i \\geq 0$', fs=6.5)
    box(63, y0, 15, h,
        'Covariance\ntable\n$C=$ ifft$_2(S)/\\Delta h^2$\n(PSD by design)')
    box(81.5, y0 + 6.2, 14.5, 3.6, 'Ordinary kriging', '#e3ebf4', fs=6.4)
    box(81.5, y0 + 1.2, 14.5, 3.6, 'LOOCV', '#e3ebf4', fs=6.4)

    arrow((14.7, y0 + h / 2), (17.8, y0 + h / 2))
    arrow((37.2, y0 + h / 2), (40.3, y0 + h / 2))
    arrow((59.7, y0 + h / 2), (62.8, y0 + h / 2))
    for yy in (y0 + 3.0, y0 + 8.0):
        arrow((78.2, y0 + h / 2), (81.3, yy))

    box(16, 5.5, 58, 8.5,
        'Joint objective   $\\mathcal{L}=\\alpha\\,\\mathcal{L}_{\\mathrm{var}}'
        '+ (1-\\alpha)\\,\\mathcal{L}_{\\mathrm{loocv}}$\n'
        'nugget floor  $\\tau^2 \\geq \\delta\\,\\mathrm{Var}(z)$',
        '#fdf3ea', ec='#a3562a')
    box(78.5, 5.5, 17, 8.5, 'Adam\n(differentiable\nend to end)', '#f7f7f7')

    arrow((27.5, y0 - 0.2), (27.5, 14.2))
    ax.plot([88.7, 88.7, 66.0], [y0 - 0.2, 18.6, 18.6], color='#44546a', lw=0.9)
    arrow((66.0, 18.6), (66.0, 14.2))
    arrow((74.2, 9.7), (78.3, 9.7))
    ax.plot([95.5, 100.5, 100.5, 50.0], [9.7, 9.7, 40.5, 40.5],
            color='#a3562a', lw=0.9, ls=(0, (3, 2)))
    arrow((50.0, 40.5), (50.0, y0 + h + 0.2), ls=(0, (3, 2)), col='#a3562a')
    ax.text(77.0, 41.6, 'update $\\lambda_i$,  $\\tau^2$', fontsize=6.3,
            color='#a3562a', ha='center')
    save(fig, 'fig01_workflow.png')


# --------------------------------------------------------------------------
def workflow():
    """Main manuscript framework figure (fig:workflow): removes the nugget floor (audit B02).

    Visual version v3: three-stage grouping (input and empirical variogram / non-negative spectral modelling / kriging evaluation),
    a single accent colour highlighting this paper's contributions (spectral framework and joint objective), and end-to-end differentiable feedback.
    The joint objective uses a light warm background with black text; no circled numbers are placed on the forward chain, with order conveyed by stage titles and arrows.
    Component and arrow logic is unchanged; only layout and colour scheme differ.
    Also exports an editable SVG (svg.fonttype='none', text stays live);
    PNG filenames are unchanged, so the reproduction chain and the figure checks in verify_results.py are unaffected.
    """
    from matplotlib.patches import FancyBboxPatch
    FW = 183.0 / 25.4                 # double column 183 mm, physical SVG canvas width
    FH = 2.92
    ink, muted = '#1F2733', '#3A4655'
    neu_fc, neu_ec = '#F3F6F9', '#9AA7B4'
    acc, acc_pale = '#1B5E9E', '#E7F0F8'
    warm_fc, warm_ec = '#FBF3E7', '#D2A868'   # joint objective: light warm background, black text
    rust = '#B5562A'                  # used only for the feedback path (highlighted path)
    dash = (0, (3.5, 2.5))
    rc = dict(RC); rc['svg.fonttype'] = 'none'
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(FW, FH))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 116); ax.set_ylim(0, 47); ax.axis('off')

        def panel(x, y, w, h, fc, ec, lw=0.9, rad=1.4, z=2):
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle='round,pad=0,rounding_size=%g' % rad,
                fc=fc, ec=ec, lw=lw, zorder=z))

        def stage(x, w, label):
            panel(x, 23.5, w, 14, '#FBFCFE', '#D2DAE3', lw=0.8, rad=1.8, z=1)
            ax.text(x + 0.8, 38.9, label, ha='left', va='bottom', fontsize=7.0,
                    color=ink, fontweight='bold', zorder=4)

        def card(x, y, w, h, title, sub='', fc=neu_fc, ec=neu_ec, tc=ink,
                 fs=6.8, fss=6.1, lw=0.9):
            panel(x, y, w, h, fc, ec, lw=lw)
            if sub:
                ax.text(x + w / 2, y + h * 0.66, title, ha='center', va='center',
                        fontsize=fs, color=tc, zorder=4, linespacing=1.25)
                ax.text(x + w / 2, y + h * 0.29, sub, ha='center', va='center',
                        fontsize=fss, color=tc, zorder=4, linespacing=1.25)
            else:
                ax.text(x + w / 2, y + h / 2, title, ha='center', va='center',
                        fontsize=fs, color=tc, zorder=4, linespacing=1.25)

        def seg(p0, p1, col=muted, lw=1.3, ls='-'):
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                    color=col, lw=lw, ls=ls, zorder=5)

        def arrow(p0, p1, col=muted, lw=1.3, ls='-', ms=9):
            ax.annotate('', xy=p1, xytext=p0,
                        arrowprops=dict(arrowstyle='-|>', lw=lw, color=col,
                                        linestyle=ls, shrinkA=0, shrinkB=0,
                                        mutation_scale=ms), zorder=6)

        # Three-stage grouping
        stage(1.0, 38.0, '1  INPUT & VARIOGRAM')
        stage(40.5, 46.5, '2  SPECTRAL MODEL')
        stage(89.0, 18.0, '3  PREDICTION & LOOCV')

        # Forward chain (main path)
        card(2, 25, 12.5, 11, 'Field  $z(\\mathbf{s})$', '(regular grid)')
        card(18, 25, 20, 11, 'Empirical variogram map',
             '$\\hat\\gamma(\\mathbf{h}),\\,n(\\mathbf{h})$\nFFT, no binning')
        card(41.5, 25, 22, 11, 'Non-negative\nspectral frame',
             '$S(\\mathbf{k})=\\sum_i\\lambda_i\\varphi_i(\\mathbf{k})$\n$\\lambda_i\\geq0$',
             fc=acc_pale, ec=acc, fss=6.3)
        card(67, 25, 19, 11, 'Covariance table',
             '$C=\\mathrm{ifft}_2(S)/\\Delta h^2$\nPSD by design',
             fc=acc_pale, ec=acc, fss=6.2)
        card(90, 30.6, 16, 4.6, 'Ordinary kriging', fc='#EAF0F6', fs=6.6)
        card(90, 25, 16, 4.6, 'LOOCV', fc='#EAF0F6', fs=6.6)

        arrow((14.5, 30.5), (18, 30.5))
        arrow((38, 30.5), (41.5, 30.5))
        arrow((63.5, 30.5), (67, 30.5))
        ax.plot(86, 30.5, 'o', ms=2.6, color=muted, zorder=6)
        arrow((86, 30.5), (90, 32.9))
        arrow((86, 30.5), (90, 27.3))

        # Joint objective and optimiser
        card(18, 9, 62, 8, 'Joint objective',
             '$\\mathcal{L}=\\alpha\\,\\mathcal{L}_{\\mathrm{var}}'
             '+(1-\\alpha)\\,\\mathcal{L}_{\\mathrm{loocv}}$',
             fc=warm_fc, ec=warm_ec, tc=ink, fs=7.0, fss=6.6, lw=1.0)
        card(86, 9, 20, 8, 'Adam', 'differentiable end to end',
             fs=7.0, fss=6.0)

        # Both error terms feed into the joint objective
        arrow((28, 25), (28, 17))
        seg((98, 25), (98, 20.6))
        seg((98, 20.6), (72, 20.6))
        arrow((72, 20.6), (72, 17))
        arrow((80, 13), (86, 13))

        # End-to-end gradient backpropagation (dashed lines have this meaning only)
        seg((106, 13), (112, 13), col=rust, lw=1.2, ls=dash)
        seg((112, 13), (112, 44), col=rust, lw=1.2, ls=dash)
        seg((112, 44), (60, 44), col=rust, lw=1.2, ls=dash)
        arrow((60, 44), (60, 36.2), col=rust, lw=1.2, ls=dash, ms=8)
        ax.text(82, 44.8, '$\\partial\\mathcal{L}/\\partial\\lambda_i$',
                fontsize=6.3, color=rust, ha='center', va='bottom')

        p = os.path.join(FIGS, 'fig01_workflow.png')
        fig.savefig(p, bbox_inches='tight', pad_inches=0.02)
        svg = os.path.join(FIGS, 'fig01_workflow.svg')
        fig.savefig(svg)                       # canvas 183 mm, text live
        # matplotlib writes a DOCTYPE by default; the production SVG does not need it and the audit script rejects it,
        # so strip it in place (only the declaration header is affected; graphics and <text> are unchanged).
        with io.open(svg, encoding='utf-8') as fh:
            s = fh.read()
        s = re.sub(r'<!DOCTYPE svg PUBLIC.*?>\s*', '', s, count=1, flags=re.S)
        # matplotlib writes pt font sizes as CSS px; this SVG's viewBox units and physical pt
        # are 1:1 (width 518.74pt / viewBox 518.74), so px→pt is an equivalent transformation,
        # rendering is unchanged, and the final size audit correctly recognises pt. Math subscripts are 0.7×
        # of body text (about 4.3–4.6pt), normalised to 5pt per the journal's 5pt minimum.
        def _pt(m):
            v = float(m.group(1))
            return 'font-size: %gpt' % (max(v, 5.0))
        s = re.sub(r'font-size:\s*([\d.]+)px', _pt, s)
        with io.open(svg, 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(s)
        # The vector PDF is written only to the reproduction artefacts directory, for layout collision audits; it is not placed in the manuscript figs/,
        # and the main text still references the PNG (the manifest boundary rule also excludes outputs/stage2/figs_paper/).
        qa_pdf = os.path.join(FIG, 'fig01_workflow.pdf')
        fig.savefig(qa_pdf)                    # same canvas/font sizes as the SVG
        plt.close(fig)
        print('->', p)
        print('->', svg)


# --------------------------------------------------------------------------
def fig03_synth():
    """True spectra and true variograms of the six synthetic cases."""
    N, DH = 96, 9.48
    cases = ['S1_ellipse', 'S2_matern', 'S3_cross', 'S4_twist',
             'S5_ring', 'S6_star3']
    k = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(N, d=DH))
    KX, KY = np.meshgrid(k, k, indexing='xy')
    KM = np.hypot(KX, KY); KT = np.arctan2(KY, KX)

    h = np.arange(0, 0.5 * N) * DH
    HX, HY = np.meshgrid(h, np.zeros_like(h), indexing='xy')
    HY2, HX2 = np.meshgrid(h, np.zeros_like(h), indexing='xy')

    fig, axes = plt.subplots(2, 6, figsize=(W2, 2.9),
                             gridspec_kw={'hspace': 0.42, 'wspace': 0.30})
    for j, cn in enumerate(cases):
        cfg = {kk: v for kk, v in synth.CASES[cn].items() if kk != 'desc'}
        S = np.asarray(synth.spectrum(kmag=KM, kth=KT, **cfg))
        S = np.maximum(S, 0)
        ax = axes[0, j]
        kmax = 0.30
        ax.pcolormesh(KX, KY, S, cmap='magma', shading='auto',
                      vmin=0, vmax=np.percentile(S, 99.7))
        ax.set_xlim(-kmax, kmax); ax.set_ylim(-kmax, kmax)
        ax.set_aspect('equal'); ax.grid(False)
        ax.set_title(CASE_LB[cn], fontsize=8)
        ax.set_xticks([-0.2, 0, 0.2]); ax.set_yticks([-0.2, 0, 0.2])
        if j == 0:
            ax.set_ylabel('$k_y$ (rad km$^{-1}$)')
        else:
            ax.set_yticklabels([])
        ax.set_xlabel('$k_x$ (rad km$^{-1}$)')

        ax = axes[1, j]
        case = synth.make_case(cn, N=N, dh=DH, seed=0)
        for ang, ls in ((25.0, '-'), (115.0, '--')):
            th = np.deg2rad(ang)
            dxy = np.stack([h * np.cos(th), h * np.sin(th)], -1)
            g = np.asarray(synth.gamma_true(case, dxy))
            ax.plot(h, g, ls, color='#222', lw=1.2,
                    label='%d°' % ang if j == 0 else None)
        ax.set_xlim(0, 400); ax.set_ylim(bottom=0)
        ax.set_xlabel('$|\\mathbf{h}|$ (km)')
        ax.set_xlim(0, 400)
        if j == 0:
            ax.set_ylabel('$\\gamma(\\mathbf{h})$')
        else:
            ax.set_yticklabels([])
    axes[1, 0].legend(fontsize=6.2, loc='lower right', frameon=False)
    save(fig, 'fig03_synthetic_cases.png')


# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
def _fit_one(case_name, model_name, seed=0, max_chunks=6):
    N, DH = 96, 9.48
    case = synth.make_case(case_name, N=N, dh=DH, seed=seed)
    z = np.asarray(case['z'])
    prob = fit.Problem.from_arrays(z, DH, n_loocv=400, k_nbr=24,
                                   hmax_frac=0.5, seed=seed)
    ngrid = int(2 ** np.ceil(np.log2(1.4 * N)))
    if model_name == 'Mat1':
        m = models.MaternModel(n_comp=1, nus=(1.5,)); lr = 2e-2
    elif model_name == 'Mat2':
        m = models.MaternModel(n_comp=2, nus=(0.5, 1.5)); lr = 2e-2
    elif model_name == 'AniS22':
        m = models.SpectralModel(N=ngrid, dh=DH, window='hann', n_ang=12,
                                 s_ratio=0.22); lr = 4e-2
    elif model_name == 'AniS':
        m = models.SpectralModel(N=ngrid, dh=DH, window='hann', n_ang=12); lr = 4e-2
    else:
        raise ValueError(model_name)
    p0 = m.init_params(seed=0)
    p, h = fit.fit_until_converged(m, p0, prob, alpha=0.7, lr=lr, chunk=400,
                                   max_chunks=max_chunks, tol=2e-3, verbose=False)
    return m, p, prob, case




# The default entry points are workflow() and fig03_synth(); number 1 is an additional entry point,
# called only with explicit --only 1. Other figures are in stage2_figs_summary.py / stage2_figs_hole.py.
ALL = {1: fig01_workflow, 3: fig03_synth,
       'workflow': workflow}
DEFAULT = [3, 'workflow']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', type=str, default='')
    a = ap.parse_args()
    todo = ([int(x) if x.isdigit() else x for x in a.only.split(',')]
            if a.only else DEFAULT)
    for i in todo:
        print('[fig %s]' % i)
        ALL[i]()
