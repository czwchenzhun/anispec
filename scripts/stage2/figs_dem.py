# -*- coding: utf-8 -*-
"""Main manuscript figures: four-window spatial interpolation maps and morphological differentiation maps.

Corresponding to fig:spatial in the manuscript (fig_spatial.png): input data for the D1 Loess Plateau window, four families of interpolation fields for sparse 64 and
    dense 25% conditioning points, with variance/RMSE annotations in the lower-left corner of each map;
  fig:dem_morph (fig17_dem_morph.png): raw elevations of eight terrain windows, inset directional variogram plots,
    and three kinds of change of AniS relative to Mat/Mats/constant predictions.

Supporting arguments
  Under sparse conditioning, field morphology and accuracy rankings do not coincide; improvements in short-range rough, weakly directional windows are limited to
    specific comparison configurations, and no causal attribution is made.

Data sources
  Input: pointwise NPZ and result JSON from outputs/stage2/spatial/; morphology maps additionally read
    outputs/stage3/dem_morphology_sites.json, dem_morphology_*.json
    and _dem_morphology_scan.json;
    Output: PNG files with the same names in outputs/stage2/figs_paper/ and manuscript/figs/.

Usage
  python scripts/stage2/figs_dem.py --only fig_spatial
  python scripts/stage2/figs_dem.py --only 17

Prerequisites and cost
  Neither function refits; both run in seconds. The default entry point generates only the main manuscript figures listed in this module header;
  numbers 13/14/18/19 are additional entry points and are not called in the default reproduction chain.
"""
import io, os, sys, json, shutil, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'krigax', 'src'))
import jax.numpy as jnp
from paperlib import dem
from krigax import models, fitting as fit, variogram as vg
from paperlib.plotting import setup_font, panel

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
W1, W2 = 3.50, 7.28

# --- Main manuscript figures ---
# Recreate the plotting environment from a clean rcParams baseline (setup_font() at the top of this module changes
# fonts/grid/dpi), ensuring the main manuscript PNGs are pixel-for-pixel identical.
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
MODELS = ('Mat', 'Mats', 'IsoS', 'AniS')
MLB = {'Mat': 'Mat', 'Mats': 'Mats(K)', 'IsoS': 'IsoS', 'AniS': 'AniS'}


def cag_save(fig, name):
    """Write only to the main manuscript figs directory."""
    p = os.path.join(FIGS, name)
    fig.savefig(p, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('->', p)


C = {'Mat1': '#4c72b0', 'Mat2': '#55a868', 'Mats': '#55a868', 'AniS': '#c44e52',
     'IsoS': '#5c5c5c', 'AniS22': '#937860', 'emp': '#888888'}
LB = {'Mat1': 'Matérn (1 structure)', 'Mat2': 'Matérn (2 structures)',
      'AniS': 'AniS (wide atoms)', 'AniS22': 'AniS (narrow)',
      'IsoS': 'IsoS (Shapiro–Botha)'}
REG_LB = {'D1_loess': 'D1\nLoess', 'D2_qilian': 'D2\nQilian',
          'D3_nemount': 'D3\nNE mts', 'D3_neast': 'D3\nNE plain',
          'D4_shills': 'D4\nS hills'}
LR = {'Mat1': 2e-2, 'Mat2': 2e-2, 'AniS': 4e-2, 'IsoS': 0.0, 'AniS22': 4e-2}


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    shutil.copy(p, os.path.join(LATEXFIG, name))
    print('->', p)


def region(s):
    for pre in ('D1_loess', 'D2_qilian', 'D3_nemount', 'D3_neast', 'D4_shills'):
        if s.startswith(pre):
            return pre
    return s


# ------------------------------------------------------------------ fig 11


# ------------------------------------------------------------------ fig 12


# ------------------------------- fig 13 / 14 / 18 / 19 (stage2 spatial)
SPATIAL_DIR = os.path.join(OUT, 'stage2', 'spatial')
SP_MODELS = ('Mat', 'Mats', 'IsoS', 'AniS')
SP_LB = {'Mat': 'Mat', 'Mats': 'Mats(K)', 'IsoS': 'IsoS', 'AniS': 'AniS'}


def _load_stage2(group):
    """Load stage-2 spatial fields: raw is the raw elevation, z is the standardised residual estimated from this group's conditioning points."""
    p = os.path.join(SPATIAL_DIR, 'stage2_%s.npz' % group)
    d = np.load(p, allow_pickle=True)
    raw = np.asarray(d['D1__raw'], dtype=float)
    z = np.asarray(d['D1__z'], dtype=float)
    mask = np.asarray(d['D1__mask'], dtype=bool)
    pred = {m: np.asarray(d['D1__%s__pred' % m], dtype=float)
            for m in SP_MODELS}
    var = {m: np.asarray(d['D1__%s__var' % m], dtype=float)
           for m in SP_MODELS}
    e = {m: np.where(mask, np.nan, pred[m] - z) for m in SP_MODELS}
    ae = {m: np.abs(e[m]) for m in SP_MODELS}
    with io.open(os.path.join(SPATIAL_DIR,
                              'stage2_spatial_%s.json' % group),
                 encoding='utf-8') as fh:
        rec = json.load(fh)
    return raw, z, mask, pred, var, e, ae, rec


def _im_panel(ax, a, title, cmap, vmin, vmax, cb_label, note=None,
              bad='white'):
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(bad)
    im = ax.imshow(a, cmap=cm, vmin=vmin, vmax=vmax, origin='upper',
                   interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)
    ax.set_title(title, fontsize=8.0, pad=3)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6.0)
    cb.set_label(cb_label, fontsize=6.4)
    cb.outline.set_linewidth(0.4)
    if note:
        ax.text(0.03, 0.03, note, transform=ax.transAxes, fontsize=6.4,
                va='bottom', ha='left',
                bbox=dict(fc='white', ec='none', alpha=0.78, pad=1.2))
    return im


def _sp_labels(group):
    _, _, _, _, _, _, _, rec = _load_stage2(group)
    k = int(rec['metrics']['Mats']['K'])
    lb = dict(SP_LB)
    lb['Mats'] = 'Mats (K=%d)' % k
    return lb


def _krige_grid(group, fname):
    """Four columns of spatial results: interpolation field / kriging variance / estimation error.

    Interpolation fields share the [-2.8, 2.8] colour scale; variance and error colour scales are shared within a single figure,
    but error colour scales are not shared between the two groups. Errors at conditioning points are set to NaN and left blank, and excluded from RMSE,
    while variance remains defined at conditioning points.
    """
    raw, z, mask, pred, var, e, ae, rec = _load_stage2(group)
    lb = _sp_labels(group)
    vmax_var = float(np.nanpercentile(
        np.concatenate([var[m][~mask].ravel() for m in SP_MODELS]), 99.5))
    emax = float(np.nanpercentile(
        np.concatenate([np.abs(e[m][~mask]).ravel() for m in SP_MODELS]),
        99.5))
    emax = max(1.0, round(emax, 1))
    fig, axes = plt.subplots(3, 4, figsize=(W2 + 2.0, 6.9))
    for j, m in enumerate(SP_MODELS):
        _im_panel(axes[0, j], pred[m],
                  '(%s) Kriged: %s' % ('abcd'[j], lb[m]),
                  'RdBu_r', -2.8, 2.8, 'Standardised')
        v = var[m]
        _im_panel(axes[1, j], v,
                  '(%s) Variance: %s' % ('efgh'[j], lb[m]),
                  'viridis', 0.0, vmax_var, r'$\sigma_K^2$',
                  note=r'mean $\sigma_K^2$=%.3f' % np.mean(v[~mask]))
        _im_panel(axes[2, j], e[m],
                  '(%s) Error: %s' % ('ijkl'[j], lb[m]),
                  'RdBu_r', -emax, emax, r'$\hat z - z$',
                  note='RMSE=%.3f' % np.sqrt(np.nanmean(e[m] ** 2)))
    fig.tight_layout(pad=0.45, h_pad=0.65, w_pad=0.7)
    save(fig, fname)


def fig13_dem_krige():
    """Dense group (25%, 4000 conditioning points in total): four columns of interpolation field / variance / error"""
    _krige_grid('dense', 'fig13_dem_krige.png')


def fig14_dem_error():
    """Estimation errors and absolute-error differences for the dense group: four models with pure WLS; a positive difference indicates AniS is more accurate."""
    raw, z, mask, pred, var, e, ae, rec = _load_stage2('dense')
    lb = _sp_labels('dense')
    emax = float(np.nanpercentile(
        np.concatenate([np.abs(e[m][~mask]).ravel()
                        for m in ('Mat', 'Mats', 'AniS')]), 99.0))
    emax = max(1.0, round(emax, 1))
    diffs = [('Mat', 'AniS'), ('Mats', 'AniS'), ('IsoS', 'AniS')]
    dmax = float(np.nanpercentile(
        np.concatenate([np.abs((ae[a] - ae[b])[~mask])
                        for a, b in diffs]), 98.0))
    dmax = max(0.2, min(0.8, round(dmax, 2)))

    fig, axes = plt.subplots(2, 3, figsize=(W2 * 0.82, 3.10))
    for j, m in enumerate(('Mat', 'Mats', 'AniS')):
        _im_panel(axes[0, j], e[m],
                  '(%s) Error: %s' % ('abc'[j], lb[m]),
                  'RdBu_r', -emax, emax, r'$\hat z - z$',
                  note='RMSE=%.3f' % np.sqrt(np.nanmean(e[m] ** 2)))
    for j, (ax, (a, b)) in enumerate(zip(axes[1], diffs)):
        raw_d = ae[a] - ae[b]
        pos = float(np.mean(raw_d[~mask] > 0))
        d = np.where(mask, np.nan, raw_d)
        _im_panel(ax, d,
                  '(%s) $|e_{%s}|-|e_{S}|$' % ('def'[j], a),
                  'RdBu_r', -dmax, dmax, r'$\Delta|e|$',
                  note='>0: AniS better %.0f%%' % (100 * pos))
    fig.tight_layout(pad=0.45, h_pad=0.75, w_pad=1.0)
    save(fig, 'fig14_dem_error.png')


def fig18_sparse_krige():
    """Sparse group (64 conditioning points, a subset of the dense group): four columns of interpolation field / variance / error."""
    _krige_grid('sparse', 'fig18_sparse_krige.png')


def fig19_map_inputs():
    """(a) Raw elevation / (b) sparse 64 points overlaid on this group's true residual field
    / (c) dense 4000 points overlaid on this group's true residual field.

    The two groups' raw elevations are bit-for-bit identical; z is estimated only from each group's conditioning points for the quadratic trend and standardisation coefficient,
    so (b) and (c) are two different standardised residual fields; the sparse point set is a subset of the dense point set.
    """
    raw_s, z_s, mask_s = _load_stage2('sparse')[:3]
    raw_d, z_d, mask_d = _load_stage2('dense')[:3]
    assert np.array_equal(raw_s, raw_d), 'The two groups of raw elevations must be bit-for-bit identical'
    assert np.all(mask_s <= mask_d), 'The sparse 64 points must be a subset of the dense conditioning set'

    zr = np.nanpercentile(raw_d, [2, 98])
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.65))
    _im_panel(axes[0], raw_d, '(a) Raw elevation', 'terrain',
              zr[0], zr[1], 'Elevation (m)',
              note=r'$125\times128$ cells, 126 m')
    _im_panel(axes[1], z_s, '(b) Residual + sparse samples', 'RdBu_r',
              -2.8, 2.8, 'Standardised', note='n=%d' % mask_s.sum())
    ti, tj = np.where(mask_s)
    axes[1].scatter(tj, ti, s=10.0, c='white', marker='o', alpha=0.95,
                    edgecolors='black', linewidths=0.45)
    _im_panel(axes[2], z_d, '(c) Residual + dense samples', 'RdBu_r',
              -2.8, 2.8, 'Standardised', note='n=%d (25%%)' % mask_d.sum())
    ti, tj = np.where(mask_d)
    axes[2].scatter(tj, ti, s=1.1, c='white', marker='.', alpha=0.75,
                    edgecolors='none', linewidths=0)
    fig.tight_layout(pad=0.45, w_pad=1.0)
    save(fig, 'fig19_map_inputs.png')


# ---------------------------------------------------------------- CAG fig:spatial
def _cag_load(group):
    """Load spatial-field arrays: raw/z/mask/pred/rec."""
    d = np.load(os.path.join(SPATIAL_DIR, 'stage2_%s.npz' % group),
                allow_pickle=True)
    raw = np.asarray(d['D1__raw'], dtype=float)
    z = np.asarray(d['D1__z'], dtype=float)
    mask = np.asarray(d['D1__mask'], dtype=bool)
    pred = {m: np.asarray(d['D1__%s__pred' % m], dtype=float)
            for m in MODELS}
    with io.open(os.path.join(SPATIAL_DIR,
                              'stage2_spatial_%s.json' % group),
                 encoding='utf-8') as fh:
        rec = json.load(fh)
    return raw, z, mask, pred, rec


def _cag_metrics(rec, m):
    return (float(rec['metrics'][m]['krig_var_mean']),
            float(rec['metrics'][m]['rmse']))


def _cag_panel(ax, a, title, cmap, vmin, vmax, cb_label, note=None):
    """Panel without set_bad (affects pixel rendering)."""
    cm = plt.get_cmap(cmap).copy()
    im = ax.imshow(a, cmap=cm, vmin=vmin, vmax=vmax, origin='upper',
                   interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(title, fontsize=8.0, pad=3)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6.0)
    cb.set_label(cb_label, fontsize=6.4)
    cb.outline.set_linewidth(0.4)
    if note:
        ax.text(0.03, 0.03, note, transform=ax.transAxes, fontsize=6.4,
                va='bottom', ha='left',
                bbox=dict(fc='white', ec='none', alpha=0.78, pad=1.2))
    return im


def _cag_metric_note(rec, m):
    """Lower-left corner annotation of result panels: mean kriging variance and interpolation RMSE."""
    vm, rm = _cag_metrics(rec, m)
    return (r'mean $\sigma_K^2$ %.3f' % vm) + '\n' + (r'RMSE %.3f' % rm)


def fig_spatial():
    """Main manuscript Figure 3 (fig:spatial): sparse/dense conditioning points combined into one figure.

    Top row: input data; middle row: the four families for the sparse group; bottom row: the four families for the dense group; lower-left corners of result panels annotate
    mean(sigma_K^2) and RMSE. The three rows are tightly spaced, the first row is enlarged, and rows 2/3 use wspace=0.48
    to keep colorbar text complete. Merged as-is from cag_redraw_figs.combined().
    """
    with plt.rc_context(RC):
        raw_s, z_s, mask_s, pred_s, rec_s = _cag_load('sparse')
        raw_d, z_d, mask_d, pred_d, rec_d = _cag_load('dense')
        assert np.array_equal(raw_s, raw_d)
        assert np.all(mask_s <= mask_d)

        fig = plt.figure(figsize=(W2 + 2.6, 7.0))
        gs = GridSpec(3, 12, height_ratios=[1.18, 1.0, 1.0],
                      hspace=0.30, wspace=0.48)

        zr = np.nanpercentile(raw_d, [2, 98])
        axs = [fig.add_subplot(gs[0, i * 4:(i + 1) * 4]) for i in range(3)]
        _cag_panel(axs[0], raw_d, '(a) Raw elevation', 'terrain', zr[0], zr[1],
                   'Elevation (m)', note=r'$125\times128$ cells, 126 m')
        _cag_panel(axs[1], z_s, '(b) Residual + sparse samples', 'RdBu_r',
                   -2.8, 2.8, 'Standardised', note='n=%d' % mask_s.sum())
        ti, tj = np.where(mask_s)
        axs[1].scatter(tj, ti, s=10.0, c='white', marker='o', alpha=0.95,
                       edgecolors='black', linewidths=0.45)
        _cag_panel(axs[2], z_d, '(c) Residual + dense samples', 'RdBu_r',
                   -2.8, 2.8, 'Standardised', note='n=%d (25%%)' % mask_d.sum())
        ti, tj = np.where(mask_d)
        axs[2].scatter(tj, ti, s=1.1, c='white', marker='.', alpha=0.75)

        ks = int(rec_s['metrics']['Mats']['K'])
        kd = int(rec_d['metrics']['Mats']['K'])
        for j, m in enumerate(MODELS):
            ax = fig.add_subplot(gs[1, j * 3:(j + 1) * 3])
            lab = 'Mats(K=%d)' % ks if m == 'Mats' else MLB[m]
            _cag_panel(ax, pred_s[m], '(%s) Sparse: %s' % ('defg'[j], lab),
                       'RdBu_r', -2.8, 2.8, 'Standardised',
                       note=_cag_metric_note(rec_s, m))
        for j, m in enumerate(MODELS):
            ax = fig.add_subplot(gs[2, j * 3:(j + 1) * 3])
            lab = 'Mats(K=%d)' % kd if m == 'Mats' else MLB[m]
            _cag_panel(ax, pred_d[m], '(%s) Dense: %s' % ('hijk'[j], lab),
                       'RdBu_r', -2.8, 2.8, 'Standardised',
                       note=_cag_metric_note(rec_d, m))
        cag_save(fig, 'fig_spatial.png')

















MORPH_SITES = 'dem_morphology_sites'
MORPH_TAG = 'dem_morphology_windows'
MORPH_ANIS_TAG = 'dem_morphology_windows_anis_wls'
MORPH_SPEC_CALIB = 'wls_adam'
MORPH_MATS_TAG = 'dem_morphology_mats_wls'


def fig17_dem_morph():
    """Morphological differentiation windows: 8 raw elevation maps + directional variogram insets + two-metric scatter plots

    In the upper two rows, each cell embeds at its lower right the normalised variogram curve over 12 azimuthal sectors in the mid-lag band (the closer
    to a horizontal line, the weaker the directional anisotropy); the bottom row shows, in order, the paired improvement of the spectrum calibrated by conventional WLS over Mat,
    the paired improvement over Mats, and the absolute improvement over the constant-mean prediction.
    """
    with open(os.path.join(OUT, 'stage3', MORPH_SITES + '.json'), encoding='utf-8') as fh:
        sites = json.load(fh)
    with open(os.path.join(OUT, 'stage3', '_dem_morphology_scan.json'),
              encoding='utf-8') as fh:
        scan = {r['site']: r for r in json.load(fh)}

    # The main manuscript tab:dem_morph has switched to the 64-point sparse protocol; the comparison panels read the sparse
    # entry of the same-density result, ensuring figure and table are cell-by-cell consistent.
    density_file = os.path.join(OUT, 'stage3',
                                'dem_morphology_density.json')
    if not os.path.exists(density_file):
        raise SystemExit('Missing morphology-section density result: %s' % density_file)
    with open(density_file, encoding='utf-8') as fh:
        density_rows = [r for r in json.load(fh)
                        if r.get('group') == 'sparse' and 'model' in r]
    dens = {(r['case'], r['model']): r for r in density_rows}

    fig = plt.figure(figsize=(11.5, 8.8))
    gs = fig.add_gridspec(3, 12, height_ratios=[1.0, 1.0, 0.92],
                          hspace=0.34, wspace=0.22)
    # Set horizontal spacing separately for the bottom row: slightly wider than the upper two rows, but without leaving excessive blank space.
    gs_bottom = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[2, :],
                                        wspace=0.30)
    cc = {'\u65b9\u5411\u660e\u663e': '#4c72b0', '\u65b9\u5411\u5f31': '#c44e52'}
    for k, s in enumerate(sites):
        ax = fig.add_subplot(gs[k // 4, (k % 4) * 3:((k % 4) + 1) * 3])
        f = dem.dem_field(s['lon0'], s['lat0'], cell_m=120.0, n=128,
                          detrend='quadratic')
        zr = np.asarray(f.z_raw)
        ax.imshow(zr, cmap='gray', origin='upper', aspect='equal')
        # The eight tiles have differing numbers of rows (119--141); force a square frame so the two rows of subplots align at equal size.
        ax.set_box_aspect(1)
        ax.contour(zr, levels=9, colors='#e69f00', linewidths=0.35, alpha=0.65)
        th = np.deg2rad(s['theta_mid_deg'])
        cy, cx = zr.shape[0] / 2, zr.shape[1] / 2
        L = 0.34 * min(zr.shape)
        ax.plot([cx - L * np.cos(th), cx + L * np.cos(th)],
                [cy - L * np.sin(th), cy + L * np.sin(th)],
                color=cc[s['group']], lw=1.6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(cc[s['group']])
            sp.set_linewidth(1.4)
        ax.set_title('(%s) %s\n$A$=%.2f, relief=%.0f m'
                     % (chr(97 + k), s['label_en'], s['A_var_mid'],
                        s['relief_m']), fontsize=8.2, pad=4)

        # Inset directional variogram curves: normalised by their own mean, preserving amplitude differences
        v = np.array([x if x is not None else np.nan
                      for x in scan[s['site']]['curves']['mid']], dtype=float)
        v = v / np.nanmean(v)
        ins = ax.inset_axes([0.02, 0.02, 0.38, 0.30])
        ang = np.r_[np.arange(12) * 15.0 + 7.5, 187.5]
        ins.plot(ang, np.r_[v, v[0]], color=cc[s['group']], lw=1.1)
        ins.axhline(1.0, color='#888888', lw=0.6, ls=':')
        ins.set_xlim(0, 180)
        ins.set_ylim(0.55, 1.55)
        ins.set_xticks([])
        ins.set_yticks([])
        ins.patch.set_alpha(0.82)
        ins.grid(False)

    pair_mat, pair_mats, absimp, aa = [], [], [], []
    for s in sites:
        c = s['name']
        sp = dens[(c, 'AniS')]['rmse_eval']
        cs = dens[(c, 'AniS')]['rmse_const']
        m = dens[(c, 'Mat')]['rmse_eval']
        ms = dens[(c, 'Mats')]['rmse_eval']
        pair_mat.append(100 * (sp - m) / m)
        pair_mats.append(100 * (sp - ms) / ms)
        absimp.append(100 * (sp - cs) / cs)
        aa.append(s['A_var_mid'])
    aa = np.asarray(aa)
    for j, (vals, ylab, ttl) in enumerate([
            (pair_mat, 'Paired change (%)',
             '(i) Spectral vs Mat, paired'),
            (pair_mats, 'Paired change (%)',
             '(j) Spectral vs Mats, paired'),
            (absimp, 'vs const (%)',
             '(k) Spectral, absolute accuracy')]):
        ax = fig.add_subplot(gs_bottom[j])
        vals = np.asarray(vals)
        for g, mk in (('\u65b9\u5411\u660e\u663e', 'o'), ('\u65b9\u5411\u5f31', 's')):
            m = np.array([s['group'] == g for s in sites])
            ax.scatter(aa[m], vals[m], c=cc[g], marker=mk, s=30,
                       edgecolors='white', linewidths=0.6,
                       label='directional' if g == '\u65b9\u5411\u660e\u663e' else 'weak',
                       zorder=3)
        if j in (0, 1):
            # M2/M5 overlap at the right end; stagger the labels panel by panel; other points use the default offset.
            offsets = {(0, 1): (4, 4), (0, 4): (-15, -10),
                       (1, 4): (4, 4), (1, 1): (4, -10)}
            for i, s in enumerate(sites):
                ax.annotate('M%d' % (i + 1), (aa[i], vals[i]),
                            xytext=offsets.get((j, i), (3, 3)),
                            textcoords='offset points', fontsize=6.0,
                            bbox=dict(facecolor='white', edgecolor='none',
                                      alpha=0.55, pad=0.1))
        ax.axhline(0, color='#444444', lw=0.9, ls='--')
        ax.set_xlim(-0.02, 1.20)
        ax.margins(y=0.20)
        ax.set_xlabel('Directional anisotropy $A$ (mid lags)')
        ax.set_title(ttl, fontsize=8.6)
        ax.set_ylabel(ylab, labelpad=2)
        if j == 2:
            # Move the right panel's y-axis to the right side to avoid crowding with the middle panel's y-axis label
            ax.yaxis.set_label_position('right')
            ax.yaxis.tick_right()
        try:
            from scipy.stats import spearmanr
            rho, pv = spearmanr(aa, vals)
            # Place the rank correlation and its two-sided p value in the upper left with a white background, avoiding the dense M-point annotations in the upper right.
            ax.text(0.03, 0.94, r'$\rho$=%+.2f, $p$=%.3f' % (rho, pv),
                    transform=ax.transAxes, ha='left', va='top',
                    fontsize=7.0,
                    bbox=dict(facecolor='white', edgecolor='none',
                              alpha=0.78, pad=0.6))
        except Exception:
            pass
    # Place all legends in the gap between the second and third rows: on the left, the blue/red line frames and azimuth lines,
    # on the right, the bottom-row scatter markers; no longer occupying space inside the (j) panel.
    line_handles = [
        Line2D([0], [0], color=cc['\u65b9\u5411\u660e\u663e'], lw=1.6,
               label='directional line'),
        Line2D([0], [0], color=cc['\u65b9\u5411\u5f31'], lw=1.6,
               label='weak line')]
    point_handles = [
        Line2D([0], [0], marker='o', linestyle='none',
               markerfacecolor=cc['\u65b9\u5411\u660e\u663e'], markeredgecolor='white',
               markersize=4.5, label='directional point'),
        Line2D([0], [0], marker='s', linestyle='none',
               markerfacecolor=cc['\u65b9\u5411\u5f31'], markeredgecolor='white',
               markersize=4.5, label='weak point')]
    fig.legend(handles=line_handles, loc='upper center',
               bbox_to_anchor=(0.42, 0.375), ncol=2, frameon=False,
               fontsize=7.0, handlelength=2.0, columnspacing=1.0,
               handletextpad=0.5)
    fig.legend(handles=point_handles, loc='upper center',
               bbox_to_anchor=(0.58, 0.375), ncol=2, frameon=False,
               fontsize=7.0, handlelength=1.2, columnspacing=1.0,
               handletextpad=0.5)
    save(fig, 'fig17_dem_morph.png')  # also write to manuscript/figs/


# Figures delivered by this module: fig:dem_morph and fig:spatial. Numbers 13/14/18/19 are additional entry points,
# called only with explicit --only; stage2_figs_summary.py handles the remaining figures.
ALL = {13: fig13_dem_krige, 14: fig14_dem_error,
       17: fig17_dem_morph,
       18: fig18_sparse_krige, 19: fig19_map_inputs,
       'fig_spatial': fig_spatial}
DEFAULT = [17, 'fig_spatial']

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', type=str, default='')
    a = ap.parse_args()
    keys = ([int(x) if x.isdigit() else x for x in a.only.split(',')]
            if a.only else DEFAULT)
    for k in keys:
        print('fig%s ...' % k)
        ALL[k]()
