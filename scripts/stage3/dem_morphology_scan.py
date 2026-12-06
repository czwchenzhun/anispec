# -*- coding: utf-8 -*-
"""Computation conventions for the morphology metric library and window candidate pool in main-manuscript §3.5.

This corresponds to the window-selection rationale for table tab:dem_morph and the (a--h)
  window descriptions in fig:dem_morph in the manuscript.

Supporting claim
  The existing 24 DEM windows were selected by relief amplitude alone, so their internal
  morphology is similar; additional candidate windows with distinct trends were chosen to
  examine "whether the method's advantage depends on terrain directional structure".

Data sources
  Input: DEM tiles bundled with the package (the window candidate pool is bundled, so no
    rescanning is needed);
    results: outputs/stage3/_dem_morphology_scan.json and dem_morphology_sites.json.

Running
  Not run standalone; the scan result is bundled with the package.

Prerequisites and cost
  This submission-package version keeps only the metric-computation functions; the full scan
  of 145 tiles is not part of the reproduction chain.
"""
from __future__ import annotations
import os
import sys
import json
import math
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'krigax', 'src'))
from paperlib import dem
from krigax import variogram as vg

warnings.filterwarnings('ignore')
ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
OUT = os.path.join(ROOT, 'outputs', 'stage3')
os.makedirs(OUT, exist_ok=True)

N = 128
CELL = 120.0
UVS = (0.05, 0.36, 0.67)     # southwest-corner offsets of windows within a tile (degrees)
NSEC = 12
BANDS = {'near': (1.0, 8.0), 'mid': (8.0, 24.0), 'far': (24.0, 48.0)}


def full_lag_map(z):
    """Full empirical variogram, including negative lags.

    krigax.variogram.variogram_map returns only the half-map with dx>=0, dy>=0, so directional
    angles cover only [0, 90), which cannot define 12 azimuthal sectors. Here we use the full
    zero-padded FFT linear cross-correlation result, rearranged by signed (dx, dy):

        c[k] = sum_x a(x) b(x-k)   ->  take k = -h to get sum_x a(x) b(x+h)

    Thus n(h)=(ny-|dy|)(nx-|dx|), and gamma(-h)=gamma(h) can be checked bit-for-bit.
    """
    z = np.asarray(z, dtype=np.float64)
    ny, nx = z.shape
    S = (2 * ny, 2 * nx)
    one = np.ones_like(z)
    fz, fo, fz2 = (np.fft.rfft2(a, s=S) for a in (z, one, z * z))
    c1 = np.fft.irfft2(fz2 * np.conj(fo), s=S)
    c2 = np.fft.irfft2(fo * np.conj(fz2), s=S)
    c3 = np.fft.irfft2(fz * np.conj(fz), s=S)
    c4 = np.fft.irfft2(fo * np.conj(fo), s=S)
    dy = np.arange(-(ny - 1), ny)[:, None]
    dx = np.arange(-(nx - 1), nx)[None, :]
    iy, ix = (-dy) % S[0], (-dx) % S[1]
    n = c4[iy, ix]
    with np.errstate(invalid='ignore', divide='ignore'):
        g = 0.5 * (c1[iy, ix] + c2[iy, ix] - 2 * c3[iy, ix]) / np.maximum(n, 1.0)
    g = np.where(n > 0, g, np.nan)
    Y, X = np.broadcast_arrays(dy, dx)
    return g, n, Y, X


def morphology(f):
    z = np.asarray(f.z, dtype=np.float64)
    ny, nx = z.shape
    cell = float(f.cell_km)
    vz = float(np.var(z))
    relief = float(f.meta['resid_std_m'])

    gy, gx = np.gradient(z)
    slope = float(np.sqrt(np.mean(gx * gx + gy * gy)) * relief)
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    ev, evec = np.linalg.eigh(np.array([[jxx, jxy], [jxy, jyy]]))
    l1, l2 = float(ev[1]), max(float(ev[0]), 0.0)
    a_struct = (l1 - l2) / (l1 + l2 + 1e-30)
    normal = math.degrees(math.atan2(evec[1, 1], evec[0, 1])) % 180.0
    strike = (normal + 90.0) % 180.0

    gf, nf, Y, X = full_lag_map(z)
    hp = np.hypot(X, Y)
    th = np.degrees(np.arctan2(Y, X)) % 180.0
    sec = np.floor(th / (180.0 / NSEC)).astype(int) % NSEC
    hmax = 0.45 * min(ny, nx)
    ok = (hp > 0) & (hp <= hmax) & (nf > 0) & np.isfinite(gf)
    w = nf.astype(np.float64)

    curves, anis, thetas = {}, {}, {}
    for band, (lo, hi) in BANDS.items():
        vals = np.full(NSEC, np.nan)
        for k in range(NSEC):
            m = ok & (hp >= lo) & (hp < hi) & (sec == k)
            if m.sum() >= 3:
                vals[k] = np.average(gf[m], weights=w[m])
        curves[band] = [None if np.isnan(v) else float(v) for v in vals]
        good = vals[np.isfinite(vals)]
        if good.size >= 10:
            anis[band] = float((good.max() - good.min()) / max(good.mean(), 1e-12))
            thetas[band] = float((int(np.nanargmin(vals)) + 0.5) * 180.0 / NSEC)
        else:
            anis[band] = float('nan')
            thetas[band] = float('nan')

    # Harmonic structure of the directional curve: theta has a period of 180 degrees;
    # order m uses exp(-2im*theta)
    v = np.array([np.nan if x is None else x for x in curves['mid']])
    if np.isfinite(v).sum() >= 10:
        v = np.nan_to_num(v, nan=float(np.nanmean(v)))
        ang = np.deg2rad((np.arange(NSEC) + 0.5) * 180.0 / NSEC)
        c1 = abs(np.sum(v * np.exp(-2j * ang)))
        c2 = abs(np.sum(v * np.exp(-4j * ang)))
        bimodal = float(c2 / (c1 + 1e-12))
    else:
        bimodal = float('nan')

    d1, d2 = thetas.get('near', np.nan), thetas.get('far', np.nan)
    dtheta = (abs(d1 - d2) % 180.0) if np.isfinite(d1) and np.isfinite(d2) else np.nan
    dtheta = float(min(dtheta, 180.0 - dtheta)) if np.isfinite(dtheta) else float('nan')

    mshort = ok & (hp < 4.0)
    rough = float(np.average(gf[mshort], weights=w[mshort]) / vz) if mshort.sum() else np.nan
    gmax = float(np.nanmax(gf[ok]) / vz) if ok.sum() else np.nan

    return dict(relief_m=relief, slope_rms_m=slope, A_struct=float(a_struct),
                strike_deg=float(strike),
                A_var_near=anis['near'], A_var_mid=anis['mid'],
                A_var_far=anis['far'],
                theta_mid_deg=thetas['mid'], dtheta_nf_deg=dtheta,
                bimodal=bimodal, rough=rough, gamma_max_ratio=gmax,
                cell_km=cell, shape=[ny, nx],
                curves={k: v for k, v in curves.items()})


