# -*- coding: utf-8 -*-
"""Window inventory and rebuild tools for the bundled minimal DEM data set.

The paper uses several 128x128 (or resolution-scan) windows of the Copernicus
DEM GLO-30. This module lists **all** native pixel blocks read by any paper
experiment or figure and can rebuild `dem_native_windows.npz` bit-exactly from
the public tiles. `paperlib/dem.py::read_native` retrieves these blocks by key;
projection, aggregation, resampling, detrending and standardisation are then
performed by the original code.

Usage (from the root of the submission package):

    python data/build_native_from_tiles.py --tile-dir /path/to/GLO30/tiles
    python data/build_native_from_tiles.py --verify

`--verify` only checks the shape, finiteness and manifest consistency of the
bundled npz; no tiles are needed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUNDLE = os.path.join(HERE, 'dem_native_windows.npz')
MANIFEST = os.path.join(HERE, 'dem_windows_manifest.json')

DEG_PER_PIX = 1.0 / 3600.0
KM_PER_DEG_LAT = 110.574
TILE_NAME = re.compile(r'_N(\d+)_00_E(\d+)_00_')

# ---------------------------------------------------------------------------
# Window sources (coordinates in degrees; cell size in metres)
#   A = paperlib/dem.py::WINDOWS, the 24 windows of main-text tab:dem
#   B = outputs/dem_morphology_sites.json, the 8 windows of main-text tab:dem_morph / Fig. 17
#   C = C_EARLY, the 8 windows of the supplement's smoothness scan and low-SNR boundary (coordinates embedded in the package)
#   D = D_RESOLUTION, extra cell-size levels (sites already in C; coordinates embedded in the package)
# ---------------------------------------------------------------------------
A_WINDOWS = [
    ('D1_loess_w0', 108.00, 35.00), ('D1_loess_w1', 108.35, 35.00),
    ('D1_loess_w2', 108.70, 35.00), ('D1_loess_w3', 108.00, 35.35),
    ('D1_loess_w4', 108.35, 35.35), ('D1_loess_w5', 108.70, 35.35),
    ('D2_qilian_w6', 97.00, 38.50), ('D2_qilian_w7', 97.35, 38.50),
    ('D2_qilian_w8', 97.70, 38.50), ('D2_qilian_w9', 97.00, 38.85),
    ('D2_qilian_w10', 97.35, 38.85), ('D2_qilian_w11', 97.70, 38.85),
    ('D3_nemount_w12', 126.00, 43.00), ('D3_nemount_w13', 126.35, 43.00),
    ('D3_nemount_w14', 126.35, 43.35), ('D3_nemount_w15', 126.70, 43.35),
    ('D3_nemount_w16', 126.35, 43.70), ('D3_nemount_w17', 126.70, 43.70),
    ('D4_shills_w18', 113.50, 25.00), ('D4_shills_w19', 113.85, 25.00),
    ('D4_shills_w20', 114.20, 25.00), ('D4_shills_w21', 113.50, 25.35),
    ('D4_shills_w22', 113.85, 25.35), ('D4_shills_w23', 114.20, 25.35),
]

B_MORPH = [
    ('M1_ridge', 100.050, 38.360), ('M2_stripe', 109.050, 34.050),
    ('M3_rotate', 116.050, 31.050), ('M4_grid', 110.050, 36.360),
    ('M5_hole', 114.050, 26.050), ('M6_isohill', 117.050, 24.360),
    ('M7_gully', 110.360, 37.670), ('M8_plain', 100.670, 40.360),
]

C_EARLY = [
    ('D1_loess_a', 109.20, 35.60), ('D1_loess_b', 108.30, 36.60),
    ('D1_loess_c', 110.30, 37.20), ('D2_qilian_b', 98.50, 39.40),
    ('D3_neast_a', 125.40, 44.30), ('D3_neast_b', 126.60, 45.50),
    ('D4_shills_a', 114.30, 25.40), ('D4_shills_b', 115.50, 26.60),
]

D_RESOLUTION = [
    ('D1_loess_b', 108.30, 36.60, 240, 64),
    ('D1_loess_b', 108.30, 36.60, 480, 32),
    ('D1_loess_b', 108.30, 36.60, 60, 256),
    ('D4_shills_a', 114.30, 25.40, 240, 64),
    ('D4_shills_a', 114.30, 25.40, 480, 32),
    ('D4_shills_a', 114.30, 25.40, 60, 256),
]


def specs():
    """[(name, lon0, lat0, cell_m, n, source)], covering every DEM read in the paper."""
    out = []
    for name, lo, la in A_WINDOWS:
        out.append((name, lo, la, 120.0, 128, 'A:24-windows'))
    for name, lo, la in B_MORPH:
        out.append((name, lo, la, 120.0, 128, 'B:morphology'))
    for name, lo, la in C_EARLY:
        out.append((name, lo, la, 120.0, 128, 'C:early-sites'))
    for name, lo, la, cell, n in D_RESOLUTION:
        out.append((name, lo, la, float(cell), n, 'D:resolution'))
    return out


def native_geometry(lon0, lat0, cell_m, n):
    """Reproduce the bx/by computation of paperlib/dem.py::dem_field; returns (dlon,dlat,ncol,nrow)."""
    lat_c = lat0 + 0.5 * n * cell_m / 111320.0
    dx_m = 111320.0 * math.cos(math.radians(lat_c)) * DEG_PER_PIX
    dy_m = KM_PER_DEG_LAT * 1000.0 * DEG_PER_PIX
    bx = max(1, int(round(cell_m / dx_m)))
    by = max(1, int(round(cell_m / dy_m)))
    dlon = n * bx * DEG_PER_PIX
    dlat = n * by * DEG_PER_PIX
    ncol = int(round(dlon / DEG_PER_PIX))
    nrow = int(round(dlat / DEG_PER_PIX))
    return dlon, dlat, ncol, nrow, bx, by


def key_for(lon0, lat0, dlon, dlat):
    """Key format identical to paperlib/dem.py::native_key."""
    ncol = int(round(dlon / DEG_PER_PIX))
    nrow = int(round(dlat / DEG_PER_PIX))
    return '%.6f_%.6f_%d_%d' % (lon0, lat0, ncol, nrow)


def tile_list(lon0, lat0, dlon, dlat):
    L0, L1 = int(math.floor(lat0)), int(math.floor(lat0 + dlat - 1e-9))
    E0, E1 = int(math.floor(lon0)), int(math.floor(lon0 + dlon - 1e-9))
    return [(L, E) for L in range(L0, L1 + 1) for E in range(E0, E1 + 1)]


def read_native_from_tiles(tile_dir, lon0, lat0, dlon, dlat):
    """Bit-exactly reproduce the tile-mosaic logic of paperlib/dem.py::read_native
    from the author's environment.

    Row 0 is north; tile (L,E) covers lon [E,E+1], lat [L,L+1].
    """
    import tifffile
    idx = {}
    for p in sorted(os.listdir(tile_dir)):
        m = TILE_NAME.search(p)
        if m and p.lower().endswith('.tif'):
            idx[(int(m.group(1)), int(m.group(2)))] = os.path.join(tile_dir, p)
    ncol = int(round(dlon / DEG_PER_PIX))
    nrow = int(round(dlat / DEG_PER_PIX))
    out = np.full((nrow, ncol), np.nan, dtype=np.float32)
    for L, E in tile_list(lon0, lat0, dlon, dlat):
        p = idx.get((L, E))
        if p is None:
            raise KeyError('missing tile N%02d E%03d' % (L, E))
        lon_l, lon_r = max(lon0, E), min(lon0 + dlon, E + 1)
        lat_b, lat_t = max(lat0, L), min(lat0 + dlat, L + 1)
        c0 = int(round((lon_l - E) / DEG_PER_PIX))
        c1 = int(round((lon_r - E) / DEG_PER_PIX))
        r_top = int(round((L + 1 - lat_t) / DEG_PER_PIX))
        r_bot = int(round((L + 1 - lat_b) / DEG_PER_PIX))
        a = tifffile.imread(p)
        sub = a[r_top:r_bot, c0:c1]
        o_r0 = int(round((lat0 + dlat - lat_t) / DEG_PER_PIX))
        o_c0 = int(round((lon_l - lon0) / DEG_PER_PIX))
        out[o_r0:o_r0 + sub.shape[0], o_c0:o_c0 + sub.shape[1]] = sub
        del a
    if np.isnan(out).any():
        raise ValueError('missing pixels inside window: %d' % int(np.isnan(out).sum()))
    if out.min() < -500.0:
        raise ValueError('suspected nodata inside window (min=%.1f)' % out.min())
    return out


def build(tile_dir, out_path=BUNDLE, manifest_path=MANIFEST):
    arrays, recs = {}, []
    for name, lo, la, cell, n, src in specs():
        dlon, dlat, ncol, nrow, bx, by = native_geometry(lo, la, cell, n)
        k = key_for(lo, la, dlon, dlat)
        if k in arrays:
            rec = [r for r in recs if r['key'] == k][0]
            rec['also_used_by'].append('%s (%s, cell=%g, n=%d)' % (name, src, cell, n))
            continue
        a = read_native_from_tiles(tile_dir, lo, la, dlon, dlat)
        arrays[k] = a
        recs.append(dict(
            key=k, name=name, source=src, lon0=lo, lat0=la,
            cell_m=cell, n=n, bx=bx, by=by,
            dlon_deg=dlon, dlat_deg=dlat, shape=[nrow, ncol],
            tiles=['N%02d_E%03d' % t for t in tile_list(lo, la, dlon, dlat)],
            sha256=hashlib.sha256(a.tobytes()).hexdigest(),
            elev_min_m=float(a.min()), elev_max_m=float(a.max()),
            elev_mean_m=float(a.mean()), also_used_by=[]))
    np.savez_compressed(out_path, **arrays)
    doc = dict(
        product='Copernicus DEM GLO-30 (Copernicus DSM COG 10)',
        citation='European Space Agency, 2020; DOI 10.5270/ESA-c5d3d65',
        note=('Each array is the native pixel block returned by read_native '
              '(row 0 is north, float32 metres), without projection, '
              'aggregation or detrending; further processing is done by '
              'paperlib/dem.py::dem_field.'),
        key_format='%.6f_%.6f_<ncol>_<nrow> (lon0, lat0, dlon, dlat)',
        n_arrays=len(arrays), n_specs=len(specs()), windows=recs)
    with open(manifest_path, 'w', encoding='utf-8') as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    return doc


def verify(out_path=BUNDLE, manifest_path=MANIFEST):
    with open(manifest_path, encoding='utf-8') as fh:
        doc = json.load(fh)
    missing, bad = [], []
    with np.load(out_path, allow_pickle=False) as z:
        keys = set(z.files)
        for r in doc['windows']:
            k = r['key']
            if k not in keys:
                missing.append(k)
                continue
            a = np.asarray(z[k])
            if list(a.shape) != r['shape'] or not np.isfinite(a).all():
                bad.append('%s shape/finite' % k)
                continue
            if hashlib.sha256(a.astype(np.float32).tobytes()).hexdigest() != r['sha256']:
                bad.append('%s sha256' % k)
    extra = sorted(keys - {r['key'] for r in doc['windows']})
    return dict(n_arrays=len(keys), n_manifest=len(doc['windows']),
                missing=missing, bad=bad, extra=extra,
                ok=(not missing and not bad and not extra))
