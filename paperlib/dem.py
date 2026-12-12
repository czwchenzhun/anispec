# -*- coding: utf-8 -*-
"""Read Copernicus DEM GLO-30 tiles -> fields compatible with paperlib.data.Field

Tile conventions (confirmed with adjacent-tile boundary continuity checks):
  * A file named Copernicus_DSM_COG_10_N{lat}_00_E{lon}_00_DEM.tif covers
    lat ~ lat+1, lon ~ lon+1 (EPSG:4326).
  * 3600 x 3600 float32, cell-center registration, pixel scale 1/3600 deg.
  * **Row 0 is the north** (ModelTiepoint gives the upper-left corner as
    (lon, lat+1)); the measured mean difference between row 0 of N35 and the
    last row of N36 is 6.8 m (same order as neighboring rows), whereas the
    reverse is 542 m (cross-map difference scale).
  * Inland tiles have no missing values; nan / outlier checks are still applied.

Local equidistant projection (same convention as paperlib.data; error < 0.5%
for windows <= 15 km):
  dx_m = 111320 * cos(lat_c) / 3600   (east-west native grid spacing)
  dy_m = 110574 / 3600 = 30.71 m      (north-south native grid spacing, independent of latitude)

Because dx_m < dy_m (especially at low latitudes), the native grid is "flat".
To obtain a physically isotropic square grid, we follow the same approach as
data.build_field: first perform integer block aggregation to the target
resolution, then linearly resample along y to the x-direction spacing
s = bx * dx_m.

Submission-package version: the **native pixel blocks** for the windows used in
the paper are distributed in `data/dem_native_windows.npz`. `read_native`
retrieves them by exact key first, bit-for-bit identical to reading from the
public GLO-30 tiles. Setting the environment variable `PAPERLIB_USE_TILES=1`
forces reading the full tiles under the Chinese-named directory returned by
`tile_dir()`; `data/build_native_from_tiles.py` can rebuild and verify the
dataset.
"""
from __future__ import annotations
import os
import re
import glob
import numpy as np

KM_PER_DEG_LAT = 110.574
DEG_PER_PIX = 1.0 / 3600.0


def tile_dir():
    override = os.environ.get('PAPERLIB_TILE_DIR')
    if override:
        return override
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Optional local directory for public GLO-30 .tif tiles; override with
    # PAPERLIB_TILE_DIR. By default the bundled NPZ is used instead.
    return os.path.join(here, 'data', 'DEM_tiles')


_NAME = re.compile(r'_N(\d+)_00_E(\d+)_00_')

BUNDLED_NATIVE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data', 'dem_native_windows.npz')


def native_key(lon0, lat0, dlon, dlat):
    """Key name in the bundled minimal dataset (same format as data/dem_bundle.py)."""
    ncol = int(round(dlon / DEG_PER_PIX))
    nrow = int(round(dlat / DEG_PER_PIX))
    return '%.6f_%.6f_%d_%d' % (lon0, lat0, ncol, nrow)


def tile_index():
    """{(lat0, lon0): path}"""
    idx = {}
    for p in sorted(glob.glob(os.path.join(tile_dir(), '*.tif'))):
        m = _NAME.search(os.path.basename(p))
        if m:
            idx[(int(m.group(1)), int(m.group(2)))] = p
    return idx


def read_native(lon0, lat0, dlon, dlat):
    """Read the geographic window [lon0, lon0+dlon] x [lat0, lat0+dlat] (degrees).

    Return a native pixel array with rows from north to south (row 0 =
    lat0+dlat). Tiles can be stitched together.
    """
    import tifffile
    idx = tile_index()
    ncol = int(round(dlon / DEG_PER_PIX))
    nrow = int(round(dlat / DEG_PER_PIX))

    if os.path.exists(BUNDLED_NATIVE) and os.environ.get('PAPERLIB_USE_TILES') != '1':
        with np.load(BUNDLED_NATIVE, allow_pickle=False) as z:
            k = native_key(lon0, lat0, dlon, dlat)
            if k not in z.files:
                raise KeyError(
                    'Bundled DEM dataset is missing window %s; use '
                    'data/build_native_from_tiles.py to rebuild it from public '
                    'tiles, or set PAPERLIB_USE_TILES=1 to read full tiles '
                    'directly.' % k)
            b = np.asarray(z[k], dtype=np.float32)
        if b.shape != (nrow, ncol):
            raise ValueError('Bundled DEM data shape mismatch: %s %s' % (b.shape, (nrow, ncol)))
        if np.isnan(b).any():
            raise ValueError('Missing pixels in window: %d' % int(np.isnan(b).sum()))
        if b.min() < -500.0:
            raise ValueError('Possible nodata in window (min=%.1f)' % b.min())
        return b

    out = np.full((nrow, ncol), np.nan, dtype=np.float32)

    # Fill tile by tile: tile (L, E) covers lon [E, E+1], lat [L, L+1]
    L0 = int(np.floor(lat0))
    L1 = int(np.floor(lat0 + dlat - 1e-9))
    E0 = int(np.floor(lon0))
    E1 = int(np.floor(lon0 + dlon - 1e-9))
    for L in range(L0, L1 + 1):
        for E in range(E0, E1 + 1):
            p = idx.get((L, E))
            if p is None:
                raise KeyError('Missing tile N%02d E%03d' % (L, E))
            lon_l, lon_r = max(lon0, E), min(lon0 + dlon, E + 1)
            lat_b, lat_t = max(lat0, L), min(lat0 + dlat, L + 1)
            c0 = int(round((lon_l - E) / DEG_PER_PIX))
            c1 = int(round((lon_r - E) / DEG_PER_PIX))
            # Tile row 0 = lat L+1 (north); row rt corresponds to lat = L+1-rt*DEG
            r_top = int(round((L + 1 - lat_t) / DEG_PER_PIX))
            r_bot = int(round((L + 1 - lat_b) / DEG_PER_PIX))
            a = tifffile.imread(p)
            sub = a[r_top:r_bot, c0:c1]
            # out row 0 = lat0+dlat (north); row r corresponds to lat = lat0+dlat-r*DEG
            o_r0 = int(round((lat0 + dlat - lat_t) / DEG_PER_PIX))
            o_c0 = int(round((lon_l - lon0) / DEG_PER_PIX))
            out[o_r0:o_r0 + sub.shape[0], o_c0:o_c0 + sub.shape[1]] = sub
            del a
    if np.isnan(out).any():
        raise ValueError('Missing pixels in window: %d' % int(np.isnan(out).sum()))
    if out.min() < -500.0:
        raise ValueError('Possible nodata in window (min=%.1f)' % out.min())
    return out


# ---- Preset windows (selected by scripts/_dem_windows.py and _dem_scan4.py) ----
# Selection criteria: residual std after quadratic detrending >= 15 m,
# significantly above Copernicus vertical noise (2-4 m);
# within a region, windows are separated by 0.35 deg (~32-39 km) > the
# 15.4 km window scale, so they do not overlap.
WINDOWS = [
    # Loess Plateau: gullied terrain, quasi-periodic candidate
    ('D1_loess', 108.00, 35.00), ('D1_loess', 108.35, 35.00),
    ('D1_loess', 108.70, 35.00), ('D1_loess', 108.00, 35.35),
    ('D1_loess', 108.35, 35.35), ('D1_loess', 108.70, 35.35),
    # Qilian Mountains-Qaidam transition: high mountain-basin
    ('D2_qilian', 97.00, 38.50), ('D2_qilian', 97.35, 38.50),
    ('D2_qilian', 97.70, 38.50), ('D2_qilian', 97.00, 38.85),
    ('D2_qilian', 97.35, 38.85), ('D2_qilian', 97.70, 38.85),
    # Northeast mountains (northern foothills of Changbai Mountain)
    ('D3_nemount', 126.00, 43.00), ('D3_nemount', 126.35, 43.00),
    ('D3_nemount', 126.35, 43.35), ('D3_nemount', 126.70, 43.35),
    ('D3_nemount', 126.35, 43.70), ('D3_nemount', 126.70, 43.70),
    # South China hills
    ('D4_shills', 113.50, 25.00), ('D4_shills', 113.85, 25.00),
    ('D4_shills', 114.20, 25.00), ('D4_shills', 113.50, 25.35),
    ('D4_shills', 113.85, 25.35), ('D4_shills', 114.20, 25.35),
]

REGION_DESC = {
    'D1_loess': 'Loess Plateau (gullied terrain)',
    'D2_qilian': 'Qilian Mountains-Qaidam',
    'D3_nemount': 'Northeast mountains (northern foothills of Changbai Mountain)',
    'D4_shills': 'South China hills',
}


def window_sites(prefix=None):
    """[(site_name, lon0, lat0, desc)]"""
    out = []
    for i, (reg, lo, la) in enumerate(WINDOWS):
        if prefix and reg not in prefix.split(','):
            continue
        out.append(('%s_w%d' % (reg, i), lo, la, REGION_DESC[reg]))
    return out


def dem_field(lon0, lat0, cell_m=30.0, n=128, detrend='quadratic',
              order=2, verbose=False, native=None):
    """Clip and build a DEM field.

    Parameters
    ----------
    lon0, lat0 : southwest corner of the window (degrees)
    cell_m     : target grid spacing (meters, approximate)
    n          : output grid side length (number of cells)
    detrend    : 'quadratic' | 'linear' | 'none'
    native     : optional, pre-clipped native pixel block (row 0 is north).
                 Pass this when batch-scanning multiple windows within the same
                 tile, to avoid repeatedly decompressing the whole COG; with
                 the default None it is read by read_native, using the same
                 reading path as the default case.

    Returns
    -------
    paperlib.data.Field
    """
    from paperlib.data import Field, _detrend_poly

    lat_c = lat0 + 0.5 * n * cell_m / 111320.0  # approximate, only for the dx correction
    dx_m = 111320.0 * np.cos(np.deg2rad(lat_c)) * DEG_PER_PIX
    dy_m = KM_PER_DEG_LAT * 1000.0 * DEG_PER_PIX

    bx = max(1, int(round(cell_m / dx_m)))
    by = max(1, int(round(cell_m / dy_m)))
    dlon = n * bx * DEG_PER_PIX
    dlat = n * by * DEG_PER_PIX

    if native is None:
        native = read_native(lon0, lat0, dlon, dlat)
    raw = np.asarray(native, dtype=np.float64)
    # block aggregation (by, bx)
    H = raw.shape[0] // by
    W = raw.shape[1] // bx
    agg = raw[:H * by, :W * bx].reshape(H, by, W, bx).mean(axis=(1, 3))
    dy_a = by * dy_m          # row-direction grid spacing after aggregation (m)
    s = bx * dx_m             # target square grid spacing (m)

    # resample along y to spacing s (row 0 is north)
    y_km = (H - 1 - np.arange(H)) * dy_a / 1000.0
    nys = int(round(y_km.max() / (s / 1000.0))) + 1
    y_new = np.arange(nys) * s / 1000.0
    src = (y_km.max() - y_new) / (dy_a / 1000.0)
    i0 = np.clip(np.floor(src).astype(int), 0, H - 1)
    i1 = np.clip(i0 + 1, 0, H - 1)
    wgt = (src - i0)[:, None]
    sub_s = agg[i0, :] * (1 - wgt) + agg[i1, :] * wgt
    x_s = np.arange(W) * s / 1000.0

    if detrend == 'quadratic':
        trend, resid = _detrend_poly(sub_s, 2)
    elif detrend == 'linear':
        trend, resid = _detrend_poly(sub_s, 1)
    elif detrend == 'none':
        trend = np.full_like(sub_s, sub_s.mean())
        resid = sub_s - trend
    else:
        raise ValueError(detrend)

    std = resid.std()
    z = resid / std
    meta = dict(lon0=lon0, lat0=lat0, cell_m=float(s), n=n, bx=bx, by=by,
                dx_native_m=float(dx_m), dy_native_m=float(dy_m),
                shape=tuple(z.shape), detrend=detrend,
                raw_mean=float(sub_s.mean()), raw_std=float(sub_s.std()),
                resid_std_m=float(std))
    if verbose:
        print('DEM %s: raw %s -> agg %s -> %s, cell=%.1f m, dx=%.2f dy=%.2f'
              % ((lon0, lat0), raw.shape, agg.shape, z.shape, s, dx_m, dy_m))
    return Field(z=z, z_raw=sub_s, trend=trend, x=x_s, y=y_new,
                 cell_km=s / 1000.0, meta=meta)
