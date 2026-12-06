# -*- coding: utf-8 -*-
"""随包最小 DEM 数据集的窗口清单与重建工具。

论文只用到 Copernicus DEM GLO-30 的若干 128x128（或分辨率扫描档）窗口。
本模块列出**全部**被任一论文实验/图读取的原生像素块，并可从公开瓦片逐位
重建 `dem_native_windows.npz`。`paperlib/dem.py::read_native` 按键取回这些
像素块，其后的投影、聚合、重采样、去趋势与标准化仍由原代码完成。

用法（在投稿包根目录）：

    python data/build_native_from_tiles.py --tile-dir /path/to/GLO30/tiles
    python data/build_native_from_tiles.py --verify

`--verify` 只检查随包 npz 的形状、有限性与清单一致性，不需要瓦片。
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
# 窗口来源（坐标单位：度；格距单位：米）
#   A = paperlib/dem.py::WINDOWS，正文 tab:dem 的 24 个窗口
#   B = outputs/dem_morphology_sites.json，正文 tab:dem_morph / 图 17 的 8 个窗口
#   C = C_EARLY，补材光滑度扫描与低信噪比边界的 8 个窗口（坐标随包内嵌）
#   D = D_RESOLUTION 的额外格距档（站点已在 C 中，坐标随包内嵌）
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
    """[(name, lon0, lat0, cell_m, n, source)]，覆盖论文全部 DEM 读取。"""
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
    """复刻 paperlib/dem.py::dem_field 的 bx/by 计算，返回 (dlon,dlat,ncol,nrow)。"""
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
    """与 paperlib/dem.py::native_key 完全相同的键格式。"""
    ncol = int(round(dlon / DEG_PER_PIX))
    nrow = int(round(dlat / DEG_PER_PIX))
    return '%.6f_%.6f_%d_%d' % (lon0, lat0, ncol, nrow)


def tile_list(lon0, lat0, dlon, dlat):
    L0, L1 = int(math.floor(lat0)), int(math.floor(lat0 + dlat - 1e-9))
    E0, E1 = int(math.floor(lon0)), int(math.floor(lon0 + dlon - 1e-9))
    return [(L, E) for L in range(L0, L1 + 1) for E in range(E0, E1 + 1)]


def read_native_from_tiles(tile_dir, lon0, lat0, dlon, dlat):
    """逐位复刻作者环境中 paperlib/dem.py::read_native 的瓦片拼接逻辑。

    行 0 为北；瓦片 (L,E) 覆盖 lon [E,E+1], lat [L,L+1]。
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
            raise KeyError('缺少瓦片 N%02d E%03d' % (L, E))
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
        raise ValueError('窗口内存在缺测像素: %d' % int(np.isnan(out).sum()))
    if out.min() < -500.0:
        raise ValueError('窗口内疑似 nodata（min=%.1f）' % out.min())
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
        note=('每个数组是 read_native 返回的原生像素块（行 0 为北，float32 米），'
              '未经投影/聚合/去趋势；后续处理由 paperlib/dem.py::dem_field 完成。'),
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
