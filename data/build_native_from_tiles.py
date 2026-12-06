# -*- coding: utf-8 -*-
"""从公开 GLO-30 瓦片重建（或核验）随包最小 DEM 数据集。

    python data/build_native_from_tiles.py --verify
    python data/build_native_from_tiles.py --tile-dir /path/to/tiles

`--verify` 无需瓦片：校验 npz 内每个数组与清单中的 shape / SHA256 一致。
`--tile-dir` 指向含 Copernicus_DSM_COG_10_N{lat}_00_E{lon}_00_DEM.tif 的
目录，重建后可用 `PAPERLIB_USE_TILES=1` 与随包数据集做逐位比对（见 docs/DATA.md）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dem_bundle import build, verify, BUNDLE, MANIFEST  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--tile-dir', default='')
ap.add_argument('--verify', action='store_true')
ap.add_argument('--bundle', default=BUNDLE)
ap.add_argument('--manifest', default=MANIFEST)
a = ap.parse_args()

if a.verify:
    r = verify(a.bundle, a.manifest)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    sys.exit(0 if r['ok'] else 1)

if not a.tile_dir:
    ap.error('需要 --tile-dir，或改用 --verify 仅核验随包数据')
doc = build(a.tile_dir, a.bundle, a.manifest)
print('wrote %s (%d arrays / %d window specs)' %
      (a.bundle, doc['n_arrays'], doc['n_specs']))
print(json.dumps(verify(a.bundle, a.manifest), ensure_ascii=False))
