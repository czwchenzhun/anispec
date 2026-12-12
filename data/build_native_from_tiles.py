# -*- coding: utf-8 -*-
"""Rebuild (or verify) the bundled minimal DEM data set from public GLO-30 tiles.

    python data/build_native_from_tiles.py --verify
    python data/build_native_from_tiles.py --tile-dir /path/to/tiles

`--verify` needs no tiles: it checks each npz array against the shape / SHA256
recorded in the manifest. `--tile-dir` points to the directory holding
Copernicus_DSM_COG_10_N{lat}_00_E{lon}_00_DEM.tif files; after rebuilding,
`PAPERLIB_USE_TILES=1` allows a bit-exact comparison with the bundled data
(see README.md, sections 2-3).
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
    ap.error('--tile-dir is required, or use --verify to check the bundled data only')
doc = build(a.tile_dir, a.bundle, a.manifest)
print('wrote %s (%d arrays / %d window specs)' %
      (a.bundle, doc['n_arrays'], doc['n_specs']))
print(json.dumps(verify(a.bundle, a.manifest), ensure_ascii=False))
