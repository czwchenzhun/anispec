# -*- coding: utf-8 -*-
"""Directional-banding diagnostic for the four spatialised DEM windows.

For each interpolated field (and the standardised residual truth field) the
gradients gx, gy are computed on the regular grid, the second-moment matrix

    J = [[sum(gx^2), sum(gx*gy)], [sum(gx*gy), sum(gy^2)]]

is formed over the whole window, and its eigenvalue ratio lambda_max /
lambda_min is reported. Values near one indicate no preferred gradient
direction; large values indicate directional banding.

Data sources
  Input: outputs/stage2/spatial/stage2_{sparse,dense}*.npz;
  output: outputs/stage3/structure_tensor.json,
    outputs/stage3/_structure_tensor_check.txt.

Running
  python scripts/stage3/check_structure_tensor.py
"""
from __future__ import annotations

import io
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SPATIAL = os.path.join(ROOT, 'outputs', 'stage2', 'spatial')
OUT = os.path.join(ROOT, 'outputs', 'stage3')

LAYOUT = (
    ('D1 Loess Plateau', 'stage2_%s.npz', 'D1__'),
    ('D2 Qilian Mts.', 'stage2_%s_D2_qilian.npz', ''),
    ('D3 NE Mountains', 'stage2_%s_D3_nemount.npz', ''),
    ('D4 SC Hills', 'stage2_%s_D4_shills.npz', ''),
)
FIELDS = ('truth', 'Mat', 'Mats', 'IsoS', 'AniS')


def field_key(name, prefix):
    if name == 'truth':
        return prefix + 'z'
    return prefix + name + '__pred'


def eigenvalue_ratio(field):
    gy, gx = np.gradient(np.asarray(field, dtype=np.float64))
    j = np.array([[float(np.sum(gx * gx)), float(np.sum(gx * gy))],
                  [float(np.sum(gx * gy)), float(np.sum(gy * gy))]])
    eig = np.linalg.eigvalsh(j)
    return float(eig[-1] / max(eig[0], 1e-12))


def main():
    buf = []
    rows = []

    def out(line=''):
        buf.append(line)
        print(line, flush=True)

    for group in ('sparse', 'dense'):
        out('== %s: gradient structure-tensor eigenvalue ratio ==' % group)
        out('   %-18s %8s %8s %8s %8s %8s'
            % ('window', 'truth', 'Mat', 'Mats', 'IsoS', 'AniS'))
        for label, pattern, prefix in LAYOUT:
            path = os.path.join(SPATIAL, pattern % group)
            with np.load(path) as d:
                rec = dict(window=label, group=group)
                for name in FIELDS:
                    rec[name] = eigenvalue_ratio(d[field_key(name, prefix)])
                rows.append(rec)
            out('   %-18s %8.2f %8.2f %8.2f %8.2f %8.2f'
                % (label, *(rec[k] for k in FIELDS)))
        out('   ranges: truth %.2f--%.2f, Mat %.2f--%.2f, Mats %.2f--%.2f'
            % (min(r['truth'] for r in rows if r['group'] == group),
               max(r['truth'] for r in rows if r['group'] == group),
               min(r['Mat'] for r in rows if r['group'] == group),
               max(r['Mat'] for r in rows if r['group'] == group),
               min(r['Mats'] for r in rows if r['group'] == group),
               max(r['Mats'] for r in rows if r['group'] == group)))
        out('')

    with io.open(os.path.join(OUT, 'structure_tensor.json'), 'w',
                 encoding='utf-8') as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=1)
    with io.open(os.path.join(OUT, '_structure_tensor_check.txt'), 'w',
                 encoding='utf-8') as fh:
        fh.write('\n'.join(buf) + '\n')
    print('\nwritten outputs/stage3/structure_tensor.json')


if __name__ == '__main__':
    main()
