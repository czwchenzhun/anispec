# -*- coding: utf-8 -*-
"""The 8 DEM windows for the main-manuscript §3.5 morphological-differentiation experiment (single source of truth).

This corresponds to the M1--M8 window coordinates, A, and relief in table tab:dem_morph and
  fig:dem_morph in the manuscript.

Supporting claim
  The 8 windows were selected by relief-residual std, kurtosis, variogram peak ratio, and
  distinct trends, deliberately including 4 weakly anisotropic windows so that the comparison
  is not restricted to strongly anisotropic fields.

Data sources
  Input: the candidate pool and shortlist in outputs/stage3/_dem_morphology_scan.json;
    output: outputs/stage3/dem_morphology_sites.json.

Running
  python scripts/stage3/dem_morphology_sites.py

Prerequisites and cost
  The window list is bundled with the package; rerunning only verifies the source of truth
  and produces no new fitting results.
"""
from __future__ import annotations
import os
import sys
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
OUT = os.path.join(ROOT, 'outputs', 'stage3')

# (name, lon0, lat0, landform/trend, group, English figure label)
SEL = [
    # Group values are written as Unicode escapes: they are data keys inherited
    # from the bundled site table and must keep their runtime values.
    ('M1_ridge',   100.050, 38.360, 'Parallel ridges on the northern foothills of the Qilian Mountains', '\u65b9\u5411\u660e\u663e',
     'Parallel ridges (Qilian)'),
    ('M2_stripe',  109.050, 34.050, 'Linear footslope belt on the northern foothills of the Qinling Mountains', '\u65b9\u5411\u660e\u663e',
     'Linear footslope (Qinling)'),
    ('M3_rotate',  116.050, 31.050, 'Dendritic ridges in the Dabie Mountains, with the dominant direction rotating with scale', '\u65b9\u5411\u660e\u663e',
     'Dendritic ridges (Dabie)'),
    ('M4_grid',    110.050, 36.360, 'Dense fine gullies on the Loess Plateau, with weak directional energy', '\u65b9\u5411\u5f31',
     'Dense gullies (Loess)'),
    ('M5_hole',    114.050, 26.050, 'Banded mountains and supra-basement structure in the Nanling Mountains', '\u65b9\u5411\u660e\u663e',
     'Banded hills (Nanling)'),
    ('M6_isohill', 117.050, 24.360, 'Dendritic valleys in the Fujian--Jiangxi mountains, with the smallest directional contrast', '\u65b9\u5411\u5f31',
     'Dendritic valleys (SE hills)'),
    ('M7_gully',   110.360, 37.670, 'Disordered gullies on the Loess Plateau, with weak directional energy', '\u65b9\u5411\u5f31',
     'Disordered gullies (Loess)'),
    ('M8_plain',   100.670, 40.360, 'Homogeneous microrelief in the Hexi Corridor, gentle but rough', '\u65b9\u5411\u5f31',
     'Homogeneous microrelief'),
]

MORPH_KEYS = ('A_var_near', 'A_var_mid', 'A_var_far', 'A_struct',
              'theta_mid_deg', 'strike_deg', 'dtheta_nf_deg', 'bimodal',
              'rough', 'gamma_max_ratio', 'relief_m', 'slope_rms_m',
              'cell_km', 'shape')

with open(os.path.join(OUT, '_dem_morphology_scan.json'), encoding='utf-8') as fh:
    SCAN = json.load(fh)
D = {(round(r['lon0'], 3), round(r['lat0'], 3)): r for r in SCAN}
with open(os.path.join(OUT, '_dem_morphology_shortlist.json'),
          encoding='utf-8') as fh:
    SL = {(round(r['lon0'], 3), round(r['lat0'], 3)): r for r in json.load(fh)}

rows = []
for name, lon, lat, label, group, label_en in SEL:
    k = (round(lon, 3), round(lat, 3))
    m = D[k]
    s = SL[k]
    assert m['relief_m'] >= 8.0, (name, m['relief_m'])
    assert s['kurt'] < 5.0, (name, s['kurt'])
    rows.append(dict(name=name, lon0=lon, lat0=lat, label=label,
                     label_en=label_en, group=group,
                     kurt=s['kurt'], p99_p1=s['p99_p1'],
                     site=m['site'], tile=m['tile'],
                     **{kk: m[kk] for kk in MORPH_KEYS}))

p = os.path.join(OUT, 'dem_morphology_sites.json')
with open(p, 'w', encoding='utf-8') as fh:
    json.dump(rows, fh, ensure_ascii=False, indent=1, default=float)
print('%-12s %-34s %-3s %7s %7s %6s %6s %6s'
      % ('name', 'label', 'grp', 'A_mid', 'relief', 'dth', 'bim', 'gmax'))
for r in rows:
    print('%-12s %-34s %-3s %7.3f %7.1f %6.0f %6.2f %6.2f'
          % (r['name'], r['label'], r['group'], r['A_var_mid'],
             r['relief_m'], r['dtheta_nf_deg'], r['bimodal'],
             r['gamma_max_ratio']))
print('\nsaved %s' % p)
