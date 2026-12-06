# -*- coding: utf-8 -*-
"""Resolution of output directories for the stage1 groups (a stage module, not run standalone).

Directory names are semantic and contain no section numbers; the corresponding main-text section for each group is given only in comments.
The six groups are six independent fitting batches, named by "data family + purpose": same-family groups share a prefix
(synth / synth_hole, dem_windows / dem_size / dem_morph),
while the cross-family case stands alone (alpha). Groups cannot be merged: each is a complete batch in its own right,
and identically named per-field files exist within groups (e.g. mats_S5_ring_s0.csv appears in both synth and synth_hole),
so merging would overwrite them.

Corresponding manuscript sections
  synth        §3.1 nine structures x 5 seeds (appendix Table tab:A:synth)
  alpha        §3.2 α ablation (appendix Table tab:A:alpha)
  synth_hole   §3.1 discriminative structures, isotropy boundary (Figure fig:B:hole)
  dem_windows  §3.3 main comparison over 24 DEM windows (Table tab:sparse_map, Figure fig:spatial)
  dem_size     §3.4 nine levels of sample size (Table tab:sparse_n)
  dem_morph    §3.5 supplementary eight-window morphological comparison (Table tab:dem_morph)

Data sources
  Each stage1 script writes its per-field long-form tables directly into a same-named subdirectory under STAGE1_OUT;
  this module only resolves directories and reads or writes no data.
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(os.path.dirname(_HERE))

GROUPS = ('synth', 'alpha', 'synth_hole', 'dem_windows',
          'dem_size', 'dem_morph')


def root_out():
    return os.environ.get('STAGE1_OUT',
                          os.path.join(PKG_DIR, 'outputs', 'stage1'))


def for_group(group):
    """Return the output directory for a group, creating it if absent."""
    group = str(group)
    if group not in GROUPS:
        raise KeyError('unknown stage1 group %r (available: %s)'
                       % (group, ', '.join(GROUPS)))
    path = os.path.join(root_out(), group)
    os.makedirs(path, exist_ok=True)
    return path
