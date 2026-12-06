# -*- coding: utf-8 -*-
"""Regenerate the synthetic sample-size scan used by the appendix learning-curve panel.

This corresponds to panel (c) of fig:B:ablation in the manuscript, where the
variogram error of Mat1 and AniS22 on S5_ring is plotted against the number of
sampling points n. The source of truth for the printed numbers is
``outputs/stage3/sample_size_early.json`` (168 rows = 2 cases x 4
models x 3 seeds x 7 n levels); this script generates that table from the
bundled synthetic fields.

Protocol
  Evaluation ruler: full-grid n(h) x cosine-cone weights, hmax_frac = 0.5.
  Models: Mat1, Mat2, Spec55, AniS22.
  Adam optimization, alpha = 0.7, 350 steps, per-model learning rates.
  Masked empirical variogram; point pairs vary with n.

Data sources / output
  Input: bundled synthetic fields from paperlib/synth.py.
  Output: JSON with fields (case, seed, n, model, wrmse_true, wrmse_emp,
    gap, loocv, n_lags), one row per (case, seed, n, model).
  The default output is a .regen/ directory so the bundled source of truth is
  never overwritten; pass --out explicitly to write elsewhere.

Running
  python scripts/stage3/regen_sample_size_early.py
  python scripts/stage3/regen_sample_size_early.py --cases S5_ring --ns 128,256 --out /tmp/regen.json

Prerequisites and cost
  Requires JAX, about 9 minutes for the full 168-row scan. Adam is
  deterministic given the fixed seeds, but small numerical differences across
  JAX/compiler versions are possible; the bundled JSON remains the source of
  truth for all printed numbers.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'krigax', 'src'))
import jax.numpy as jnp  # noqa: E402
from paperlib import synth  # noqa: E402
from krigax import models, fitting as fit, kriging, variogram as vg  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, 'outputs', 'stage3', '.regen',
                           'sample_size_early.json')
# Model names in the result file.
ARCHIVE_NAME = {'Spec22': 'AniS22', 'Spec55': 'Spec55',
                'Mat1': 'Mat1', 'Mat2': 'Mat2'}
LR = {'Mat1': 2e-2, 'Mat2': 2e-2, 'Spec55': 4e-2, 'Spec22': 4e-2}


def build_models(N, cell):
    return [
        ('Mat1', models.MaternModel(n_comp=1, nus=(1.5,))),
        ('Mat2', models.MaternModel(n_comp=2, nus=(0.5, 1.5))),
        ('Spec55', models.SpectralModel(N=N, dh=cell, window='hann', n_ang=12)),
        ('Spec22', models.SpectralModel(N=N, dh=cell, window='hann', n_ang=12,
                                       s_ratio=0.22)),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', default='S1_ellipse,S5_ring',
                    help='comma-separated synthetic case names')
    ap.add_argument('--ns', default='128,256,512,1024,2048,4096,9216')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--steps', type=int, default=350)
    ap.add_argument('--out', default=DEFAULT_OUT)
    args = ap.parse_args()

    NS = [int(v) for v in args.ns.split(',')]
    SEEDS = list(range(args.seeds))
    res = []
    t_all = time.time()
    for cname in args.cases.split(','):
        for seed in SEEDS:
            case = synth.make_case(cname, seed=seed)
            z, cell = case['z'], case['dh']
            dxy = np.asarray(vg.lag_vectors(*z.shape, cell)[0])
            gt = np.asarray(synth.gamma_true(case, dxy))
            N = int(2 ** np.ceil(np.log2(1.4 * max(z.shape))))
            _, nfull = vg.variogram_map(z)
            w = np.asarray(vg.loss_weights(nfull, dxy, cell, hmax_frac=0.5),
                           dtype=np.float64)
            w = w / w.sum()
            rng = np.random.default_rng(1000 + seed)
            for n in NS:
                flat = rng.choice(z.size, size=min(n, z.size), replace=False)
                mask = np.zeros(z.size, dtype=bool)
                mask[flat] = True
                mask = mask.reshape(z.shape)
                prob = fit.Problem.from_mask(z, cell, mask, n_loocv=400,
                                             k_nbr=24, seed=seed)
                ge = np.asarray(prob.gamma_emp)
                for mname, m in build_models(N, cell):
                    p0 = m.init_params(seed=seed)
                    fn, _ = fit.make_loss(m, prob, alpha=0.7)
                    p1, _ = fit.adam(fn, p0, steps=args.steps, lr=LR[mname],
                                     verbose=False)
                    g = np.asarray(m.gamma(p1, jnp.asarray(dxy)))
                    lo = kriging.loocv(m, p1, prob.X, prob.z, k=24)
                    wt = float(np.sqrt(np.sum(w * (g - gt) ** 2)))
                    we = float(np.sqrt(np.sum(w * (g - ge) ** 2)))
                    res.append(dict(case=cname, seed=seed, n=n,
                                    model=ARCHIVE_NAME[mname],
                                    wrmse_true=wt, wrmse_emp=we,
                                    gap=wt - we, loocv=float(lo['rmse']),
                                    n_lags=int((np.asarray(prob.weights) > 0).sum())))
                    print('%-12s seed=%d n=%5d %-6s true=%.4f emp=%.4f '
                          'gap=%+.4f loocv=%.4f'
                          % (cname, seed, n, ARCHIVE_NAME[mname], wt, we,
                             wt - we, lo['rmse']), flush=True)
                # checkpoint after each n so an interrupted run can be resumed
                os.makedirs(os.path.dirname(os.path.abspath(args.out)),
                            exist_ok=True)
                with io.open(args.out, 'w', encoding='utf-8') as fh:
                    json.dump(res, fh, ensure_ascii=False, indent=1)
    print('\nDONE %.1f min -> %s' % ((time.time() - t_all) / 60, args.out))


if __name__ == '__main__':
    main()
