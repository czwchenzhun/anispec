# -*- coding: utf-8 -*-
"""Plotting utilities (unified fonts, colors, and panel styles)"""
from __future__ import annotations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

_CJK = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC',
        'WenQuanYi Zen Hei', 'DejaVu Sans']


def setup_font():
    avail = {f.name for f in fm.fontManager.ttflist}
    fams = [f for f in _CJK if f in avail]
    plt.rcParams['font.sans-serif'] = fams + ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 110
    plt.rcParams['savefig.bbox'] = 'tight'
    plt.rcParams['axes.grid'] = False
    return fams[0] if fams else 'DejaVu Sans'


# Model colors (shared by the report and the paper)
C = dict(emp='#222222', Mat1='#1f77b4', Mat2='#2ca02c', AniS='#d62728',
         truth='#7f7f7f', fill='#d62728')
LBL = dict(Mat1='Matérn (1 ell.)', Mat2='Nested Matérn (2)', AniS='AniS (Bochner spectral)')
LBL_CN = dict(Mat1='Single-ellipse Matérn', Mat2='Nested Matérn×2', AniS='AniS (Bochner spectral mixture)')


def panel(ax, title=None, xlabel=None, ylabel=None, fs=9):
    if title:
        ax.set_title(title, fontsize=fs + 1)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=fs)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=fs)
    ax.tick_params(labelsize=fs - 1)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def despine_all(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
