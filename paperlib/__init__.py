# -*- coding: utf-8 -*-
"""Data / synthetic-field / plotting adapter layer for reproducing the paper.

All general geostatistical methods come from ``krigax`` (the bundled ``krigax/``
is an installable distribution source in a ``src`` layout); this directory keeps
only code tied to specific datasets and figure layouts, and is not part of the
krigax distribution.

Importing this package injects ``krigax/src`` into ``sys.path`` so that the
read-only JSON verification scripts and ``python scripts/xxx.py`` can resolve the
real regular krigax package without installation (the distribution source
directory of the same name at the package root has no ``__init__.py`` and is
only a namespace directory, so it is not imported).
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, 'krigax', 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from . import data, dem, synth, plotting  # noqa: E402

__all__ = ['data', 'dem', 'synth', 'plotting']
