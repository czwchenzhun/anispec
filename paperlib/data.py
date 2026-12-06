# -*- coding: utf-8 -*-
"""Data structures and detrending utilities for two-dimensional scalar fields.

This submission-package version keeps only the minimal interface needed to
reproduce the paper: `Field`, `_detrend_poly`, `_detrend_quadratic`,
`km_per_deg_lon`. Other data readers and subregion definitions belong to
experiments removed from the paper and are not distributed with the package;
this does not affect any numerical results.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field

KM_PER_DEG_LAT = 110.574


def km_per_deg_lon(lat_deg):
    return 111.320 * np.cos(np.deg2rad(lat_deg))


@dataclass
class Field:
    """Preprocessed two-dimensional scalar field on an equidistant grid."""
    z: np.ndarray                 # (Ny, Nx) standardized residual field (mean 0, std 1)
    z_raw: np.ndarray             # (Ny, Nx) raw physical quantity
    trend: np.ndarray             # (Ny, Nx) fitted trend
    x: np.ndarray                 # (Nx,) km
    y: np.ndarray                 # (Ny,) km
    cell_km: float                # grid spacing in km
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.z.shape

    @property
    def ny(self):
        return self.z.shape[0]

    @property
    def nx(self):
        return self.z.shape[1]

    def coords(self, step=1):
        """Return point coordinates (n,2) and the corresponding values (n,)"""
        yy, xx = np.mgrid[0:self.ny:step, 0:self.nx:step]
        X = np.stack([self.x[xx.ravel()], self.y[yy.ravel()]], axis=1)
        return X, self.z[yy.ravel(), xx.ravel()]


def _detrend_poly(A, order=2):
    """Polynomial trend (general kriging-style), returning trend and resid.

    order=2 : quadratic (including u², v², uv); order=1 : linear;
    order=0 : subtract the mean only.
    """
    ny, nx = A.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    u = xx.ravel() / max(nx - 1, 1)
    v = yy.ravel() / max(ny - 1, 1)
    cols = [np.ones(u.size), u, v]
    if order >= 2:
        cols += [u * u, v * v, u * v]
    if order >= 3:
        cols += [u ** 3, v ** 3, u * u * v, u * v * v]
    D = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(D, A.ravel(), rcond=None)
    trend = (D @ coef).reshape(ny, nx)
    return trend, A - trend


def _detrend_quadratic(A):
    return _detrend_poly(A, 2)
