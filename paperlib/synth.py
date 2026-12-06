# -*- coding: utf-8 -*-
"""Synthetic experiments: stationary random fields with known spectral density.

Generation (spectral synthesis)
-------------------------------
    z = Re( ifft2( sqrt(S) * fft2(w) ) ),   w ~ N(0,1) white noise

Then Cov(z) = ifft2(S), exactly isomorphic to the forward model of this study.
To avoid periodic boundaries, generate on a grid twice as large and crop the
central region.

All spectral parameters use **kilometers** as the length unit
(ell_major / ell_minor), corresponding to a Gaussian spectral width σ_k = 1/ell,
for direct comparison with the Matérn range.
"""
from __future__ import annotations
import numpy as np

from krigax.variogram import spectral_basis as sp


def _aniso_gauss(kx, ky, angle, ell_major, ell_minor):
    """Anisotropic Gaussian in the k-domain: spectral width along angle is 1/ell_major"""
    c, s = np.cos(angle), np.sin(angle)
    u = kx * c + ky * s
    v = -kx * s + ky * c
    return np.exp(-0.5 * ((u * ell_major) ** 2 + (v * ell_minor) ** 2))


def _k_eff(kx, ky, angle, a1, a2):
    c, s = np.cos(angle), np.sin(angle)
    u = kx * c + ky * s
    v = -kx * s + ky * c
    return np.sqrt((u * a1) ** 2 + (v * a2) ** 2)


def spectrum(kind, kmag, kth, **kw):
    kx, ky = kmag * np.cos(kth), kmag * np.sin(kth)

    if kind == 'ellipse':
        return _aniso_gauss(kx, ky, kw.get('angle', 0.0),
                            kw.get('ell_major', 260.0), kw.get('ell_minor', 70.0))

    if kind == 'matern':
        a1 = kw.get('ell_major', 200.0)
        a2 = kw.get('ell_minor', 60.0)
        nu = kw.get('nu', 1.5)
        keff = _k_eff(kx, ky, kw.get('angle', 0.0), a1, a2)
        # Parameterization exactly consistent with models.MaternModel: κ = √(2ν)/ℓ,
        # with κ_eff² = 2ν under anisotropy
        S = (2.0 * nu + keff ** 2) ** (-(nu + 1.0))
        return S / S.max()

    if kind == 'cross':
        S1 = _aniso_gauss(kx, ky, kw.get('angle1', 0.0),
                          kw.get('ell1_major', 300.0), kw.get('ell1_minor', 60.0))
        S2 = _aniso_gauss(kx, ky, kw.get('angle2', np.pi / 2),
                          kw.get('ell2_major', 300.0), kw.get('ell2_minor', 60.0))
        return S1 + kw.get('w2', 1.0) * S2

    if kind == 'ring':
        # Annular spectrum (hole effect).
        # Isotropic: ring radius r0 = 2π/period, the variogram oscillates along
        # |h| with period ≈ period.
        # Anisotropic (period_v≠period): the ring is an **ellipse**, and the
        # oscillation periods along the two principal axes u/v are
        # period / period_v, respectively -- a shape that neither Shapiro–Botha
        # (J0, depends only on |h|) nor MaternHole (a single directional cosine)
        # can express.
        # bg>0: superimpose a smooth elliptical background on the ring to obtain
        # **damped oscillation** (closer to a realistic hole effect).
        th0 = kw.get('theta', 0.0)
        pu = kw.get('period', 320.0)
        pv = kw.get('period_v', pu)
        ru, rv = 2 * np.pi / pu, 2 * np.pi / pv
        u = kx * np.cos(th0) + ky * np.sin(th0)
        v = -kx * np.sin(th0) + ky * np.cos(th0)
        rho = np.sqrt((u / ru) ** 2 + (v / rv) ** 2)      # elliptical ring: ρ=1 is the ring centerline
        S = np.exp(-0.5 * ((rho - 1.0) / kw.get('sr_frac', 0.35)) ** 2)
        bg = kw.get('bg', 0.0)
        if bg > 0:
            S = S + bg * _aniso_gauss(kx, ky, th0,
                                      kw.get('bg_major', 260.0),
                                      kw.get('bg_minor', 260.0))
        return S

    if kind == 'twist':
        # Preferred direction rotates with wavenumber: a single, connected,
        # non-elliptical structure
        r0 = 2 * np.pi / kw.get('period', 400.0)
        sr = kw.get('sr_frac', 0.75) * r0
        twist = kw.get('twist', 2.6)
        m = kw.get('m', 2.0)
        kref = 2 * np.pi / 60.0
        env = np.exp(-0.5 * ((kmag - r0) / sr) ** 2)
        mod = (1.0 + np.cos(m * (kth - twist * kmag / kref))) * 0.5
        return env * mod + 1e-8

    if kind == 'star3':
        a1, a2 = kw.get('ell_major', 240.0), kw.get('ell_minor', 60.0)
        out = 0.0
        for ang, wgt in kw.get('arms', [(0.0, 1.0), (np.pi / 3, 0.8),
                                        (2 * np.pi / 3, 0.55)]):
            out = out + wgt * _aniso_gauss(kx, ky, ang, a1, a2)
        return out

    raise ValueError(kind)


# ------------------------------------------------------------------ generation
def generate(kind, N=96, dh=9.48, oversample=2, seed=0, **kw):
    """Generate a synthetic field, returning dict(z, dh, N, C_true, S_gen, kind, info)"""
    Ngen = N * oversample
    kx, ky, kmag, kth, _, info = sp.make_kgrid(Ngen, dh, window='none')
    S = np.asarray(spectrum(kind, kmag, kth, **kw), dtype=np.float64)
    S = S / S.max()

    rng = np.random.default_rng(seed)
    w = rng.standard_normal((Ngen, Ngen))
    z = np.fft.ifft2(np.sqrt(S) * np.fft.fft2(w)).real

    # True covariance table (strictly corresponding to the spectrum)
    C = np.asarray(sp.spectrum_to_cov(np.asarray(S), dh), dtype=np.float64)
    S_eff = S.copy()
    C = C / C[0, 0]

    o = (Ngen - N) // 2
    zc = z[o:o + N, o:o + N]
    zc = (zc - zc.mean()) / zc.std()

    return dict(z=zc, dh=dh, N=N, C_true=C, S_gen=S_eff, kind=kind,
                info=dict(kw, seed=seed))


def gamma_true(case, dxy):
    """Compute the true variogram γ(h) = 1 - C(h) from the true covariance table
    (variance-normalized), using bilinear interpolation"""
    C = case['C_true']
    dxy = np.asarray(dxy, dtype=np.float64)
    N = C.shape[0]
    fi = dxy[..., 0] / case['dh']
    fj = dxy[..., 1] / case['dh']
    i0 = np.floor(fi).astype(np.int64)
    j0 = np.floor(fj).astype(np.int64)
    tx = fi - i0
    ty = fj - j0
    g = lambda ii, jj: C[np.mod(jj, N), np.mod(ii, N)]
    Ch = ((1 - tx) * (1 - ty) * g(i0, j0) + tx * (1 - ty) * g(i0 + 1, j0)
          + (1 - tx) * ty * g(i0, j0 + 1) + tx * ty * g(i0 + 1, j0 + 1))
    return 1.0 - Ch


# ------------------------------------------------------------------ case library
CASES = {
    'S1_ellipse': dict(kind='ellipse', angle=np.deg2rad(25),
                       ell_major=200.0, ell_minor=55.0,
                       desc='Single elliptical Gaussian spectrum'),
    'S2_matern': dict(kind='matern', angle=np.deg2rad(110), nu=1.5,
                      ell_major=120.0, ell_minor=40.0,
                      desc='Anisotropic Matern spectrum'),
    'S3_cross': dict(kind='cross', angle1=0.0, angle2=np.pi / 2, w2=0.8,
                     ell1_major=240.0, ell1_minor=50.0,
                     ell2_major=240.0, ell2_minor=50.0,
                     desc='Orthogonal two-direction (zonal anisotropy)'),
    'S4_twist': dict(kind='twist', period=300.0, sr_frac=0.85, twist=2.6, m=2.0,
                     desc='Preferred direction rotates with wavenumber'),
    'S5_ring': dict(kind='ring', period=240.0, sr_frac=0.32,
                    desc='Annular spectrum: hole effect'),
    'S6_star3': dict(kind='star3', ell_major=180.0, ell_minor=45.0,
                     desc='Three-arm unequal spectrum'),
    # ---- Hole-effect special cases (hole_effect_early) ----
    'S7_ahole': dict(kind='ring', period=200.0, period_v=125.0,
                     theta=np.deg2rad(30), sr_frac=0.30,
                     desc='Anisotropic hole effect: elliptical annulus, '
                          'period 200 km (u) vs 125 km (v)'),
    'S8_dhole': dict(kind='ring', period=150.0, sr_frac=0.30,
                     bg=0.8, bg_major=300.0, bg_minor=300.0,
                     desc='Damped hole effect: ring (150 km) + smooth '
                          'background — realistic hole'),
    'S9_hole150': dict(kind='ring', period=150.0, sr_frac=0.30,
                       desc='Isotropic hole effect, period 150 km '
                            '(≈3 oscillation periods inside h_max)'),
}


def make_case(name, N=96, dh=9.48, seed=0):
    cfg = dict(CASES[name])
    cfg.pop('desc', None)
    return generate(N=N, dh=dh, seed=seed, **cfg)
