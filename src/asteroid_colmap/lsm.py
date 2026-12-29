"""Least-squares matching (LSM, Gruen 1985): sub-pixel positions measured from the pixels.

A detector such as SIFT or KAZE finds a feature separately in each image, and the detections
do not fall on exactly the same surface point; an NCC peak refined by a parabola is biased
towards whole pixels ("pixel locking"). LSM instead measures where a template window of one
image sits in another image: it fits the affine warp ``A``, the shift ``t``, a gain and an
offset that bring the window of the second image onto the template,

    I(A g + t) = gain T(g) + offset        for every window pixel g,

by Gauss-Newton with Gaussian weights, all windows at once. The template is the anchor: its
position is not changed, so a landmark is "the surface point at the anchor keypoint" and every
other measurement of it is consistent with that definition.

Used by :mod:`~asteroid_colmap.refine` (COLMAP keypoints, before the final bundle adjustment)
and by :mod:`~asteroid_colmap.ncc` (landmark matches in new images).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class LSMOptions:
    """Settings of :func:`lsm`.

    Attributes
    ----------
    half_px : int
        Window half-width ``h``: windows of ``(2 h + 1)^2`` px.
    iterations : int
        Most Gauss-Newton iterations.
    max_step_px : float
        Largest shift change per iteration (px).
    converge_px : float
        A window has converged when its last shift change is at most this (px).
    max_shift_px : float
        Largest accepted distance from the starting position (px).
    min_corr : float
        Smallest accepted weighted correlation of the matched windows.
    affine : bool
        Fit the 2 x 2 warp; False keeps the starting warp and fits shift, gain and offset.
    """
    half_px: int = 10
    iterations: int = 25
    max_step_px: float = 1.0
    converge_px: float = 0.01
    max_shift_px: float = 2.0
    min_corr: float = 0.9
    affine: bool = True


class SplineImage:
    """An image with cubic-spline interpolation and gradients, in COLMAP pixel coordinates.

    COLMAP puts pixel centres at +0.5: pixel ``(u, v)`` is array element
    ``[v - 0.5, u - 0.5]``. Samples outside the image are NaN.

    Parameters
    ----------
    img : numpy.ndarray
        2-D image.
    """

    def __init__(self, img: np.ndarray):
        img = np.asarray(img, np.float64)
        self.shape = img.shape
        self._coef = ndimage.spline_filter(img, order=3, mode="mirror")
        gy, gx = np.gradient(img)
        self._gx, self._gy = gx, gy

    def _coords(self, u, v):
        return np.stack([np.ravel(v) - 0.5, np.ravel(u) - 0.5])

    def _inside(self, u, v):
        H, W = self.shape
        return (u >= 1.5) & (u <= W - 1.5) & (v >= 1.5) & (v <= H - 1.5)

    def sample(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Spline-interpolated values at ``(u, v)`` (any matching shapes); NaN outside."""
        u, v = np.asarray(u, float), np.asarray(v, float)
        out = ndimage.map_coordinates(self._coef, self._coords(u, v), order=3, prefilter=False,
                                      mode="nearest").reshape(u.shape)
        return np.where(self._inside(u, v), out, np.nan)

    def gradient(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bilinear-interpolated central-difference gradients ``(dI/du, dI/dv)``."""
        u, v = np.asarray(u, float), np.asarray(v, float)
        c = self._coords(u, v)
        gx = ndimage.map_coordinates(self._gx, c, order=1, mode="nearest").reshape(u.shape)
        gy = ndimage.map_coordinates(self._gy, c, order=1, mode="nearest").reshape(u.shape)
        return gx, gy


def window_offsets(half_px: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel offsets ``gx``, ``gy`` (``(N,)``) of a window and its Gaussian weights ``w``."""
    gx, gy = np.meshgrid(np.arange(-half_px, half_px + 1.0), np.arange(-half_px, half_px + 1.0))
    gx, gy = gx.ravel(), gy.ravel()
    w = np.exp(-(gx**2 + gy**2) / (2 * (half_px / 1.5) ** 2))
    return gx, gy, w / w.sum()


def templates(image: SplineImage, uv: np.ndarray, half_px: int) -> np.ndarray:
    """Template windows ``(n, N)`` of ``image`` centred on the points ``uv`` ``(n, 2)``."""
    gx, gy, _ = window_offsets(half_px)
    uv = np.asarray(uv, float).reshape(-1, 2)
    return image.sample(uv[:, :1] + gx, uv[:, 1:] + gy)


def lsm(image: SplineImage, T: np.ndarray, uv0: np.ndarray, A0: np.ndarray | None = None,
        opt: LSMOptions | None = None, mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Measure where each template window sits in ``image``.

    Parameters
    ----------
    image : SplineImage
        Image to measure.
    T : numpy.ndarray
        ``(n, N)`` template windows on the offsets of :func:`window_offsets` with
        ``opt.half_px`` (from :func:`templates`, or rendered); NaN pixels are ignored.
    uv0 : numpy.ndarray
        ``(n, 2)`` starting positions of the template centres in ``image`` (px).
    A0 : numpy.ndarray, optional
        ``(n, 2, 2)`` starting warps, ``d(uv in image) / d(uv in template)``; identity by
        default.
    opt : LSMOptions, optional
        Settings.
    mask : numpy.ndarray, optional
        ``(n, N)`` boolean: template pixels to use (with the finite ones).

    Returns
    -------
    dict of numpy.ndarray
        ``uv`` ``(n, 2)`` measured positions, ``A`` ``(n, 2, 2)`` warps, ``gain``, ``offset``,
        ``corr`` (weighted correlation of the matched windows), ``step`` (last shift change,
        px), ``shift`` (distance from ``uv0``, px), ``iterations`` and ``ok`` (converged,
        within ``max_shift_px``, ``corr >= min_corr`` and inside the image).
    """
    opt = opt or LSMOptions()
    T = np.asarray(T, float)
    n, N = T.shape
    gx, gy, w0 = window_offsets(opt.half_px)
    if len(gx) != N:
        raise ValueError(f"templates have {N} pixels, half_px={opt.half_px} needs {len(gx)}")
    use = np.isfinite(T) if mask is None else (np.asarray(mask, bool) & np.isfinite(T))
    W = np.where(use, w0, 0.0)
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-300)
    Tz = np.where(use, T, 0.0)
    t = np.asarray(uv0, float).reshape(n, 2).copy()
    A = np.tile(np.eye(2), (n, 1, 1)) if A0 is None else np.asarray(A0, float).reshape(n, 2, 2).copy()
    gain, off = np.ones(n), np.zeros(n)
    step = np.full(n, np.inf)
    iters = np.zeros(n, int)
    alive = use.sum(axis=1) >= max(12, N // 4)
    act = alive.copy()
    npar = 8 if opt.affine else 4
    for _ in range(opt.iterations):
        k = np.flatnonzero(act)
        if not len(k):
            break
        X = t[k, :1] + A[k, 0, :1] * gx + A[k, 0, 1:] * gy
        Y = t[k, 1:] + A[k, 1, :1] * gx + A[k, 1, 1:] * gy
        J = image.sample(X, Y)
        Ix, Iy = image.gradient(X, Y)
        bad = ~np.all(np.isfinite(J) | ~use[k], axis=1)
        J = np.nan_to_num(J)
        cols = [Ix, Iy]
        if opt.affine:
            cols += [Ix * gx, Ix * gy, Iy * gx, Iy * gy]
        cols += [-Tz[k], -np.ones_like(J)]
        D = np.stack(cols, axis=-1)  # (m, N, npar)
        r = J - gain[k, None] * Tz[k] - off[k, None]
        Wk = W[k][..., None]
        sc = np.sqrt((Wk * D**2).sum(axis=1))  # column scaling, for conditioning
        sc[~(sc > 0)] = 1.0
        Ds = D / sc[:, None, :]
        M = np.einsum("mni,mnj->mij", Ds, Wk * Ds)
        b = -np.einsum("mni,mn->mi", Ds, W[k] * r)
        M[bad] = np.eye(npar)
        b[bad] = 0.0
        M += 1e-9 * np.eye(npar)  # flat windows: keep the system solvable
        dp = np.linalg.solve(M, b[..., None])[..., 0] / sc
        st = np.hypot(dp[:, 0], dp[:, 1])
        lim = np.minimum(1.0, opt.max_step_px / np.maximum(st, 1e-300))
        lim[bad | ~np.all(np.isfinite(dp), axis=1)] = 0.0
        dp = dp * lim[:, None]
        t[k] += dp[:, :2]
        if opt.affine:
            A[k] += dp[:, 2:6].reshape(-1, 2, 2)
        gain[k] += dp[:, -2]
        off[k] += dp[:, -1]
        step[k] = np.where(bad, np.inf, st * lim)
        iters[k] += 1
        alive[k[bad]] = False
        act[k] = ~bad & (step[k] > 1e-3)

    X = t[:, :1] + A[:, 0, :1] * gx + A[:, 0, 1:] * gy
    Y = t[:, 1:] + A[:, 1, :1] * gx + A[:, 1, 1:] * gy
    J = image.sample(X, Y)
    valid = use & np.isfinite(J)
    Wv = np.where(valid, W, 0.0)
    Wv /= np.maximum(Wv.sum(axis=1, keepdims=True), 1e-300)
    Tm = Tz - (Wv * Tz).sum(axis=1, keepdims=True)
    Jz = np.where(valid, J, 0.0)
    Jm = Jz - (Wv * Jz).sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (Wv * Tm * Jm).sum(axis=1) / np.sqrt((Wv * Tm**2).sum(axis=1) * (Wv * Jm**2).sum(axis=1))
    shift = np.hypot(*(t - np.asarray(uv0, float).reshape(n, 2)).T)
    inside = np.all(valid | ~use, axis=1)
    ok = (alive & inside & (step <= opt.converge_px) & (shift <= opt.max_shift_px)
          & np.isfinite(corr) & (corr >= opt.min_corr))
    return {"uv": t, "A": A, "gain": gain, "offset": off, "corr": corr, "step": step,
            "shift": shift, "iterations": iters, "ok": ok}
