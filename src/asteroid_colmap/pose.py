"""Relative pose of the camera with respect to the body from landmark measurements.

The NCC matches of :mod:`~asteroid_colmap.ncc` give, for every new image, pixel measurements of
catalog landmarks whose body-fixed positions are known: 2-D/3-D correspondences. This module
solves the full camera pose from them, i.e. the spacecraft position relative to the body
centre and the camera attitude (6 degrees of freedom), without using the pose in the label:

1. :func:`posit_pose`: scaled orthographic projection with an iterative perspective
   correction (POSIT), which needs no starting pose; run inside RANSAC by :func:`solve_pnp` to
   reject wrong matches;
2. :func:`solve_pose`: robust least squares on the pixel residuals, started from the RANSAC
   solution, with the 6x6 covariance (:func:`~asteroid_colmap.ncc.estimate_pose` without a
   position prior);
3. :func:`relative_poses`: every image of a matching run. Matches closer than a few pixels
   to a better one are dropped (:func:`dedup_matches`: their templates overlap, so their
   errors are nearly the same); a first pass calibrates the noise of a match against its
   NCC peak (:func:`noise_table`) and a second pass weights every match with it. Each pose is
   compared with the label pose, the NCC attitude-only fit and, for catalog images, the
   georeferenced COLMAP pose: position errors in the RTN frame of the label trajectory
   (:func:`rtn_axes`), attitude errors as 3-2-1 Euler angles about the camera axes, and the
   normalised estimation error squared (NEES) of each against the 6x6 covariance
   (:func:`pose_error`). The formal covariance knows only the pixel noise; the considered
   covariance adds the error of the landmark map itself (:func:`map_covariance`), which
   every pose solved on it shares;
4. :func:`fit_trajectory`: a weighted polynomial through each sequence's positions in J2000,
   which smooths the per-image noise and checks the formal uncertainties.

The matching itself searches around the label prediction, so it needs an a priori pose; the
pose solution does not. From thousands of kilometres with a 5.5 deg field of view, the range
is set by the apparent size of the landmark pattern and is the best-determined direction. The
weak combination is a sideways displacement compensated by a rotation that keeps the body
centre on the same pixel; only the depth relief of the visible surface separates the two.
Position uncertainties are therefore reported along the range (radial) and across it (east and
north at the sub-spacecraft point), next to the pixel position of the body centre, which is
well determined.

All poses map body-fixed vectors into the camera frame (x right, y down, z along the
boresight); positions are body-fixed in km; pixel coordinates follow COLMAP.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import chi2
from tqdm import tqdm

from .camera import FramingCamera
from .config import Body
from .geometry import (cart_to_latlonr, local_axes, matrix_to_quat, quat_to_matrix,
                       rotation_angle_deg)
from .metadata import BODY_QUAT, body_rotation, label_geometry
from .ncc import _ARCSEC, _rms, estimate_pose

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- solvers

def posit_pose(X: np.ndarray, rays: np.ndarray, iterations: int = 30, tol: float = 1e-12):
    """Camera pose from four or more 2-D/3-D correspondences by POSIT.

    POSIT (DeMenthon and Davis, 1995) writes the perspective projection as a scaled
    orthographic one corrected by the relative depth of every point,
    ``x_i (1 + eps_i) = (r1 . (X_i - X0)) / Z0 + x0``, solves the linear part by least squares
    (eight unknowns), makes the first two rows of the rotation orthonormal, takes the third
    as their cross product and updates ``eps_i = r3 . (X_i - X0) / Z0`` until it stops
    changing. Unlike the 11-parameter projective DLT it knows the camera is calibrated, so it
    stays well conditioned in a narrow field of view, where the depth row of a projective
    camera is barely observable; the convergence is fastest there (``eps`` is a few percent).
    No a priori pose is needed; the result is the start of :func:`solve_pose`.

    Parameters
    ----------
    X : numpy.ndarray
        ``(n, 3)`` body-fixed points (km), ``n >= 4``, not all on a plane.
    rays : numpy.ndarray
        ``(n, 3)`` camera-frame directions of their measurements
        (:meth:`~asteroid_colmap.camera.FramingCamera.pixel_rays`).
    iterations : int
        Most depth-correction iterations.
    tol : float
        Convergence threshold on ``eps``.

    Returns
    -------
    R : numpy.ndarray
        ``(3, 3)`` body-fixed -> camera rotation.
    C : numpy.ndarray
        ``(3,)`` camera position (km).
    """
    X, rays = np.asarray(X, float), np.asarray(rays, float)
    x = rays[:, :2] / rays[:, 2:3]
    X0 = X.mean(axis=0)
    D = X - X0
    A = np.column_stack([D, np.ones(len(D))])
    eps = np.zeros(len(X))
    for _ in range(iterations):
        sol = np.linalg.lstsq(A, x * (1.0 + eps)[:, None], rcond=None)[0]  # (4, 2)
        U, S, Vt = np.linalg.svd(sol[:3].T, full_matrices=False)  # rows: r1 / Z0, r2 / Z0
        r12 = U @ Vt
        R = np.vstack([r12, np.cross(r12[0], r12[1])])
        Z0 = 1.0 / S.mean()
        new = D @ R[2] / Z0
        done = np.max(np.abs(new - eps)) < tol
        eps = new
        if done:
            break
    t = Z0 * np.r_[sol[3], 1.0] - R @ X0  # X0 lies at Z0 * (x0, y0, 1) in the camera frame
    return R, -R.T @ t


def _reprojection(X, uv, R, C, camera):
    """Pixel residual norm of every point; infinite for points behind the camera."""
    Xc = (X - C) @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.linalg.norm(camera.project(Xc) - uv, axis=1)
    return np.where(Xc[:, 2] > 0, r, np.inf)


def solve_pnp(X: np.ndarray, uv: np.ndarray, camera: FramingCamera, threshold_px: float = 2.0,
              sample: int = 12, max_iterations: int = 500, confidence: float = 0.999,
              seed: int = 0):
    """Robust pose from scratch: :func:`posit_pose` inside RANSAC.

    Each iteration solves POSIT on ``sample`` random correspondences (more than the minimal
    four, which averages the measurement noise) and counts the points that reproject within
    ``threshold_px``. Every new best hypothesis is re-solved on its own inliers until their
    number stops growing (local optimisation), and the iteration count adapts to the best
    inlier fraction so far.

    Parameters
    ----------
    X : numpy.ndarray
        ``(n, 3)`` body-fixed points (km).
    uv : numpy.ndarray
        ``(n, 2)`` measured pixel positions (finite).
    camera : FramingCamera
        Camera model.
    threshold_px : float
        Inlier threshold.
    sample : int
        Correspondences per hypothesis (at least 4).
    max_iterations : int
        Upper bound on the hypotheses.
    confidence : float
        Probability of drawing at least one all-inlier sample.
    seed : int
        Random seed (the result is reproducible).

    Returns
    -------
    R, C : numpy.ndarray
        Pose (body-fixed -> camera, position in km); ``None`` when no hypothesis has
        ``sample`` inliers.
    inliers : numpy.ndarray
        Boolean mask.
    """
    X, uv = np.asarray(X, float), np.asarray(uv, float)
    n = len(X)
    sample = max(4, min(sample, n))
    if n < 4:
        return None, None, np.zeros(n, bool)
    rays = camera.pixel_rays(uv[:, 0], uv[:, 1])
    rng = np.random.default_rng(seed)
    best, pose, need, it = np.zeros(n, bool), (None, None), max_iterations, 0
    while it < min(need, max_iterations):
        it += 1
        s = rng.choice(n, sample, replace=False)
        R, C = posit_pose(X[s], rays[s])
        inl = _reprojection(X, uv, R, C, camera) < threshold_px
        if inl.sum() <= max(best.sum(), sample - 1):
            continue
        while True:  # local optimisation: re-solve on the consensus set while it holds
            R2, C2 = posit_pose(X[inl], rays[inl])
            inl2 = _reprojection(X, uv, R2, C2, camera) < threshold_px
            if inl2.sum() < inl.sum():
                break
            grew = inl2.sum() > inl.sum()
            R, C, inl = R2, C2, inl2
            if not grew:
                break
        best, pose = inl, (R, C)
        w = inl.mean() ** sample  # chance that a sample is all inliers
        need = 0 if w >= 1 else (max_iterations if w < 1e-12
                                 else np.log(1 - confidence) / np.log1p(-w))
    return pose[0], pose[1], best


@dataclass
class PoseOptions:
    """Settings of :func:`solve_pose`.

    Attributes
    ----------
    sigma_px : float
        Measurement noise (px): of every match with ``noise_model="fixed"``, of the first
        pass with ``"ncc"``.
    noise_model : str
        ``"ncc"``: :func:`relative_poses` calibrates the noise of a match against its NCC peak
        on the run's own first-pass residuals (:func:`noise_table`) and solves again with
        those weights; ``"fixed"``: ``sigma_px`` for every match.
    dedup_px : float
        Of matches closer than this in one image, only the highest NCC peak is kept
        (:func:`dedup_matches`); 0 keeps all.
    ransac_threshold_px : float
        RANSAC inlier threshold (px).
    ransac_sample : int
        Correspondences per RANSAC hypothesis.
    ransac_iterations : int
        Upper bound on the RANSAC hypotheses.
    k_sigma, floor_px : float
        Outlier threshold of the refinement on the residuals divided by their noise:
        ``max(median + k_sigma * 1.4826 MAD, floor_px / sigma)``.
    min_points : int
        Fewest inliers for a pose.
    rounds : int
        Refinement / re-selection rounds after RANSAC.
    attitude_prior_arcsec : float, optional
        1-sigma of a prior on the attitude, centred on the label's (star-tracker) attitude;
        ``None`` (default) solves the attitude from the landmarks alone.
    seed : int
        RANSAC random seed.
    """
    sigma_px: float = 0.3
    noise_model: str = "ncc"
    dedup_px: float = 4.0
    ransac_threshold_px: float = 2.0
    ransac_sample: int = 12
    ransac_iterations: int = 500
    k_sigma: float = 3.0
    floor_px: float = 0.0
    min_points: int = 12
    rounds: int = 3
    attitude_prior_arcsec: float | None = None
    seed: int = 0


@dataclass
class RelativePose:
    """Camera pose relative to the body, with its uncertainty (:func:`solve_pose`).

    Attributes
    ----------
    R : numpy.ndarray
        ``(3, 3)`` body-fixed -> camera rotation.
    C : numpy.ndarray
        ``(3,)`` camera position, body-fixed (km).
    covariance : numpy.ndarray
        ``(6, 6)`` formal covariance of a small rotation of the camera (rotation vector in the
        camera frame, rad) and of the position (km), from the pixel noise.
    inliers : numpy.ndarray
        Boolean mask of the correspondences kept.
    rms_px : float
        RMS pixel residual of the inliers.
    ransac_inliers : int
        Inliers of the RANSAC solution.
    success : bool
        False when too few correspondences were consistent; the pose is then NaN.
    consider_covariance : numpy.ndarray, optional
        ``(6, 6)`` formal covariance plus the landmark map's (:func:`map_covariance`); the
        formal one when no map error is given.
    """
    R: np.ndarray
    C: np.ndarray
    covariance: np.ndarray
    inliers: np.ndarray
    rms_px: float
    ransac_inliers: int
    success: bool = True
    consider_covariance: np.ndarray | None = None

    @property
    def range_km(self) -> float:
        """Distance from the body centre (km)."""
        return float(np.linalg.norm(self.C))

    @property
    def target_cam(self) -> np.ndarray:
        """``(3,)`` body centre in the camera frame (km)."""
        return self.R @ -self.C

    @property
    def subsc_lat_lon(self) -> tuple[float, float]:
        """Planetocentric latitude and east longitude of the sub-spacecraft point (deg)."""
        lat, lon, _ = cart_to_latlonr(self.C)
        return float(lat[0]), float(lon[0])

    def local_axes(self) -> np.ndarray:
        """``(3, 3)`` rows: radial (up), east and north unit vectors at the sub-spacecraft point."""
        return local_axes(self.C)

    def position_sigma_km(self) -> np.ndarray:
        """1-sigma of the position along the radial (range), east and north axes (km)."""
        E = self.local_axes()
        return np.sqrt(np.diag(E @ self.covariance[3:, 3:] @ E.T))

    def attitude_sigma_arcsec(self) -> np.ndarray:
        """1-sigma of the attitude about the camera x, y and z axes (arcsec)."""
        return np.sqrt(np.diag(self.covariance[:3, :3])) * _ARCSEC

    def target_px(self, camera: FramingCamera):
        """Pixel position of the body centre and its 1-sigma.

        Parameters
        ----------
        camera : FramingCamera
            Camera model.

        Returns
        -------
        uv : numpy.ndarray
            ``(2,)`` body-centre pixel.
        sigma : numpy.ndarray
            ``(2,)`` its 1-sigma (px), from the pose covariance.
        """
        def centre(d):
            R = Rotation.from_rotvec(d[:3]).as_matrix() @ self.R
            return camera.project(R @ -(self.C + d[3:]))[0]

        uv = centre(np.zeros(6))
        steps = np.r_[np.full(3, 1e-7), np.full(3, 1e-3)]
        J = np.column_stack([(centre(np.eye(6)[k] * h) - uv) / h for k, h in enumerate(steps)])
        return uv, np.sqrt(np.diag(J @ self.covariance @ J.T))


def solve_pose(X: np.ndarray, uv: np.ndarray, camera: FramingCamera,
               opt: PoseOptions | None = None, sigma_px: np.ndarray | None = None,
               R_prior: np.ndarray | None = None) -> RelativePose:
    """Full 6-DOF camera pose from landmark measurements, without an a priori pose.

    :func:`solve_pnp` gives a first pose and rejects gross outliers; the robust least-squares
    fit of :func:`~asteroid_colmap.ncc.estimate_pose` (attitude and position, no prior) then
    refines it and returns the covariance, scaled by the a posteriori variance factor when it
    exceeds one. After each fit the correspondences within ``ransac_threshold_px`` of the
    refined pose are selected again from all of them, so points that the RANSAC pose
    misjudged are recovered, and ``estimate_pose`` rejects the remaining outliers.

    Parameters
    ----------
    X : numpy.ndarray
        ``(n, 3)`` landmark positions, body-fixed (km).
    uv : numpy.ndarray
        ``(n, 2)`` measured pixel positions; rows with NaN are ignored.
    camera : FramingCamera
        Camera model.
    opt : PoseOptions, optional
        Settings.
    sigma_px : numpy.ndarray, optional
        ``(n,)`` noise of every measurement (px); ``opt.sigma_px`` for all when omitted.
    R_prior : numpy.ndarray, optional
        ``(3, 3)`` prior attitude (body-fixed -> camera), used with
        ``opt.attitude_prior_arcsec``.

    Returns
    -------
    RelativePose
        Its ``consider_covariance`` is the formal one; :func:`relative_poses` adds the map's.
    """
    opt = opt or PoseOptions()
    X, uv = np.asarray(X, float), np.asarray(uv, float)
    sig = (np.full(len(X), opt.sigma_px) if sigma_px is None
           else np.broadcast_to(np.asarray(sigma_px, float), (len(X),)))
    prior = (None if R_prior is None or opt.attitude_prior_arcsec is None
             else (np.asarray(R_prior, float), opt.attitude_prior_arcsec / _ARCSEC))
    ok = np.isfinite(uv).all(axis=1) & np.isfinite(X).all(axis=1)
    inliers = np.zeros(len(X), bool)
    fail = RelativePose(np.full((3, 3), np.nan), np.full(3, np.nan), np.full((6, 6), np.nan),
                        inliers, float("nan"), 0, success=False)
    if ok.sum() < opt.min_points:
        return fail
    idx = np.flatnonzero(ok)
    R0, C0, inl = solve_pnp(X[idx], uv[idx], camera, opt.ransac_threshold_px, opt.ransac_sample,
                            opt.ransac_iterations, seed=opt.seed)
    if R0 is None or inl.sum() < opt.min_points:
        fail.ransac_inliers = int(inl.sum())
        return fail
    n_ransac = int(inl.sum())
    sel = idx[inl]
    for k in range(opt.rounds):
        fit = estimate_pose(X[sel], uv[sel], R0, C0, camera, sigma_px=sig[sel],
                            estimate_position=True, position_sigma_km=None, k_sigma=opt.k_sigma,
                            floor_px=opt.floor_px, min_points=opt.min_points,
                            attitude_prior=prior)
        kept = sel[fit.inliers]
        if not fit.success or k == opt.rounds - 1:
            break
        R0, C0 = fit.R, fit.C
        new = idx[_reprojection(X[idx], uv[idx], R0, C0, camera) < opt.ransac_threshold_px]
        if np.array_equal(new, sel):
            break
        sel = new
    inliers[kept] = True
    if not fit.success:
        fail.inliers, fail.ransac_inliers = inliers, n_ransac
        return fail
    return RelativePose(fit.R, fit.C, fit.covariance, inliers, fit.postfit_rms_px, n_ransac,
                        consider_covariance=fit.covariance)


# --------------------------------------------------------------------------- measurement model

NCC_BINS = (0.8, 0.85, 0.9, 0.925, 0.95, 0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.995, 1.0)
"""Edges of the NCC-peak bins of :func:`noise_table`."""


def dedup_matches(uv: np.ndarray, score: np.ndarray, radius_px: float) -> np.ndarray:
    """Keep one measurement of every cluster closer than ``radius_px``: the best scored.

    Two landmarks a few pixels apart are found with templates that overlap almost entirely,
    so their measurement errors are nearly the same; counted twice, they would weigh as two
    independent measurements. Greedy, from the highest score down: a measurement is kept
    when no kept one lies within ``radius_px``.

    Parameters
    ----------
    uv : numpy.ndarray
        ``(n, 2)`` measured pixels; rows with NaN are never kept.
    score : numpy.ndarray
        ``(n,)`` quality, higher is better (the NCC peak).
    radius_px : float
        Merge radius (px); 0 or less keeps every finite row.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` boolean mask of the measurements kept.
    """
    uv = np.asarray(uv, float)
    ok = np.isfinite(uv).all(axis=1)
    if radius_px <= 0 or ok.sum() < 2:
        return ok
    idx = np.flatnonzero(ok)
    tree = cKDTree(uv[idx])
    taken = np.zeros(len(idx), bool)
    keep = np.zeros(len(uv), bool)
    sc = np.nan_to_num(np.asarray(score, float)[idx], nan=-np.inf)
    for i in np.argsort(-sc, kind="stable"):
        if taken[i]:
            continue
        keep[idx[i]] = True
        taken[tree.query_ball_point(uv[idx[i]], radius_px)] = True
    return keep


def noise_table(ncc: np.ndarray, residuals: np.ndarray, bins=NCC_BINS, min_count: int = 50,
                max_px: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-axis noise of a match as a function of its NCC peak, from post-fit residuals.

    The pixel error of an NCC match grows quickly as the peak drops (on the Vesta runs from
    about 0.05-0.1 px at 0.99 to 0.35-0.5 px at 0.83), so one noise for all over-weights the
    poor matches. Per bin of the peak: the robust 1-sigma (1.4826 MAD) of both residual
    components of the matches within ``max_px``; bins with fewer than ``min_count`` matches are
    skipped, and the noise is made non-increasing with the peak.

    Parameters
    ----------
    ncc : numpy.ndarray
        ``(n,)`` NCC peaks.
    residuals : numpy.ndarray
        ``(n, 2)`` post-fit residuals (px); NaN rows are ignored.
    bins : sequence of float
        Bin edges of the peak.
    min_count : int
        Fewest matches per bin.
    max_px : float
        Larger residuals are left out (outliers).

    Returns
    -------
    centres : numpy.ndarray
        Median peak of each bin used.
    sigma_px : numpy.ndarray
        Its per-axis 1-sigma (px).
    """
    ncc = np.asarray(ncc, float)
    r = np.asarray(residuals, float)
    ok = np.isfinite(r).all(axis=1) & np.isfinite(ncc) & (np.hypot(r[:, 0], r[:, 1]) < max_px)
    centres, sigma = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        b = ok & (ncc > lo) & (ncc <= hi)
        if b.sum() < min_count:
            continue
        centres.append(float(np.median(ncc[b])))
        sigma.append(1.4826 * float(np.median(np.abs(r[b]))))
    return np.array(centres), np.minimum.accumulate(np.array(sigma))


def match_sigma(ncc: np.ndarray, table: tuple[np.ndarray, np.ndarray],
                default_px: float) -> np.ndarray:
    """Noise of matches from their NCC peaks (:func:`noise_table`), interpolated linearly and
    held constant beyond the table; ``default_px`` where the table or the peak is missing."""
    ncc = np.asarray(ncc, float)
    c, s = table
    if not len(c):
        return np.full(len(ncc), float(default_px))
    out = np.interp(ncc, c, s)
    return np.where(np.isfinite(out), out, default_px)


def map_scatter(cams: pd.DataFrame, meta: pd.DataFrame, body: Body) -> np.ndarray | None:
    """Scatter of the catalog's own cameras about the label: the error of the landmark map.

    A pose solved on a landmark map is relative to that map. An error of the map, the same
    for every image that sees it, leaves no trace in the pixel residuals and is missing from
    the formal covariance, which shrinks with the number of matches. Its size can be read
    where the map was made: the georeferenced COLMAP pose of every catalog image against its
    label pose, after the best similarity (:mod:`~asteroid_colmap.georef`). The second moment
    (mean included, so that a common offset counts) of that difference gives two blocks: the
    rotation vector in the camera frame, and the position difference in camera axes (x, y
    across the line of sight, z along it).

    The cross terms between the two blocks are set to zero. In the COLMAP − label differences
    each rotation comes paired with the sideways shift that keeps the body centre on its pixel
    (correlations up to 0.8). That pairing belongs to COLMAP's weak mode and to the label's
    errors, not to the error of a pose solved on the map. Against an independent trajectory
    (the Dawn gravity-science reconstruction, for the Vesta catalog) the joint position +
    attitude NEES is 26 with the cross terms and 7 without them, for 6 dof.

    Parameters
    ----------
    cams : pandas.DataFrame
        The catalog's ``cameras.csv`` (``registered``, ``sfm_*``).
    meta : pandas.DataFrame
        Metadata of the catalog images (label geometry).
    body : Body
        Target body.

    Returns
    -------
    numpy.ndarray or None
        ``(6, 6)`` block-diagonal second moment (rad, km); None with fewer than three
        registered cameras.
    """
    sfm = _sfm_poses(cams)
    look = meta.set_index("image")
    d = []
    for name, (R, C) in sfm.items():
        if name not in look.index:
            continue
        g = label_geometry(look.loc[name], body)
        rot = Rotation.from_matrix(R @ g["R_cam_from_bf"].T).as_rotvec()
        d.append(np.r_[rot, g["R_cam_from_bf"] @ (C - g["sc_bf"])])
    if len(d) < 3:
        return None
    d = np.array(d)
    S = d.T @ d / len(d)
    S[:3, 3:] = S[3:, :3] = 0.0
    return S


def map_covariance(R: np.ndarray, scatter: np.ndarray) -> np.ndarray:
    """Considered covariance that the landmark map adds to a pose (:func:`map_scatter`).

    Parameters
    ----------
    R : numpy.ndarray
        ``(3, 3)`` body-fixed -> camera rotation of the pose.
    scatter : numpy.ndarray
        ``(6, 6)`` map scatter: camera-frame rotation vector and camera-frame position.

    Returns
    -------
    numpy.ndarray
        ``(6, 6)`` covariance in the parameters of :attr:`RelativePose.covariance`
        (camera-frame rotation, body-fixed position).
    """
    T = np.eye(6)
    T[3:, 3:] = R.T
    return T @ scatter @ T.T


# --------------------------------------------------------------------------- batch

CAMERA_AXES = ("rx", "ry", "rz")
"""Column prefixes of rotations about the camera x, y and z (boresight) axes."""
RTN = ("radial", "transverse", "normal")
"""Column prefixes of the RTN components (:func:`rtn_axes`)."""


def nees_interval(dof: int, n: int = 1, level: float = 0.95) -> tuple[float, float]:
    """Two-sided interval of the NEES averaged over ``n`` independent ``dof``-dimensional errors.

    A consistent estimator (errors zero-mean with the stated covariance) has its NEES
    chi-square distributed with ``dof`` degrees of freedom, mean ``dof``; the average of ``n``
    of them is chi-square with ``n * dof`` degrees of freedom divided by ``n``.

    Parameters
    ----------
    dof : int
        Dimension of the error (3 for a position or an attitude, 6 for both).
    n : int
        Number of errors averaged.
    level : float
        Probability inside the interval.

    Returns
    -------
    tuple of float
        Lower and upper bound.
    """
    a = (1.0 - level) / 2.0
    lo, hi = chi2.ppf([a, 1.0 - a], n * dof)
    return float(lo) / n, float(hi) / n


def rtn_axes(meta: pd.DataFrame, body: Body) -> dict:
    """RTN frame of the label trajectory at every image, as a body-fixed -> RTN rotation.

    R points from the body centre to the label position, N along the angular momentum of the
    label trajectory (position x velocity, in J2000) and T = N x R completes the frame (along
    the motion for a circular orbit). The velocity is the time derivative of a polynomial of
    degree up to 2 fitted, per sequence, to the label positions in J2000; a sequence of one
    image, or a purely radial motion, gets no axes.

    Parameters
    ----------
    meta : pandas.DataFrame
        Image metadata with ``image``, ``utc``, ``sequence`` and the label geometry.
    body : Body
        Target body.

    Returns
    -------
    dict
        ``image -> (3, 3)`` matrix whose rows are R, T and N in body-fixed coordinates.
    """
    out = {}
    m = meta.assign(_t=pd.to_datetime(meta["utc"]))
    for _, g in m.groupby(m["sequence"].fillna(""), sort=False):
        if len(g) < 2:
            continue
        rows = [r for _, r in g.iterrows()]
        Rb = [body_rotation(r, body) for r in rows]
        rj = np.stack([R.T @ label_geometry(r, body)["sc_bf"] for R, r in zip(Rb, rows)])
        hours = (g["_t"] - g["_t"].min()).dt.total_seconds().to_numpy() / 3600.0
        coef = np.polyfit(hours, rj, min(2, len(g) - 1))
        vel = np.stack([np.polyval(np.polyder(coef[:, k]), hours) for k in range(3)], axis=1)
        for name, R, r, v in zip(g["image"], Rb, rj, vel):
            h = np.cross(r, v)
            if np.linalg.norm(h) < 1e-9 * np.linalg.norm(r) * max(np.linalg.norm(v), 1e-30):
                continue
            rh = r / np.linalg.norm(r)
            nh = h / np.linalg.norm(h)
            out[name] = np.vstack([rh, np.cross(nh, rh), nh]) @ R.T  # body-fixed -> RTN
    return out


def pose_error(rp: RelativePose, R_ref: np.ndarray, C_ref: np.ndarray,
               rtn: np.ndarray | None = None, covariance: np.ndarray | None = None) -> dict:
    """Estimate minus a reference pose, in the frames of the covariance, with its NEES.

    The attitude error is the rotation ``rp.R @ R_ref.T`` from the reference camera to the
    estimated one: as 3-2-1 Euler angles about the camera axes (rotation about z, then y, then
    x; equal to the rotation vector to first order, which is how :attr:`RelativePose.covariance`
    parameterises it), and the position error ``rp.C - C_ref`` in RTN. The NEES
    ``e' P^-1 e`` of the position, of the attitude and of both together (with the cross terms)
    is chi-square with 3, 3 and 6 degrees of freedom when the reference is exact and the
    covariance right; an error in the reference adds to it.

    Parameters
    ----------
    rp : RelativePose
        Estimate with its covariance.
    R_ref : numpy.ndarray
        ``(3, 3)`` reference body-fixed -> camera rotation.
    C_ref : numpy.ndarray
        ``(3,)`` reference position, body-fixed (km).
    rtn : numpy.ndarray, optional
        ``(3, 3)`` body-fixed -> RTN rotation (:func:`rtn_axes`); without it the RTN
        components are NaN.
    covariance : numpy.ndarray, optional
        ``(6, 6)`` covariance for the NEES; ``rp.covariance`` (the formal one) by default.

    Returns
    -------
    dict
        ``euler_arcsec`` ``(3,)`` (about camera x, y, z), ``rtn_km`` ``(3,)`` and the NEES
        ``position``, ``attitude`` and ``pose``.
    """
    dR = Rotation.from_matrix(rp.R @ R_ref.T)
    rotvec = dR.as_rotvec()
    euler = dR.as_euler("ZYX")[::-1]  # R = Rz(c) Ry(b) Rx(a) -> (a, b, c)
    e = rp.C - C_ref
    S = rp.covariance if covariance is None else covariance
    full = np.r_[rotvec, e]
    return {
        "euler_arcsec": euler * _ARCSEC,
        "rtn_km": rtn @ e if rtn is not None else np.full(3, np.nan),
        "position": float(e @ np.linalg.solve(S[3:, 3:], e)),
        "attitude": float(rotvec @ np.linalg.solve(S[:3, :3], rotvec)),
        "pose": float(full @ np.linalg.solve(S, full)),
    }


def pose_covariances(rel: pd.DataFrame) -> np.ndarray:
    """``(n, 6, 6)`` pose covariances (camera-frame rotation in rad, body-fixed position in km).

    Rebuilt from the ``cov_*`` columns of :func:`relative_poses`.

    Parameters
    ----------
    rel : pandas.DataFrame
        Output of :func:`relative_poses`.

    Returns
    -------
    numpy.ndarray
    """
    n = len(rel)
    S = np.zeros((n, 6, 6))
    pos = ("x", "y", "z")
    for i in range(3):
        for j in range(i, 3):
            a = rel[f"cov_{CAMERA_AXES[i]}{CAMERA_AXES[j]}_arcsec2"].to_numpy() / _ARCSEC**2
            p = rel[f"cov_{pos[i]}{pos[j]}_km2"].to_numpy()
            S[:, i, j] = S[:, j, i] = a
            S[:, 3 + i, 3 + j] = S[:, 3 + j, 3 + i] = p
        for j in range(3):
            c = rel[f"cov_{CAMERA_AXES[i]}{pos[j]}_arcsec_km"].to_numpy() / _ARCSEC
            S[:, i, 3 + j] = S[:, 3 + j, i] = c
    return S


def _split(d: np.ndarray, axes: np.ndarray) -> dict:
    """Range, east and north components of a position difference."""
    r, e, n = axes @ d
    return {"range": r, "east": e, "north": n, "position": float(np.linalg.norm(d))}


def _sfm_poses(cams: pd.DataFrame | None) -> dict:
    """``image -> (R, C)`` of the registered images of a catalog ``cameras.csv``."""
    if cams is None or "sfm_qw" not in cams.columns:
        return {}
    reg = cams[cams.registered.astype(bool)]
    return {r.image: (quat_to_matrix([r.sfm_qw, r.sfm_qx, r.sfm_qy, r.sfm_qz]),
                      np.array([r.sfm_x_km, r.sfm_y_km, r.sfm_z_km]))
            for r in reg.itertuples(index=False)}


def relative_poses(matches: pd.DataFrame, meta: pd.DataFrame, body: Body, camera: FramingCamera,
                   opt: PoseOptions | None = None, ncc_poses: pd.DataFrame | None = None,
                   catalog_cameras: pd.DataFrame | None = None,
                   map_scatter: np.ndarray | None = None,
                   progress: bool = True) -> pd.DataFrame:
    """Solve the relative pose of every image of a matching run and compare it.

    The accepted NCC matches of each image (``accepted``: correlation and margin tests, before
    the attitude-only fit) are the correspondences, less those within ``opt.dedup_px`` of a
    higher peak (:func:`dedup_matches`); :func:`solve_pose` uses neither the label pose (unless
    ``opt.attitude_prior_arcsec`` is set) nor the attitude-only fit. With
    ``opt.noise_model="ncc"`` every image is solved twice. The first pass weights every match
    with ``opt.sigma_px``; its residuals, of every kept match within 2 px of the pose (so that
    a common outlier cut does not clip the noisy matches), calibrate the noise of a match
    against its NCC peak (:func:`noise_table`, kept in ``attrs["noise_table"]`` of the
    result). The second pass weights each match with it. The map error goes to
    ``attrs["map_sigma"]``. With ``map_scatter`` the considered covariance adds the
    landmark map's error (:func:`map_covariance`) to the formal one; the comparison with the
    label gets a NEES against both, the comparison with COLMAP (the same map, so the same
    error) against the formal one only.

    Parameters
    ----------
    matches : pandas.DataFrame
        Output of :func:`~asteroid_colmap.ncc.match_images` (``image``, ``x_km..z_km``, ``u``,
        ``v``, ``accepted``).
    meta : pandas.DataFrame
        Metadata of the same images (label geometry, ``utc``, ``sequence``).
    body : Body
        Target body.
    camera : FramingCamera
        Camera model.
    opt : PoseOptions, optional
        Settings.
    ncc_poses : pandas.DataFrame, optional
        ``poses.csv`` of the run, for the comparison with the attitude-only fit.
    catalog_cameras : pandas.DataFrame, optional
        The catalog's ``cameras.csv``, for the comparison with the COLMAP poses of catalog
        images.
    map_scatter : numpy.ndarray, optional
        ``(6, 6)`` error of the landmark map (:func:`map_scatter`), for the considered
        covariance; without it the considered covariance is the formal one.
    progress : bool
        Show a progress bar.

    Returns
    -------
    pandas.DataFrame
        One row per image:

        * ``num_points`` (accepted matches), ``num_duplicates`` (dropped by
          :func:`dedup_matches`), ``ransac_inliers``, ``num_inliers``, ``rms_px``,
          ``median_sigma_px`` (the noise given to the inliers), ``success``;
        * the pose: ``x_km..z_km`` (body-fixed), ``range_km``, ``subsc_lat_deg``,
          ``subsc_lon_deg``, ``qw..qz`` (body-fixed -> camera), ``target_x_km..target_z_km``
          (body centre in the camera frame), ``target_u_px``, ``target_v_px`` (its pixel),
          ``j2000_x_km..j2000_z_km`` (position in J2000), ``j2000_qw..j2000_qz``
          (J2000 -> camera, comparable with the label quaternion) and ``bf_qw..bf_qz``
          (the J2000 -> body-fixed rotation used, for :func:`fit_trajectory`);
        * 1-sigma: ``sigma_range_km``, ``sigma_east_km``, ``sigma_north_km``,
          ``sigma_rx_arcsec..sigma_rz_arcsec``, ``sigma_target_u_px``, ``sigma_target_v_px``
          and the body-fixed position covariance ``cov_xx_km2 .. cov_zz_km2``;
        * estimate minus label: ``range_minus_label_km``, ``east_minus_label_km``,
          ``north_minus_label_km``, ``position_minus_label_km``, ``attitude_minus_label_arcsec``,
          ``target_du_px``, ``target_dv_px``; ``label_rms_px`` is the label pose's RMS on the
          same inliers;
        * with ``ncc_poses``: ``attitude_minus_ncc_arcsec``, ``ncc_rms_px`` and the
          attitude-only fit minus the label, ``ncc_attitude_minus_label_arcsec``;
        * with ``catalog_cameras`` and a registered image: the same differences against the
          COLMAP pose (``*_minus_sfm_*``), ``sfm_rms_px`` and
          ``sfm_attitude_minus_label_arcsec``;
        * the covariance check against each reference (:func:`pose_error`): the position
          error in the RTN frame of the label trajectory (:func:`rtn_axes`),
          ``radial_minus_label_km``, ``transverse_minus_label_km``, ``normal_minus_label_km``,
          with the 1-sigma ``sigma_radial_km``, ``sigma_transverse_km``, ``sigma_normal_km``;
          the attitude error as 3-2-1 Euler angles about the camera axes,
          ``rx_minus_label_arcsec``, ``ry_minus_label_arcsec``, ``rz_minus_label_arcsec``
          (1-sigma ``sigma_rx_arcsec..``); and the NEES ``nees_position_label``,
          ``nees_attitude_label``, ``nees_pose_label`` (and ``*_sfm`` for COLMAP);
        * the considered covariance: ``consider_sigma_radial_km..consider_sigma_normal_km``,
          ``consider_sigma_rx_arcsec..consider_sigma_rz_arcsec`` and the label NEES against
          it, ``nees_position_label_consider``, ``nees_attitude_label_consider``,
          ``nees_pose_label_consider``;
        * the rest of the 6x6 covariance: ``cov_rxrx_arcsec2 .. cov_rzrz_arcsec2`` (attitude,
          camera frame) and ``cov_rxx_arcsec_km .. cov_rzz_arcsec_km`` (attitude x position);
          :func:`pose_covariances` rebuilds the matrices.
    """
    opt = opt or PoseOptions()
    if opt.noise_model not in ("ncc", "fixed"):
        raise ValueError(f"noise_model must be 'ncc' or 'fixed', not {opt.noise_model!r}")
    look = meta.set_index("image")
    sfm = _sfm_poses(catalog_cameras)
    rtn = rtn_axes(meta, body)
    ncc = ncc_poses.set_index("image") if ncc_poses is not None and len(ncc_poses) else None
    acc = matches[matches.accepted.astype(bool)]
    images = []
    for name, m in acc.groupby("image", sort=False):
        uv = m[["u", "v"]].to_numpy()
        peak = m["ncc"].to_numpy(float) if "ncc" in m.columns else np.zeros(len(m))
        keep = dedup_matches(uv, peak, opt.dedup_px)
        g = label_geometry(look.loc[name], body)
        images.append((name, m, keep, m[["x_km", "y_km", "z_km"]].to_numpy()[keep], uv[keep],
                       peak[keep], g))

    table = (np.array([]), np.array([]))
    if opt.noise_model == "ncc" and "ncc" in acc.columns:
        res, peaks = [], []
        for name, m, keep, X, uv, peak, g in tqdm(images, desc="pose (noise)", unit="image",
                                                   disable=not progress):
            rp = solve_pose(X, uv, camera, opt, R_prior=g["R_cam_from_bf"])
            if rp.success:  # every match, not only the inliers: a common cut would clip the
                res.append(camera.project((X - rp.C) @ rp.R.T) - uv)  # noisy bins
                peaks.append(peak)
        if res:
            table = noise_table(np.concatenate(peaks), np.concatenate(res))
            log.info("noise of a match against its NCC peak: %s",
                     ", ".join(f"{c:.3f}: {v:.3f} px" for c, v in zip(*table)))

    rows = []
    for name, m, keep, X, uv, peak, g in tqdm(images, desc="pose", unit="image",
                                               disable=not progress):
        row = look.loc[name]
        sig = match_sigma(peak, table, opt.sigma_px)
        rp = solve_pose(X, uv, camera, opt, sigma_px=sig, R_prior=g["R_cam_from_bf"])
        rec = {"image": name, "sequence": row.get("sequence"), "utc": row.get("utc"),
               "num_points": len(m), "num_duplicates": int(len(m) - keep.sum()),
               "ransac_inliers": rp.ransac_inliers, "num_inliers": int(rp.inliers.sum()),
               "rms_px": rp.rms_px,
               "median_sigma_px": float(np.median(sig[rp.inliers])) if rp.inliers.any() else np.nan,
               "success": rp.success}
        if rp.success:
            if map_scatter is not None:
                rp.consider_covariance = rp.covariance + map_covariance(rp.R, map_scatter)
            rec.update(_pose_columns(rp, g, row, body, camera, X[rp.inliers], uv[rp.inliers],
                                     rtn.get(name)))
            if ncc is not None and name in ncc.index:
                q = ncc.loc[name]
                R_n = quat_to_matrix([q.qw, q.qx, q.qy, q.qz])
                C_n = np.array([q.x_km, q.y_km, q.z_km])
                rec["attitude_minus_ncc_arcsec"] = rotation_angle_deg(rp.R, R_n) * 3600
                rec["ncc_attitude_minus_label_arcsec"] = rotation_angle_deg(
                    R_n, g["R_cam_from_bf"]) * 3600
                rec["ncc_rms_px"] = _rms(camera.project((X[rp.inliers] - C_n) @ R_n.T)
                                         - uv[rp.inliers])
            if name in sfm:
                rec.update(_compare(rp, *sfm[name], g["sc_bf"], camera, X[rp.inliers],
                                    uv[rp.inliers], "sfm", rtn.get(name)))
                rec["sfm_attitude_minus_label_arcsec"] = rotation_angle_deg(
                    sfm[name][0], g["R_cam_from_bf"]) * 3600
            log.info("%s: %d/%d inliers, RMS %.2f px, range %.2f km (+-%.2f), "
                     "minus label: range %+.2f, east %+.2f, north %+.2f km",
                     name, rec["num_inliers"], rec["num_points"], rp.rms_px, rp.range_km,
                     rec["sigma_range_km"], rec["range_minus_label_km"],
                     rec["east_minus_label_km"], rec["north_minus_label_km"])
        else:
            log.warning("%s: no pose from %d matches", name, len(m))
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.attrs["noise_table"] = {"ncc": [float(v) for v in table[0]],
                                "sigma_px": [float(v) for v in table[1]]}
    if map_scatter is not None:
        sd = np.sqrt(np.diag(map_scatter))
        out.attrs["map_sigma"] = {**{f"{k}_arcsec": float(v * _ARCSEC)
                                     for k, v in zip(CAMERA_AXES, sd[:3])},
                                  **{f"camera_{k}_km": float(v) for k, v in zip("xyz", sd[3:])}}
    return out


def _compare(rp: RelativePose, R_ref, C_ref, C_label, camera, X, uv, tag: str,
             rtn: np.ndarray | None = None, consider: bool = False) -> dict:
    """Estimate minus a reference pose: on the axes at the label position, in RTN, as Euler
    angles, and its NEES (:func:`pose_error`); with ``consider`` also the NEES against the
    considered covariance (``nees_*_{tag}_consider``)."""
    d = _split(rp.C - C_ref, local_axes(C_label))
    out = {f"{k}_minus_{tag}_km": v for k, v in d.items()}
    out[f"attitude_minus_{tag}_arcsec"] = rotation_angle_deg(rp.R, R_ref) * 3600
    err = pose_error(rp, R_ref, C_ref, rtn)
    out.update({f"{k}_minus_{tag}_km": v for k, v in zip(RTN, err["rtn_km"])})
    out.update({f"{k}_minus_{tag}_arcsec": v for k, v in zip(CAMERA_AXES, err["euler_arcsec"])})
    out.update({f"nees_{k}_{tag}": err[k] for k in ("position", "attitude", "pose")})
    if consider and rp.consider_covariance is not None:
        err_c = pose_error(rp, R_ref, C_ref, rtn, covariance=rp.consider_covariance)
        out.update({f"nees_{k}_{tag}_consider": err_c[k]
                    for k in ("position", "attitude", "pose")})
    t_est = camera.project(rp.target_cam)[0]
    t_ref = camera.project(R_ref @ -C_ref)[0]
    out[f"target_du_{tag}_px" if tag != "label" else "target_du_px"] = t_est[0] - t_ref[0]
    out[f"target_dv_{tag}_px" if tag != "label" else "target_dv_px"] = t_est[1] - t_ref[1]
    out[f"{tag}_rms_px"] = _rms(camera.project((X - C_ref) @ R_ref.T) - uv)
    return out


def _pose_columns(rp: RelativePose, g: dict, row, body: Body, camera: FramingCamera,
                  X: np.ndarray, uv: np.ndarray, rtn: np.ndarray | None = None) -> dict:
    """Pose, uncertainty and label-comparison columns of one :func:`relative_poses` row."""
    q = matrix_to_quat(rp.R)
    lat, lon = rp.subsc_lat_lon
    tc = rp.target_cam
    t_uv, t_sig = rp.target_px(camera)
    R_bf = body_rotation(row, body)
    Cj = R_bf.T @ rp.C
    qj = matrix_to_quat(rp.R @ R_bf)
    qb = matrix_to_quat(R_bf)
    s_pos, s_att = rp.position_sigma_km(), rp.attitude_sigma_arcsec()
    P = rp.covariance[3:, 3:]
    Pc = rp.consider_covariance if rp.consider_covariance is not None else rp.covariance
    rec = {
        "x_km": rp.C[0], "y_km": rp.C[1], "z_km": rp.C[2], "range_km": rp.range_km,
        "subsc_lat_deg": lat, "subsc_lon_deg": lon,
        "qw": q[0], "qx": q[1], "qy": q[2], "qz": q[3],
        "target_x_km": tc[0], "target_y_km": tc[1], "target_z_km": tc[2],
        "target_u_px": t_uv[0], "target_v_px": t_uv[1],
        "j2000_x_km": Cj[0], "j2000_y_km": Cj[1], "j2000_z_km": Cj[2],
        "j2000_qw": qj[0], "j2000_qx": qj[1], "j2000_qy": qj[2], "j2000_qz": qj[3],
        **dict(zip(BODY_QUAT, qb)),
        "sigma_range_km": s_pos[0], "sigma_east_km": s_pos[1], "sigma_north_km": s_pos[2],
        "sigma_rx_arcsec": s_att[0], "sigma_ry_arcsec": s_att[1], "sigma_rz_arcsec": s_att[2],
        "sigma_target_u_px": t_sig[0], "sigma_target_v_px": t_sig[1],
        "cov_xx_km2": P[0, 0], "cov_xy_km2": P[0, 1], "cov_xz_km2": P[0, 2],
        "cov_yy_km2": P[1, 1], "cov_yz_km2": P[1, 2], "cov_zz_km2": P[2, 2],
        **_covariance_columns(rp.covariance),
        **dict(zip((f"sigma_{k}_km" for k in RTN),
                   np.sqrt(np.diag(rtn @ P @ rtn.T)) if rtn is not None else np.full(3, np.nan))),
        **dict(zip((f"consider_sigma_{k}_km" for k in RTN),
                   np.sqrt(np.diag(rtn @ Pc[3:, 3:] @ rtn.T)) if rtn is not None
                   else np.full(3, np.nan))),
        **dict(zip((f"consider_sigma_{k}_arcsec" for k in CAMERA_AXES),
                   np.sqrt(np.diag(Pc[:3, :3])) * _ARCSEC)),
        "label_x_km": g["sc_bf"][0], "label_y_km": g["sc_bf"][1], "label_z_km": g["sc_bf"][2],
        "label_range_km": float(np.linalg.norm(g["sc_bf"])),
    }
    rec.update(_compare(rp, g["R_cam_from_bf"], g["sc_bf"], g["sc_bf"], camera, X, uv, "label",
                        rtn, consider=True))
    return rec


def _covariance_columns(S: np.ndarray) -> dict:
    """Attitude and attitude x position blocks of a 6x6 pose covariance, as columns."""
    out = {}
    for i in range(3):
        for j in range(i, 3):
            out[f"cov_{CAMERA_AXES[i]}{CAMERA_AXES[j]}_arcsec2"] = S[i, j] * _ARCSEC**2
    for i in range(3):
        for j, p in enumerate("xyz"):
            out[f"cov_{CAMERA_AXES[i]}{p}_arcsec_km"] = S[i, 3 + j] * _ARCSEC
    return out


# --------------------------------------------------------------------------- trajectory

def _covariances(rel: pd.DataFrame) -> np.ndarray:
    """``(n, 3, 3)`` body-fixed position covariances from the ``cov_*_km2`` columns."""
    c = {k: rel[f"cov_{k}_km2"].to_numpy() for k in ("xx", "xy", "xz", "yy", "yz", "zz")}
    return np.stack([np.stack([c["xx"], c["xy"], c["xz"]], -1),
                     np.stack([c["xy"], c["yy"], c["yz"]], -1),
                     np.stack([c["xz"], c["yz"], c["zz"]], -1)], -2)


def fit_trajectory(rel: pd.DataFrame, body: Body, degree: int = 2) -> pd.DataFrame:
    """Smooth the per-image positions of each sequence with a polynomial in time.

    Relative to the body centre, the spacecraft moves smoothly in an inertial frame, so the
    positions are rotated to J2000 and each sequence gets a polynomial of ``degree`` per axis,
    fitted by generalised least squares with the full 3x3 covariance of every image. The
    scatter about the fit, divided by the formal 1-sigma, checks the covariance (about 1 when
    it is realistic); the smoothed positions average the per-image noise.

    Parameters
    ----------
    rel : pandas.DataFrame
        Output of :func:`relative_poses`; only rows with ``success`` are used.
    body : Body
        Target body; its rotation model is used for rows without ``bf_qw..bf_qz``
        (:func:`~asteroid_colmap.metadata.body_rotation`).
    degree : int
        Polynomial degree, lowered to ``n - 2`` (at least 1) for a sequence of ``n`` images;
        sequences with fewer than three images are skipped.

    Returns
    -------
    pandas.DataFrame
        One row per image: ``image``, ``sequence``, ``utc``, ``hours`` (since the sequence
        start), ``degree``, the smoothed position ``x_km..z_km`` (body-fixed) and its 1-sigma
        ``sigma_range_km``, ``sigma_east_km``, ``sigma_north_km``, the per-image residual about
        the fit ``residual_range_km``, ``residual_east_km``, ``residual_north_km``, ``chi2_dof``
        of the sequence's fit, and the smoothed position minus the label position
        (``range_minus_label_km``, ``east_minus_label_km``, ``north_minus_label_km``).
        Empty when no sequence has three or more images.
    """
    ok = rel[rel.success.astype(bool)] if len(rel) else rel
    out = []
    for seq, g in ok.groupby("sequence", sort=False):
        n = len(g)
        if n < 3:  # a line through two positions has no redundancy
            continue
        deg = max(1, min(degree, n - 2))
        times = pd.to_datetime(g.utc)
        hours = ((times - times.min()).dt.total_seconds() / 3600.0).to_numpy()
        tc = hours - hours.mean()
        Rb = np.stack([body_rotation(r, body) for _, r in g.iterrows()])
        y = g[["j2000_x_km", "j2000_y_km", "j2000_z_km"]].to_numpy()
        P = np.einsum("nji,njk,nkl->nil", Rb, _covariances(g), Rb)  # to J2000
        W = np.linalg.inv(P)
        V = np.vander(tc, deg + 1, increasing=True)  # (n, deg+1)
        A = np.einsum("np,ij->nipj", V, np.eye(3)).reshape(n, 3, 3 * (deg + 1))
        N = np.einsum("nia,nij,njb->ab", A, W, A)
        b = np.einsum("nia,nij,nj->a", A, W, y)
        Ncov = np.linalg.inv(N)
        coef = Ncov @ b
        yhat = A @ coef
        res = y - yhat
        chi2 = float(np.einsum("ni,nij,nj->", res, W, res))
        dof = max(3 * n - 3 * (deg + 1), 1)
        Phat = np.einsum("nia,ab,njb->nij", A, Ncov, A)
        for k, (_, r) in enumerate(g.iterrows()):
            C_hat = Rb[k] @ yhat[k]
            C_lab = r[["label_x_km", "label_y_km", "label_z_km"]].to_numpy(float)
            E = local_axes(C_lab)
            Pk = E @ Rb[k] @ Phat[k] @ Rb[k].T @ E.T
            rr = E @ Rb[k] @ res[k]
            dl = E @ (C_hat - C_lab)
            out.append({
                "image": r.image, "sequence": seq, "utc": r.utc, "hours": hours[k], "degree": deg,
                "x_km": C_hat[0], "y_km": C_hat[1], "z_km": C_hat[2],
                "sigma_range_km": np.sqrt(Pk[0, 0]), "sigma_east_km": np.sqrt(Pk[1, 1]),
                "sigma_north_km": np.sqrt(Pk[2, 2]),
                "residual_range_km": rr[0], "residual_east_km": rr[1], "residual_north_km": rr[2],
                "chi2_dof": chi2 / dof,
                "range_minus_label_km": dl[0], "east_minus_label_km": dl[1],
                "north_minus_label_km": dl[2]})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- summary

def summarize_relative(rel: pd.DataFrame, traj: pd.DataFrame | None = None,
                       opt: PoseOptions | None = None) -> dict:
    """Key numbers of the relative-pose step, for ``summary.json``.

    Parameters
    ----------
    rel : pandas.DataFrame
        Output of :func:`relative_poses`.
    traj : pandas.DataFrame, optional
        Output of :func:`fit_trajectory`.
    opt : PoseOptions, optional
        Settings used.

    Returns
    -------
    dict
    """
    ok = rel[rel.success.astype(bool)] if len(rel) else rel

    def med(col):
        return float(ok[col].median()) if col in ok.columns and ok[col].notna().any() else None

    def mean(col):
        return float(ok[col].mean()) if col in ok.columns and ok[col].notna().any() else None

    def rms(col):
        if col not in ok.columns or not ok[col].notna().any():
            return None
        return float(np.sqrt(np.mean(np.square(ok[col].dropna()))))

    out = {"num_images": int(len(rel)), "num_images_with_pose": int(len(ok)),
           "median_inliers": med("num_inliers"), "median_rms_px": med("rms_px"),
           "median_sigma_px": med("median_sigma_px"), "median_range_km": med("range_km")}
    if "num_duplicates" in rel.columns:
        out["num_duplicates"] = int(rel.num_duplicates.sum())
    for key in ("noise_table", "map_sigma"):
        if rel.attrs.get(key):
            out[key] = rel.attrs[key]
    for k in ("range", "east", "north", *RTN[1:]):
        out[f"median_sigma_{k}_km"] = med(f"sigma_{k}_km")
    for k in RTN:
        out[f"median_consider_sigma_{k}_km"] = med(f"consider_sigma_{k}_km")
    for k in CAMERA_AXES:
        out[f"median_sigma_{k}_arcsec"] = med(f"sigma_{k}_arcsec")
        out[f"median_consider_sigma_{k}_arcsec"] = med(f"consider_sigma_{k}_arcsec")
    if "sigma_target_u_px" in ok.columns and len(ok):
        out["median_sigma_target_px"] = float(np.hypot(ok.sigma_target_u_px,
                                                       ok.sigma_target_v_px).median())
    for tag in ("label", "sfm", "label_consider"):
        for k, dof in (("position", 3), ("attitude", 3), ("pose", 6)):
            col = f"nees_{k}_{tag}"
            if col in ok.columns and ok[col].notna().any():
                v = ok[col].dropna()
                lo, hi = nees_interval(dof)
                out[f"mean_{col}"] = float(v.mean())
                out[f"median_{col}"] = float(v.median())
                out[f"fraction_{col}_in_95"] = float(v.between(lo, hi).mean())
        if tag == "label_consider":
            continue
        for k in ("range", "east", "north"):
            out[f"rms_{k}_minus_{tag}_km"] = rms(f"{k}_minus_{tag}_km")
        out[f"mean_range_minus_{tag}_km"] = mean(f"range_minus_{tag}_km")
        out[f"median_range_minus_{tag}_km"] = med(f"range_minus_{tag}_km")
        out[f"median_attitude_minus_{tag}_arcsec"] = med(f"attitude_minus_{tag}_arcsec")
        out[f"median_{tag}_rms_px"] = med(f"{tag}_rms_px")
        for k in RTN:
            out[f"rms_{k}_minus_{tag}_km"] = rms(f"{k}_minus_{tag}_km")
        for k in CAMERA_AXES:
            out[f"rms_{k}_minus_{tag}_arcsec"] = rms(f"{k}_minus_{tag}_arcsec")
    out["median_attitude_minus_ncc_arcsec"] = med("attitude_minus_ncc_arcsec")
    if traj is not None and len(traj):
        out["trajectory"] = {
            "degree": int(traj.degree.max()),
            "chi2_dof": {s: float(v) for s, v in traj.groupby("sequence").chi2_dof.first().items()},
            **{f"scatter_{k}_km": float(np.sqrt(np.mean(traj[f"residual_{k}_km"] ** 2)))
               for k in ("range", "east", "north")},
            **{f"rms_{k}_minus_label_km": float(np.sqrt(np.mean(traj[f"{k}_minus_label_km"] ** 2)))
               for k in ("range", "east", "north")},
        }
    out = {k: v for k, v in out.items() if v is not None}
    if opt is not None:
        out["options"] = asdict(opt)
    return out
