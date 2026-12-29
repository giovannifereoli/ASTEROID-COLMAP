"""Sub-pixel refinement of COLMAP tracks by least-squares matching, before the final adjustment.

SIFT locates a keypoint separately in every image, to a fraction of the scale at which it is
detected; two detections of one surface feature do not fall on exactly the same surface
point. Here SIFT and COLMAP only say which keypoints belong together (the tracks). For each
3-D point, one observation is the anchor: the one seen most face-on (smallest emission angle
relative to the local surface normal, i.e. least foreshortened). Every other observation is
measured again from the pixels by least-squares matching (:func:`~asteroid_colmap.lsm.lsm`)
of the anchor's window, starting from the SIFT keypoint and from the warp predicted by the
local tangent plane of the point. Observations that do not converge, move by more than
``max_shift_px`` or correlate below ``min_corr`` leave the track; points left with fewer
than two observations are dropped. The refined model is written as a COLMAP TXT model, ready
for ``colmap bundle_adjuster`` (:func:`~asteroid_colmap.reconstruct.refine_reconstruction`).

The same step in the KAZE visual-odometry pipeline (``epod_rematch``) lowered the feature
noise from 0.10 to 0.02 px.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from tqdm import tqdm

from .camera import FramingCamera
from .lsm import LSMOptions, SplineImage, lsm, templates
from .model_io import SparseModel, read_images

log = logging.getLogger(__name__)


@dataclass
class RefineOptions:
    """Settings of :func:`refine_model`.

    Attributes
    ----------
    lsm : LSMOptions
        Least-squares matching settings (21 x 21 px windows, 2 px largest shift and 0.9
        smallest correlation by default, as in the VO pipeline).
    neighbours : int
        Points used for the tangent-plane normal of each point.
    batch : int
        Windows per vectorised LSM call.
    keep_unrefined : bool
        Keep the observations that LSM cannot refine, at their SIFT position, instead of
        dropping them. Off by default: on Vesta RC3 these are the worst measurements
        (median post-fit residual 0.64 px against 0.14 px for the refined ones) and they pull
        the refined ones with them; turn it on when every track is needed, for example to
        keep few images tied together.
    """
    lsm: LSMOptions = field(default_factory=LSMOptions)
    neighbours: int = 20
    batch: int = 4000
    keep_unrefined: bool = False


def point_normals(X: np.ndarray, centers: np.ndarray, k: int = 20) -> np.ndarray:
    """Local surface normal of every point, from the plane of its ``k`` nearest neighbours.

    Each normal is turned towards ``centers`` (the mean viewing direction of the point); where
    the neighbours are not planar (smallest over middle eigenvalue above 0.5), the viewing
    direction itself is used.

    Parameters
    ----------
    X : numpy.ndarray
        ``(P, 3)`` points.
    centers : numpy.ndarray
        ``(P, 3)`` a camera centre, or the mean of the camera centres, of each point.
    k : int
        Neighbours per plane fit.

    Returns
    -------
    numpy.ndarray
        ``(P, 3)`` unit normals.
    """
    X = np.asarray(X, float)
    view = centers - X
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    if len(X) < 4:
        return view
    k = min(k, len(X))
    _, idx = cKDTree(X).query(X, k=k)
    P = X[idx] - X[idx].mean(axis=1, keepdims=True)
    vals, vecs = np.linalg.eigh(np.einsum("pki,pkj->pij", P, P))
    n = vecs[:, :, 0]
    n *= np.sign(np.einsum("pi,pi->p", n, view))[:, None]
    flat = vals[:, 0] <= 0.5 * np.maximum(vals[:, 1], 1e-300)
    return np.where(flat[:, None], n, view)


def plane_warps(camera: FramingCamera, uv_ref: np.ndarray, R_ref: np.ndarray, C_ref: np.ndarray,
                R_t: np.ndarray, C_t: np.ndarray, X: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Warp from anchor pixels to target pixels induced by the tangent plane of each point.

    The anchor rays through ``uv_ref`` and through pixels one step away meet the plane
    ``n . (P - X) = 0``; their projections in the target image give the 2 x 2 Jacobian
    ``d(uv_target) / d(uv_ref)`` by central differences.

    Parameters
    ----------
    camera : FramingCamera
        Camera model of both images.
    uv_ref : numpy.ndarray
        ``(m, 2)`` anchor keypoints (px).
    R_ref, C_ref, R_t, C_t : numpy.ndarray
        ``(m, 3, 3)`` world -> camera rotations and ``(m, 3)`` centres of the anchor and the
        target image of each observation.
    X, n : numpy.ndarray
        ``(m, 3)`` point and unit normal.

    Returns
    -------
    numpy.ndarray
        ``(m, 2, 2)`` warps; identity where a ray misses the plane.
    """
    out = np.empty((len(uv_ref), 2, 2))
    for j, d in enumerate(((1.0, 0.0), (0.0, 1.0))):
        pts = []
        for s in (-1.0, 1.0):
            uv = uv_ref + s * np.asarray(d)
            ray = np.einsum("mji,mj->mi", R_ref, camera.pixel_rays(uv[:, 0], uv[:, 1]))
            with np.errstate(divide="ignore", invalid="ignore"):
                lam = np.einsum("mi,mi->m", n, X - C_ref) / np.einsum("mi,mi->m", n, ray)
            P = C_ref + lam[:, None] * ray
            Xc = np.einsum("mij,mj->mi", R_t, P - C_t)
            pts.append(camera.project(Xc))
        out[:, :, j] = (pts[1] - pts[0]) / 2.0
    bad = ~np.all(np.isfinite(out), axis=(1, 2))
    out[bad] = np.eye(2)
    return out


def refine_model(model: SparseModel, load: Callable[[str], np.ndarray], camera: FramingCamera,
                 opt: RefineOptions | None = None, progress: bool = True) -> tuple[pd.DataFrame, dict]:
    """Measure every non-anchor observation of every track again by LSM.

    Parameters
    ----------
    model : SparseModel
        COLMAP model (:func:`~asteroid_colmap.model_io.read_model`).
    load : callable
        ``load(image_name)`` returns the image as a 2-D array in the orientation COLMAP saw
        (e.g. the flipped FITS data, :func:`~asteroid_colmap.preprocess.load_image`).
    camera : FramingCamera
        Camera model of every image.
    opt : RefineOptions, optional
        Settings.
    progress : bool
        Show progress bars.

    Returns
    -------
    obs : pandas.DataFrame
        ``model.observations`` with ``anchor`` (bool), the refined ``u``, ``v`` (anchors and
        failures unchanged), ``u_sift``, ``v_sift``, ``lsm_shift_px``, ``lsm_corr``,
        ``refined`` (LSM accepted the measurement) and ``keep`` (anchors and accepted
        measurements, or every observation with ``keep_unrefined``; points with fewer than
        two kept observations are not kept at all).
    stats : dict
        ``num_points``, ``num_observations``, ``num_measured``, ``num_accepted``,
        ``num_points_kept``, ``num_kept_unrefined``, ``median_shift_px``, ``p90_shift_px``,
        ``median_corr`` and ``options``.
    """
    opt = opt or RefineOptions()
    lo = opt.lsm
    obs = model.observations.copy()
    images = model.images.set_index("image_id")
    pts = model.points.set_index("point3d_id")
    X_all = pts[["x", "y", "z"]].to_numpy(float)
    pidx = pd.Series(np.arange(len(pts)), index=pts.index)
    obs["p"] = pidx.loc[obs.point3d_id].to_numpy()
    C = np.stack(images.loc[obs.image_id, "center"].to_numpy())
    R = np.stack(images.loc[obs.image_id, "R"].to_numpy())
    Xo = X_all[obs.p]

    mean_c = np.zeros_like(X_all)
    np.add.at(mean_c, obs.p.to_numpy(), C)
    mean_c /= np.bincount(obs.p, minlength=len(X_all))[:, None].clip(min=1)
    normals = point_normals(X_all, mean_c, opt.neighbours)
    view = C - Xo
    cos_e = np.einsum("mi,mi->m", normals[obs.p], view) / np.linalg.norm(view, axis=1)
    obs["cos_e"] = cos_e
    anchor_row = obs.sort_values(["p", "cos_e"], ascending=[True, False]).drop_duplicates("p")
    obs["anchor"] = False
    obs.loc[anchor_row.index, "anchor"] = True
    ref_of_point = pd.Series(anchor_row.index.to_numpy(), index=anchor_row.p.to_numpy())

    # anchor windows, one image at a time
    N = (2 * lo.half_px + 1) ** 2
    T = np.full((len(X_all), N), np.nan, np.float32)
    names = images["name"]
    for image_id, grp in tqdm(anchor_row.groupby("image_id"), desc="refine: anchors",
                              unit="img", disable=not progress):
        S = SplineImage(load(names.loc[image_id]))
        T[grp.p.to_numpy()] = templates(S, grp[["u", "v"]].to_numpy(), lo.half_px)

    obs["u_sift"], obs["v_sift"] = obs.u, obs.v
    obs["lsm_shift_px"], obs["lsm_corr"] = np.nan, np.nan
    ok_all = obs.anchor.to_numpy().copy()
    meas = obs[~obs.anchor]
    for image_id, grp in tqdm(meas.groupby("image_id"), desc="refine: LSM", unit="img",
                              disable=not progress):
        S = SplineImage(load(names.loc[image_id]))
        for s0 in range(0, len(grp), opt.batch):
            g = grp.iloc[s0:s0 + opt.batch]
            ri = ref_of_point.loc[g.p].to_numpy()
            ref = obs.loc[ri]
            rows = obs.index.get_indexer(g.index)
            refrows = obs.index.get_indexer(ri)
            A0 = plane_warps(camera, ref[["u", "v"]].to_numpy(), R[refrows], C[refrows],
                             R[rows], C[rows], Xo[rows], normals[g.p.to_numpy()])
            res = lsm(S, T[g.p.to_numpy()], g[["u", "v"]].to_numpy(), A0, lo)
            obs.loc[g.index, "lsm_shift_px"] = res["shift"]
            obs.loc[g.index, "lsm_corr"] = res["corr"]
            ok = res["ok"]
            obs.loc[g.index[ok], "u"] = res["uv"][ok, 0]
            obs.loc[g.index[ok], "v"] = res["uv"][ok, 1]
            ok_all[rows[ok]] = True
    # a point needs its anchor and one accepted measurement
    obs["refined"] = ok_all & ~obs.anchor.to_numpy()
    obs["keep"] = True if opt.keep_unrefined else ok_all
    n_kept = obs.groupby("p").keep.transform("sum")
    obs["keep"] &= n_kept >= 2
    acc = obs[~obs.anchor & obs.keep]
    stats = {
        "num_points": int(len(X_all)),
        "num_observations": int(len(obs)),
        "num_measured": int((~obs.anchor).sum()),
        "num_accepted": int((~obs.anchor & ok_all).sum()),
        "num_points_kept": int(obs[obs.keep].p.nunique()),
        "num_kept_unrefined": int((obs.keep & ~obs.anchor & ~obs.refined).sum()),
        "median_shift_px": float(acc.lsm_shift_px.median()) if len(acc) else None,
        "p90_shift_px": float(acc.lsm_shift_px.quantile(0.9)) if len(acc) else None,
        "median_corr": float(acc.lsm_corr.median()) if len(acc) else None,
        "options": asdict(opt),
    }
    log.info("refine: %d of %d measurements accepted (%.1f%%), median shift %.3f px; %d of %d "
             "points kept", stats["num_accepted"], stats["num_measured"],
             100 * stats["num_accepted"] / max(stats["num_measured"], 1),
             stats["median_shift_px"] or float("nan"), stats["num_points_kept"],
             stats["num_points"])
    return obs.drop(columns=["p", "cos_e"]), stats


def write_refined_model(src_dir: str | Path, obs: pd.DataFrame, model: SparseModel,
                        out_dir: str | Path) -> Path:
    """Write a COLMAP TXT model with the refined keypoints and tracks of :func:`refine_model`.

    Keypoints of observations that are not kept lose their 3-D point (``POINT3D_ID = -1``);
    the poses, cameras and the other keypoints are copied from ``src_dir``.

    Parameters
    ----------
    src_dir : str or pathlib.Path
        TXT model that was refined.
    obs : pandas.DataFrame
        First output of :func:`refine_model`.
    model : SparseModel
        The same model, as read.
    out_dir : str or pathlib.Path
        Output directory (created).

    Returns
    -------
    pathlib.Path
        ``out_dir``.
    """
    src, out = Path(src_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cameras.txt").write_text((src / "cameras.txt").read_text())
    _, kps = read_images(src / "images.txt")
    kps = {k: v.copy() for k, v in kps.items()}
    for image_id, g in obs.groupby("image_id"):
        k = kps[image_id]
        i = g.point2d_idx.to_numpy()
        k[i, 0], k[i, 1] = g.u.to_numpy(), g.v.to_numpy()
        k[i[~g.keep.to_numpy()], 2] = -1
    with open(out / "images.txt", "w") as fh:
        for r in model.images.itertuples(index=False):
            fh.write(" ".join([str(r.image_id), *(repr(float(v)) for v in
                                                   (r.qw, r.qx, r.qy, r.qz, r.tx, r.ty, r.tz)),
                               str(r.camera_id), r.name]) + "\n")
            k = kps[r.image_id]
            fh.write(" ".join(f"{x!r} {y!r} {int(p)}" for x, y, p in
                              zip(k[:, 0].tolist(), k[:, 1].tolist(), k[:, 2].tolist())) + "\n")
    kept = obs[obs.keep]
    pts = model.points.set_index("point3d_id")
    with open(out / "points3D.txt", "w") as fh:
        for pid, g in kept.groupby("point3d_id"):
            p = pts.loc[pid]
            track = " ".join(f"{a} {b}" for a, b in zip(g.image_id, g.point2d_idx))
            fh.write(f"{pid} {float(p.x)!r} {float(p.y)!r} {float(p.z)!r} {int(p.r)} {int(p.g)} "
                     f"{int(p.b)} {float(p.error)!r} {track}\n")
    return out
