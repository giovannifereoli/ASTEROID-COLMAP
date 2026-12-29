"""FITS -> COLMAP-ready 8-bit PNGs and feature masks, with an image-orientation check.

COLMAP's camera frame is x right / y down (row index) / z forward. For the label attitude
(J2000 -> DAWN_FC2) to be directly comparable with COLMAP's poses - and for the model not to
come out mirrored - the PNG rows/columns must follow the IK sample/line axes. Rather than
trusting the display conventions, :func:`detect_flip` renders the lit reference ellipsoid
from each label's geometry and picks the array flip whose body silhouette matches best.

Images are read by :func:`load_image`: FITS (Dawn FC, Hera AFC), PDS4 labels of binary
arrays (:mod:`~asteroid_colmap.pds4`), or ordinary 8/16-bit PNG and TIFF files.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from PIL import Image
from scipy import ndimage
from tqdm import tqdm

from .camera import FramingCamera
from .config import Body
from .geometry import quat_to_matrix, ray_ellipsoid
from .metadata import label_geometry

log = logging.getLogger(__name__)

FLIPS = ("none", "ud", "lr", "rot180")
# with the four transposed orientations, for cameras whose axis convention is not known
ALL_FLIPS = FLIPS + ("transpose", "rot90", "rot270", "transverse")
COMPONENTS = ("largest", "predicted")


def load_fits(path: str | Path) -> np.ndarray:
    """First 2-D image HDU of a FITS file, in stored row order.

    Parameters
    ----------
    path : str or pathlib.Path
        FITS file.

    Returns
    -------
    numpy.ndarray
        ``float32`` image, NaN set to 0 and infinities clipped to finite values
        (:func:`numpy.nan_to_num`).

    Raises
    ------
    ValueError
        If the file has no 2-D HDU.
    """
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None and np.ndim(hdu.data) == 2:
                return np.nan_to_num(np.asarray(hdu.data, dtype=np.float32))
    raise ValueError(f"no 2-D image in {path}")


def load_image(path: str | Path) -> np.ndarray:
    """Image array of a FITS file, a PDS4 label or a PNG/TIFF/JPEG file, in stored order.

    Parameters
    ----------
    path : str or pathlib.Path
        ``.xml`` / ``.lblx``: PDS4 label, read with :func:`~asteroid_colmap.pds4.read_image`;
        ``.png``, ``.tif``, ``.tiff``, ``.jpg``, ``.jpeg``: read with Pillow (colour images
        are averaged to grey); anything else is read as FITS (:func:`load_fits`).

    Returns
    -------
    numpy.ndarray
        ``float32`` 2-D image without NaN or infinities.
    """
    suffix = Path(path).suffix.lower()
    if suffix in (".xml", ".lblx"):
        from .pds4 import read_image

        img = read_image(path)
    elif suffix in (".png", ".tif", ".tiff", ".jpg", ".jpeg"):
        with Image.open(path) as im:
            img = np.asarray(im, dtype=np.float32)
        if img.ndim == 3:
            img = img[..., :3].mean(axis=-1)
    else:
        return load_fits(path)
    return np.nan_to_num(np.asarray(img, dtype=np.float32))


def apply_flip(img: np.ndarray, flip: str) -> np.ndarray:
    """Flip an image array.

    Parameters
    ----------
    img : numpy.ndarray
        2-D image.
    flip : str
        One of :data:`ALL_FLIPS`: ``"none"``, ``"ud"`` (rows reversed), ``"lr"`` (columns
        reversed), ``"rot180"`` (both), ``"transpose"`` (rows and columns swapped),
        ``"rot90"`` / ``"rot270"`` (:func:`numpy.rot90` with ``k = 1`` / ``k = 3``, i.e.
        counter-clockwise / clockwise as displayed) or ``"transverse"`` (transpose of the
        180-degree rotation).

    Returns
    -------
    numpy.ndarray
        A flipped view of ``img`` (no copy).

    Raises
    ------
    ValueError
        If ``flip`` is not in :data:`ALL_FLIPS`.
    """
    if flip not in ALL_FLIPS:
        raise ValueError(f"flip must be one of {ALL_FLIPS}")
    return {"none": img, "ud": img[::-1], "lr": img[:, ::-1], "rot180": img[::-1, ::-1],
            "transpose": img.T, "rot90": np.rot90(img, 1), "rot270": np.rot90(img, 3),
            "transverse": img[::-1, ::-1].T}[flip]


def stored_index(row, col, flip: str, shape: tuple[int, int]):
    """Stored-array indices of a pixel of the flipped image (inverse of :func:`apply_flip`).

    Parameters
    ----------
    row, col : array_like
        Row and column in the flipped image (0-based, may be fractional).
    flip : str
        The flip that was applied (:data:`ALL_FLIPS`).
    shape : tuple of int
        ``(height, width)`` of the flipped image.

    Returns
    -------
    tuple of numpy.ndarray
        ``(row, col)`` of the same pixel in the array as stored, so that
        ``apply_flip(img, flip)[r, c] == img[stored_index(r, c, flip, shape)]``.
    """
    r, c = np.asarray(row, float), np.asarray(col, float)
    H, W = shape
    return {"none": (r, c), "ud": (H - 1 - r, c), "lr": (r, W - 1 - c),
            "rot180": (H - 1 - r, W - 1 - c), "transpose": (c, r), "rot90": (c, H - 1 - r),
            "rot270": (W - 1 - c, r), "transverse": (W - 1 - c, H - 1 - r)}[flip]


def body_mask(img: np.ndarray, rel_threshold: float = 0.06,
              predicted: np.ndarray | None = None, step: int = 4) -> np.ndarray:
    """Mask of the illuminated body.

    Keeps the pixels brighter than ``rel_threshold`` times the 99.5th percentile, then one
    connected component, with its holes filled: the largest one, or, with ``predicted``,
    the one that covers most of the predicted lit target (the largest if none does). The
    second rule picks a small target such as Dimorphos when a larger body shares the frame.

    Parameters
    ----------
    img : numpy.ndarray
        2-D image.
    rel_threshold : float
        Threshold as a fraction of the 99.5th percentile.
    predicted : numpy.ndarray, optional
        Boolean lit-target mask on the decimated grid of :func:`sample_grid` with ``step``
        (:func:`predicted_lit_mask`).
    step : int
        Decimation of ``predicted`` (px).

    Returns
    -------
    numpy.ndarray
        Boolean mask, same shape as ``img``.
    """
    bright = np.percentile(img, 99.5)
    mask = img > rel_threshold * bright
    labels, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
        keep = 1 + int(np.argmax(sizes))
        if predicted is not None:
            rows = np.arange(step // 2, img.shape[0], step)[:predicted.shape[0]]
            cols = np.arange(step // 2, img.shape[1], step)[:predicted.shape[1]]
            lab = labels[np.ix_(rows, cols)][predicted[:len(rows), :len(cols)]]
            overlap = np.bincount(lab, minlength=n + 1)[1:]
            if overlap.max() > 0:
                keep = 1 + int(np.argmax(overlap))
        mask = labels == keep
    return ndimage.binary_fill_holes(mask)


def feature_mask(body: np.ndarray, erode_px: float = 8.0) -> np.ndarray:
    """Body mask shrunk by ``erode_px`` away from the limb and terminator.

    Where the body touches the frame edge the mask is not eroded, because the distance
    transform does not treat the edge as background.

    Parameters
    ----------
    body : numpy.ndarray
        Boolean body mask (:func:`body_mask`).
    erode_px : float
        Minimum distance to the nearest background pixel (px); ``<= 0`` disables the
        erosion.

    Returns
    -------
    numpy.ndarray
        Boolean mask of the pixels where COLMAP may detect features.
    """
    if erode_px <= 0:
        return body
    return ndimage.distance_transform_edt(body) > erode_px


def to_uint8(img: np.ndarray, body: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Linear stretch to 8 bits, from the sky level to the 99.8th percentile of the body.

    Parameters
    ----------
    img : numpy.ndarray
        2-D image.
    body : numpy.ndarray
        Boolean body mask; the sky level is the median outside it (0 if there is no sky).
    gamma : float
        Exponent applied after the stretch to [0, 1]; 1 keeps it linear.

    Returns
    -------
    numpy.ndarray
        ``uint8`` image.
    """
    lo = float(np.median(img[~body])) if (~body).any() else 0.0
    hi = float(np.percentile(img[body], 99.8)) if body.any() else float(img.max())
    out = np.clip((img - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    if gamma != 1.0:
        out = out**gamma
    return np.round(out * 255).astype(np.uint8)


def sample_grid(camera: FramingCamera, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Row and column indices of a decimated pixel grid, starting at ``step // 2``.

    Parameters
    ----------
    camera : FramingCamera
        Supplies the image size.
    step : int
        Decimation factor (px).

    Returns
    -------
    rows, cols : numpy.ndarray
        Integer indices.
    """
    return np.arange(step // 2, camera.height, step), np.arange(step // 2, camera.width, step)


def excluded_mask(row, body: Body, camera: FramingCamera, margin_px: float = 8.0) -> np.ndarray:
    """Pixels where another body (e.g. Dimorphos next to Didymos) is in front of the target.

    Uses the metadata columns ``excl{k}_x_km..excl{k}_z_km`` (spacecraft -> body ``k``,
    J2000) and ``excl{k}_radius_km`` written by :mod:`~asteroid_colmap.ingest`: each body
    is a sphere of that radius, and a pixel is excluded where its ray meets the sphere before
    the target ellipsoid (or misses the target). The mask is then grown by ``margin_px``.

    Parameters
    ----------
    row : pandas.Series or dict
        Metadata row.
    body : Body
        Target body.
    camera : FramingCamera
        Camera model.
    margin_px : float
        Growth of the excluded region (px), for the uncertainty of the predicted positions.

    Returns
    -------
    numpy.ndarray
        Boolean ``(height, width)`` mask in COLMAP pixel axes; all False when the row has no
        ``excl*`` columns.
    """
    out = np.zeros((camera.height, camera.width), bool)
    k = 0
    keys = list(row.keys()) if hasattr(row, "keys") else []
    if f"excl{k}_x_km" not in keys:
        return out
    U, V = np.meshgrid(np.arange(camera.width) + 0.5, np.arange(camera.height) + 0.5)
    rays_cam = camera.pixel_rays(U, V)
    g = label_geometry(row, body)
    rays_bf = rays_cam @ g["R_cam_from_bf"]
    pts, hit = ray_ellipsoid(g["sc_bf"], rays_bf, body.radii_km)
    depth = np.where(hit, np.linalg.norm(np.nan_to_num(pts) - g["sc_bf"], axis=-1), np.inf)
    R_cam = quat_to_matrix([row["qw"], row["qx"], row["qy"], row["qz"]])
    while f"excl{k}_x_km" in keys:
        v = np.array([row[f"excl{k}_x_km"], row[f"excl{k}_y_km"], row[f"excl{k}_z_km"]], float)
        r = float(row[f"excl{k}_radius_km"])
        k += 1
        if not (np.all(np.isfinite(v)) and np.isfinite(r)):
            continue
        c = R_cam @ v  # body centre in the camera frame
        b = rays_cam @ c
        disc = b * b - (c @ c - r * r)
        lam = np.where(disc > 0, b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
        out |= (disc > 0) & (lam > 0) & (lam < depth)
    if margin_px > 0 and out.any():
        out = ndimage.distance_transform_edt(~out) <= margin_px
    return out


def predicted_lit_mask(row, body: Body, camera: FramingCamera, step: int = 4) -> np.ndarray:
    """Lit part of the reference ellipsoid as seen with the label geometry.

    Rays through the centres of the :func:`sample_grid` pixels are intersected with the
    ellipsoid; a pixel counts as lit if its ray hits and the outward surface normal
    faces the Sun. Pixel axes are COLMAP's (x right, y down), i.e. the IK sample/line
    axes.

    Parameters
    ----------
    row : pandas.Series
        Metadata row (:func:`~asteroid_colmap.metadata.label_geometry` inputs).
    body : Body
        Target body (rotation model and ellipsoid).
    camera : FramingCamera
        Camera model.
    step : int
        Grid decimation (px).

    Returns
    -------
    numpy.ndarray
        Boolean mask on the decimated grid, ``(len(rows), len(cols))``.
    """
    rows, cols = sample_grid(camera, step)
    U, V = np.meshgrid(cols + 0.5, rows + 0.5)
    g = label_geometry(row, body)
    rays_bf = camera.pixel_rays(U, V) @ g["R_cam_from_bf"]  # row-vector form of R^T x
    pts, hit = ray_ellipsoid(g["sc_bf"], rays_bf, body.radii_km)
    normals = np.nan_to_num(pts) / np.square(body.radii_km)
    return hit & (normals @ g["sun_bf"] > 0)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boolean masks; 0 when both are empty."""
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def orientation_scores(
    meta: pd.DataFrame, body: Body, camera: FramingCamera, n_samples: int = 12, step: int = 4,
    rel_threshold: float = 0.06, flips: tuple[str, ...] = FLIPS, component: str = "largest",
) -> pd.DataFrame:
    """Silhouette agreement for every candidate flip on a sample of images.

    For ``n_samples`` images spread evenly over ``meta``, the observed body mask of each
    flipped image array is compared with :func:`predicted_lit_mask`. Flips that change the
    image shape to something other than the camera's are skipped.

    Parameters
    ----------
    meta : pandas.DataFrame
        Image metadata, with ``fit_path``.
    body : Body
        Target body.
    camera : FramingCamera
        Camera model.
    n_samples : int
        Number of images to test.
    step : int
        Grid decimation (px) for the comparison.
    rel_threshold : float
        Passed to :func:`body_mask`.
    flips : tuple of str
        Candidate flips (:data:`FLIPS` or :data:`ALL_FLIPS`).
    component : str
        ``"largest"`` or ``"predicted"``, see :func:`body_mask`.

    Returns
    -------
    pandas.DataFrame
        One row per image and flip: ``image``, ``flip`` and ``iou``.
    """
    idx = np.unique(np.linspace(0, len(meta) - 1, min(n_samples, len(meta))).round().astype(int))
    rows, cols = sample_grid(camera, step)
    records = []
    for i in idx:
        r = meta.iloc[i]
        pred = predicted_lit_mask(r, body, camera, step)
        img = load_image(r["fit_path"])
        for flip in flips:
            flipped = apply_flip(img, flip)
            if flipped.shape != (camera.height, camera.width):
                continue
            hint = pred if component == "predicted" else None
            obs = body_mask(flipped, rel_threshold, hint, step)[np.ix_(rows, cols)]
            records.append({"image": r["image"], "flip": flip, "iou": _iou(obs, pred)})
    return pd.DataFrame(records)


def detect_flip(meta, body, camera, **kw) -> tuple[str, pd.DataFrame]:
    """Choose the array flip whose silhouettes best match the label geometry.

    Logs the mean IoU of every flip, and warns if the best mean is below 0.5 or beats
    the runner-up by less than 0.03 (see the figure ``plots/03_orientation_check``).

    Parameters
    ----------
    meta, body, camera
        See :func:`orientation_scores`.
    **kw
        Passed to :func:`orientation_scores`.

    Returns
    -------
    flip : str
        The flip with the highest mean IoU.
    scores : pandas.DataFrame
        Output of :func:`orientation_scores`.
    """
    scores = orientation_scores(meta, body, camera, **kw)
    if scores.empty:
        raise RuntimeError("no candidate flip gives the camera's image size")
    mean = scores.groupby("flip")["iou"].mean().sort_values(ascending=False)
    best = str(mean.index[0])
    log.info("orientation check (mean IoU): %s", ", ".join(f"{k}={v:.3f}" for k, v in mean.items()))
    if mean.iloc[0] < 0.5 or (len(mean) > 1 and mean.iloc[0] - mean.iloc[1] < 0.03):
        log.warning("orientation check is ambiguous - inspect plots/03_orientation_check.pdf "
                    "(asteroid-colmap plot) or pass --flip")
    return best, scores


def prepare(
    meta: pd.DataFrame,
    images_dir: Path,
    masks_dir: Path,
    body: Body,
    camera: FramingCamera,
    flip: str = "auto",
    erode_px: float = 8.0,
    rel_threshold: float = 0.06,
    gamma: float = 1.0,
    flips: tuple[str, ...] = FLIPS,
    component: str = "largest",
) -> dict:
    """Write the COLMAP input images and feature masks.

    Each image is flipped, stretched to 8 bits and written as ``images_dir/<image>``; its
    feature mask is written as ``masks_dir/<image>.png``, the name COLMAP expects for
    ``ImageReader.mask_path``. Where the metadata list other bodies (``excl*`` columns,
    :func:`excluded_mask`), the pixels they cover are removed from the feature mask.

    Parameters
    ----------
    meta : pandas.DataFrame
        Image metadata, with ``image`` and ``fit_path``.
    images_dir, masks_dir : pathlib.Path
        Output directories; created if needed.
    body : Body
        Target body, for the orientation check.
    camera : FramingCamera
        Camera model; every image must match its size.
    flip : str
        One of :data:`FLIPS`, or ``"auto"`` to run :func:`detect_flip`.
    erode_px : float
        Mask erosion (px), see :func:`feature_mask`.
    rel_threshold : float
        Body threshold, see :func:`body_mask`.
    gamma : float
        Stretch exponent, see :func:`to_uint8`.
    flips : tuple of str
        Candidates of the orientation check (``flip="auto"``).
    component : str
        Target component of :func:`body_mask`: ``"largest"`` or ``"predicted"``.

    Returns
    -------
    dict
        ``flip`` (the one applied), ``erode_px``, ``rel_threshold``, ``gamma``,
        ``component``, ``orientation_scores`` (list of records, or ``None`` if ``flip`` was
        given) and ``images`` (per image: ``image``, ``body_fraction``,
        ``feature_fraction``, ``excluded_fraction``).

    Raises
    ------
    ValueError
        If an image does not have the camera's size.
    """
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    scores = None
    if component not in COMPONENTS:
        raise ValueError(f"component must be one of {COMPONENTS}")
    if flip == "auto":
        flip, scores = detect_flip(meta, body, camera, rel_threshold=rel_threshold, flips=flips,
                                   component=component)
    stats = []
    for _, r in tqdm(meta.iterrows(), total=len(meta), desc="prepare", unit="img"):
        img = apply_flip(load_image(r["fit_path"]), flip)
        if img.shape != (camera.height, camera.width):
            raise ValueError(f"{r['image']}: shape {img.shape} does not match the camera model")
        hint = predicted_lit_mask(r, body, camera) if component == "predicted" else None
        body_px = body_mask(img, rel_threshold, hint)
        keep = feature_mask(body_px, erode_px)
        other = excluded_mask(r, body, camera, margin_px=max(erode_px, 0.0))
        keep &= ~other
        Image.fromarray(to_uint8(img, body_px & ~other, gamma)).save(images_dir / r["image"])
        Image.fromarray((keep * 255).astype(np.uint8)).save(masks_dir / f"{r['image']}.png")
        stats.append({"image": r["image"], "body_fraction": float(body_px.mean()),
                      "feature_fraction": float(keep.mean()),
                      "excluded_fraction": float(other.mean())})
    return {
        "flip": flip,
        "erode_px": erode_px,
        "rel_threshold": rel_threshold,
        "gamma": gamma,
        "component": component,
        "orientation_scores": None if scores is None else scores.to_dict(orient="records"),
        "images": stats,
    }
