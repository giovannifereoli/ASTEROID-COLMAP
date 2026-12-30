"""Metadata of local images whose pose comes from SPICE (Hera AFC and similar).

:func:`find_products` collects the images under some folders: PDS4 products (XML label and
binary or FITS data, :mod:`~asteroid_colmap.pds4`), plain FITS files, and PNG/TIFF/JPEG files.
:func:`build_spice_metadata` gives each one a time (from the PDS4 label, the FITS header, or
a CSV), the camera (from the label text, the header or the file name), and the geometry from
the loaded SPICE kernels (:func:`~asteroid_colmap.spice.image_geometry`); the result has the
columns of ``metadata.csv`` that the rest of the pipeline reads, so ``prepare``,
``reconstruct``, ``catalog``, ``templates``, ``match`` and ``pose`` work unchanged.

The times CSV (``--times``) has a ``file`` column (file name or stem) and a ``utc`` column
(ISO, mid-exposure), and optionally ``camera`` (``hera_afc1`` / ``hera_afc2``); it overrides
the time and the camera found in the files, and is the only time source of PNG/TIFF/JPEG
images.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from .camera import SPICE_FRAMES, get_camera
from .config import Dataset

log = logging.getLogger(__name__)

FITS_SUFFIXES = (".fits", ".fit", ".fts")
PLAIN_SUFFIXES = (".png", ".tif", ".tiff", ".jpg", ".jpeg")
_FITS_TIME_KEYS = ("DATE-OBS", "DATE_OBS", "DATE-BEG", "DATE-STA", "OBS_DATE", "UTC_OBS", "STARTIME")
_FITS_EXP_KEYS = ("EXPTIME", "EXPOSURE", "EXP_TIME", "XPOSURE", "EXPOSURE_TIME")


def camera_hint(text: str) -> str | None:
    """``"hera_afc1"`` / ``"hera_afc2"`` when ``text`` names one AFC (and not both), else None."""
    found = {m for m in re.findall(r"AFC[\s_\-]?([12])(?!\d)", str(text).upper())}
    return f"hera_afc{found.pop()}" if len(found) == 1 else None


def _fits_info(path: Path) -> dict:
    """Time, exposure and camera hint from a FITS primary header (missing values are None)."""
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        h = hdul[0].header
        for hdu in hdul[1:]:  # images in an extension: merge its header
            if hdu.header.get("NAXIS", 0) >= 2:
                h = h.copy()
                h.update(hdu.header)
                break
    t = next((str(h[k]) for k in _FITS_TIME_KEYS if k in h and str(h[k]).strip()), None)
    exp = next((float(h[k]) for k in _FITS_EXP_KEYS if k in h), None)
    exp_ms = None if exp is None else exp * 1000.0  # FITS standard: seconds
    start = None
    if t:
        from .pds4 import parse_time

        start = parse_time(t if "T" in t else t.replace(" ", "T"))
    mid = start + dt.timedelta(milliseconds=exp_ms / 2) if (start and exp_ms) else start
    text = " ".join(str(h.get(k, "")) for k in ("INSTRUME", "DETECTOR", "CAMERA", "TELESCOP",
                                                    "INSTRUMENT", "ORIGIN"))
    return {"mid": mid, "exposure_ms": exp_ms, "hint": camera_hint(text)}


def find_products(dirs) -> list[dict]:
    """Image products under some folders (recursively).

    Parameters
    ----------
    dirs : iterable of str or pathlib.Path
        Folders (or single files).

    Returns
    -------
    list of dict
        Per product: ``path`` (what :func:`~asteroid_colmap.preprocess.load_image` reads:
        the PDS4 label of a binary array, else the FITS or picture file), ``label`` (PDS4
        label or None), ``mid`` (time or None), ``exposure_ms``, ``hint`` (camera key or
        None) and ``id`` (PDS4 logical identifier or the file stem). Data files that a PDS4
        label points to are listed once, through the label.
    """
    from .pds4 import read_label

    files = []
    for d in dirs:
        d = Path(d)
        files += [d] if d.is_file() else sorted(p for p in d.rglob("*") if p.is_file())
    out, used = [], set()
    for lab in (f for f in files if f.suffix.lower() in (".xml", ".lblx")):
        try:
            info = read_label(lab)
        except (ValueError, ET.ParseError, TypeError):
            continue  # collection or bundle labels, browse products, ...
        if info["file"] is None or not Path(info["file"]).exists():
            log.warning("%s: data file %s not found", lab, info["file"])
            continue
        used.add(Path(info["file"]).resolve())
        hint = camera_hint(info["instrument_text"]) or camera_hint(lab.name)
        out.append({"path": Path(info["file"]) if info["is_fits"] else lab, "label": lab,
                    "mid": info["mid"], "exposure_ms": info["exposure_ms"], "hint": hint,
                    "id": info["lid"] or lab.stem})
    for f in files:
        suf = f.suffix.lower()
        if f.resolve() in used or suf not in FITS_SUFFIXES + PLAIN_SUFFIXES:
            continue
        rec = {"path": f, "label": None, "mid": None, "exposure_ms": None,
               "hint": camera_hint(f.name), "id": f.stem}
        if suf in FITS_SUFFIXES:
            try:
                fi = _fits_info(f)
            except OSError as exc:
                log.warning("%s: %s", f, exc)
                continue
            rec.update(mid=fi["mid"], exposure_ms=fi["exposure_ms"], hint=fi["hint"] or rec["hint"])
        out.append(rec)
    return out


def read_times(path: str | Path) -> pd.DataFrame:
    """A times CSV (module docstring), indexed by file name and by stem.

    Returns
    -------
    pandas.DataFrame
        Columns ``utc`` (datetime) and ``camera`` (or None), index ``key``.
    """
    df = pd.read_csv(path)
    col = "file" if "file" in df.columns else "image" if "image" in df.columns else None
    if col is None or "utc" not in df.columns:
        raise ValueError(f"{path} needs a 'file' (or 'image') column and a 'utc' column")
    df["utc"] = pd.to_datetime(df["utc"].astype(str).str.rstrip("Z"))
    if "camera" not in df.columns:
        df["camera"] = None
    names = df[col].astype(str).map(lambda s: Path(s).name)
    stems = names.map(lambda s: Path(s).stem)
    both = pd.concat([df.assign(key=names), df.assign(key=stems)]).drop_duplicates("key")
    return both.set_index("key")[["utc", "camera"]]


def _sequences(times: pd.Series, gap_hours: float) -> pd.Series:
    """Sequence name of each time: a new sequence starts after a gap of ``gap_hours``."""
    order = times.sort_values()
    new = order.diff().dt.total_seconds().fillna(np.inf) > gap_hours * 3600.0
    start = order.where(new).ffill()
    return start.dt.strftime("%Y%m%dT%H%M").reindex(times.index)


def build_spice_metadata(dirs, dataset: Dataset, metakernel: str | Path, camera_key: str | None = None,
                         times_csv: str | Path | None = None, abcorr: str = "LT+S",
                         time_offset_s: float = 0.0, sequence_gap_hours: float = 2.0,
                         out_csv: Path | None = None) -> pd.DataFrame:
    """Metadata table of local images with SPICE geometry.

    Parameters
    ----------
    dirs : iterable of str or pathlib.Path
        Folders with the images (:func:`find_products`).
    dataset : Dataset
        A ``"spice"`` dataset (target body, observer, bodies to mask).
    metakernel : str or pathlib.Path
        SPICE metakernel to load (:func:`~asteroid_colmap.spice.download_kernels`).
    camera_key : str, optional
        Camera of the run (default ``dataset.camera``); images that name the other camera
        are skipped.
    times_csv : str or pathlib.Path, optional
        Times (and cameras) that override the files' own (:func:`read_times`).
    abcorr : str
        SPICE aberration correction for the target and the Sun.
    time_offset_s : float
        Added to every time (e.g. half the exposure when the source gives the start).
    sequence_gap_hours : float
        A gap this long starts a new ``sequence``.
    out_csv : pathlib.Path, optional
        If given, the table is also written there.

    Returns
    -------
    pandas.DataFrame
        One row per image with the target in the field of view, sorted by ``utc``:
        ``image`` (PNG name), ``fit_path`` (what is read), ``lbl_path``, ``sequence``,
        ``observation_id``, ``filter`` (0), ``camera``, ``exposure_ms`` and the columns of
        :func:`~asteroid_colmap.spice.image_geometry`.

    Raises
    ------
    FileNotFoundError
        If no usable image is found.
    """
    from .spice import image_geometry, load_kernels

    camera_key = camera_key or dataset.camera
    camera = get_camera(camera_key)
    frame = SPICE_FRAMES[camera_key]
    times = read_times(times_csv) if times_csv else None
    products = find_products(dirs)
    if not products:
        raise FileNotFoundError(f"no PDS4, FITS or image files under {list(map(str, dirs))}")
    load_kernels(metakernel)
    half_fov = np.degrees(np.arctan(np.hypot(camera.width, camera.height) / 2 / camera.fx))
    rows, skipped = [], {"no time": 0, "other camera": 0, "no geometry": 0, "target not in view": 0}
    for p in products:
        path = Path(p["path"])
        mid, hint = p["mid"], p["hint"]
        if times is not None:
            for key in (path.name, path.stem, Path(p["label"]).name if p["label"] else None,
                        Path(p["label"]).stem if p["label"] else None):
                if key is not None and key in times.index:
                    mid = times.loc[key, "utc"].to_pydatetime()
                    hint = times.loc[key, "camera"] or hint
                    break
        if mid is None:
            skipped["no time"] += 1
            log.warning("%s: no time (give it in --times)", path.name)
            continue
        if hint is not None and hint != camera_key:
            skipped["other camera"] += 1
            continue
        mid = mid + dt.timedelta(seconds=time_offset_s)
        try:
            geo = image_geometry(mid, dataset.body, camera, frame, dataset.observer,
                                 dataset.exclude_bodies, abcorr)
        except Exception as exc:  # noqa: BLE001 - SPICE errors: missing coverage etc.
            skipped["no geometry"] += 1
            log.warning("%s at %s: no SPICE geometry (%s)", path.name, mid,
                        str(exc).strip().splitlines()[0][:160])
            continue
        ang_radius = np.degrees(np.arcsin(min(1.0, max(dataset.body.radii_km) / geo["range_km"])))
        if geo["target_offset_deg"] > half_fov + ang_radius:
            skipped["target not in view"] += 1
            continue
        stem = path.stem if p["label"] is None else Path(p["label"]).stem
        rows.append({"image": stem + ".png", "fit_path": str(path),
                     "lbl_path": str(p["label"] or ""), "observation_id": p["id"],
                     "filter": 0, "camera": camera_key, "exposure_ms": p["exposure_ms"], **geo})
    if not rows:
        raise FileNotFoundError(f"no usable image ({skipped})")
    df = pd.DataFrame(rows)
    dup = df.image.duplicated(keep=False)
    if dup.any():  # same stem in several folders
        df.loc[dup, "image"] = [f"{Path(n).stem}_{k}.png" for k, n in enumerate(df.image[dup])]
    df.insert(3, "sequence", _sequences(pd.to_datetime(df.utc), sequence_gap_hours))
    df = df.sort_values("utc").reset_index(drop=True)
    log.info("%d images of %s with %s (%s)", len(df), dataset.body.name, camera.name,
             ", ".join(f"{k}: {v} skipped" for k, v in skipped.items() if v) or "none skipped")
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df
