"""Minimal reader of PDS4 image products (XML label + data file), e.g. Hera AFC images.

Only what the pipeline needs is read: the 2-D image array (``Array_2D_Image``, ``Array_2D``
or an ``Array_3D_Image`` with one band) of a binary or FITS data file, the observation time
(``start_date_time`` / ``stop_date_time``), the logical identifier, and text hints of the
instrument (to tell AFC-1 from AFC-2). Namespaces are ignored, so mission dictionaries do not
matter. PDS4 arrays are stored "last index fastest" (row-major): the first axis is the line,
the second the sample.
"""

from __future__ import annotations

import datetime as dt
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# PDS4 Element_Array data_type -> numpy dtype
DTYPES = {
    "UnsignedByte": "u1", "SignedByte": "i1",
    "UnsignedMSB2": ">u2", "UnsignedLSB2": "<u2", "SignedMSB2": ">i2", "SignedLSB2": "<i2",
    "UnsignedMSB4": ">u4", "UnsignedLSB4": "<u4", "SignedMSB4": ">i4", "SignedLSB4": "<i4",
    "UnsignedMSB8": ">u8", "UnsignedLSB8": "<u8", "SignedMSB8": ">i8", "SignedLSB8": "<i8",
    "IEEE754MSBSingle": ">f4", "IEEE754LSBSingle": "<f4",
    "IEEE754MSBDouble": ">f8", "IEEE754LSBDouble": "<f8",
}
_ARRAYS = ("Array_2D_Image", "Array_2D", "Array_3D_Image", "Array_3D", "Array_2D_Map")


def _local(tag: str) -> str:
    """Tag without its ``{namespace}``."""
    return tag.rsplit("}", 1)[-1]


def _find(el, name: str):
    """First descendant with local tag ``name`` (or None)."""
    for e in el.iter():
        if _local(e.tag) == name:
            return e
    return None


def _text(el, name: str) -> str | None:
    e = _find(el, name)
    return e.text.strip() if e is not None and e.text else None


def parse_time(s: str) -> dt.datetime:
    """PDS4 date-time (``YYYY-MM-DDTHH:MM:SS[.fff]Z`` or day-of-year) as naive UTC."""
    s = s.strip().rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%jT%H:%M:%S.%f", "%Y-%jT%H:%M:%S"):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            pass
    return dt.datetime.fromisoformat(s)


def read_label(path: str | Path) -> dict:
    """Key fields of a PDS4 label.

    Parameters
    ----------
    path : str or pathlib.Path
        XML label.

    Returns
    -------
    dict
        ``lid``, ``start``, ``stop`` (datetimes or None), ``mid`` (their midpoint, or the
        start), ``exposure_ms`` (from an element named like ``exposure_duration``, or the
        stop - start difference), ``target``, ``instrument_text`` (names of the observing
        system components and the label's text, upper case, for instrument hints),
        ``file`` (path of the data file next to the label), ``array`` (``offset``,
        ``shape``, ``dtype``, ``scale``, ``value_offset`` of the first image array) and
        ``is_fits``.

    Raises
    ------
    ValueError
        If the label has no file area with an image array.
    """
    path = Path(path)
    root = ET.parse(path).getroot()
    start, stop = _text(root, "start_date_time"), _text(root, "stop_date_time")
    start = parse_time(start) if start else None
    stop = parse_time(stop) if stop else None
    exp = None
    for e in root.iter():
        t = _local(e.tag).lower()
        if "exposure" in t and "duration" in t and e.text and e.text.strip():
            try:
                v = float(e.text)
            except ValueError:
                continue
            unit = (e.get("unit") or "s").lower()
            exp = v * {"ms": 1.0, "s": 1000.0, "sec": 1000.0, "us": 1e-3, "microseconds": 1e-3,
                       "milliseconds": 1.0, "seconds": 1000.0}.get(unit, 1000.0)
            break
    if exp is None and start and stop:
        exp = (stop - start).total_seconds() * 1000.0
    mid = start + (stop - start) / 2 if (start and stop and stop >= start) else start
    names = [e.text.strip() for e in root.iter() if _local(e.tag) == "name" and e.text]
    text = " ".join(names + [ET.tostring(root, encoding="unicode", method="text")]).upper()

    fao = None
    for e in root.iter():
        if _local(e.tag) == "File_Area_Observational" and any(_find(e, a) is not None for a in _ARRAYS):
            fao = e
            break
    if fao is None:
        raise ValueError(f"{path}: no File_Area_Observational with an image array")
    fname = _text(fao, "file_name")
    arr = next(_find(fao, a) for a in _ARRAYS if _find(fao, a) is not None)
    off = _find(arr, "offset")
    axes = sorted(((int(_text(ax, "sequence_number")), int(_text(ax, "elements")))
                   for ax in arr.iter() if _local(ax.tag) == "Axis_Array"))
    ea = _find(arr, "Element_Array")
    dtype = DTYPES.get(_text(ea, "data_type") or "", None) if ea is not None else None
    scale = _text(ea, "scaling_factor") if ea is not None else None
    voff = _text(ea, "value_offset") if ea is not None else None
    return {
        "lid": _text(root, "logical_identifier"),
        "start": start, "stop": stop, "mid": mid, "exposure_ms": exp,
        "target": _text(tid if (tid := _find(root, "Target_Identification")) is not None
                        else root, "name"),
        "instrument_text": text,
        "file": path.parent / fname if fname else None,
        "is_fits": bool(fname and re.search(r"\.(fits?|fts)$", fname, re.I)),
        "array": {"offset": int(off.text) if off is not None else 0,
                  "shape": tuple(n for _, n in axes), "dtype": dtype,
                  "scale": float(scale) if scale else 1.0,
                  "value_offset": float(voff) if voff else 0.0},
    }


def read_image(path: str | Path) -> np.ndarray:
    """The 2-D image of a PDS4 product, scaled to physical values.

    Parameters
    ----------
    path : str or pathlib.Path
        XML label.

    Returns
    -------
    numpy.ndarray
        ``float32`` image in stored order (line, sample); a 3-D array must have one band.

    Raises
    ------
    ValueError
        If the array is not an image, or its data type is unknown.
    """
    lab = read_label(path)
    a = lab["array"]
    if lab["is_fits"]:
        from .preprocess import load_fits

        return load_fits(lab["file"])
    if a["dtype"] is None:
        raise ValueError(f"{path}: unsupported or missing data_type")
    count = int(np.prod(a["shape"]))
    with open(lab["file"], "rb") as fh:
        fh.seek(a["offset"])
        data = np.frombuffer(fh.read(count * np.dtype(a["dtype"]).itemsize), dtype=a["dtype"])
    img = data.reshape(a["shape"]).astype(np.float64) * a["scale"] + a["value_offset"]
    img = np.squeeze(img)
    if img.ndim != 2:
        raise ValueError(f"{path}: array of shape {a['shape']} is not a single image")
    return img.astype(np.float32)
