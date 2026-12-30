"""SPICE kernels and per-image geometry, for images whose labels do not carry the pose.

Hera AFC products give the time and the camera; the spacecraft position, the camera attitude,
the Sun and the body orientation come from the ESA SPICE kernels
(https://www.cosmos.esa.int/web/spice/spice-for-hera):

* :func:`download_kernels` fetches the kernels a mission metakernel lists (e.g.
  ``hera_ops.tm``), skipping what this package does not need (shape models, cubesats,
  other instruments; optionally kernels whose file-name date range misses the images), and
  writes a local metakernel;
* :func:`image_geometry` computes, for one image time, the metadata columns that
  :func:`~asteroid_colmap.metadata.label_geometry` reads, plus the body orientation
  ``bf_qw..bf_qz`` and the other bodies to mask (``excl*``).

The geometry needs ``spiceypy`` (``pip install asteroid-colmap[hera]``); the kernel download and
the metakernel parser do not.

Conventions: the quaternions are scalar-first with :func:`~asteroid_colmap.geometry.quat_to_matrix`
giving the J2000 -> frame rotation, the same as the Dawn PDS labels (and as SPICE ``m2q``).
The target is seen with light time and stellar aberration (``LT+S``, as the camera sees it),
and the body orientation is taken at the light-time corrected epoch.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from pathlib import Path

import numpy as np

from .camera import FramingCamera
from .config import Body
from .geometry import cart_to_latlonr, ellipsoid_radius, matrix_to_quat, ray_ellipsoid

log = logging.getLogger(__name__)

# kernel paths skipped by default: large or irrelevant to the AFC and the Didymos system
DEFAULT_SKIP = (r"/dsk/", r"juventas", r"milani", r"hera_sa_", r"estrack", r"earth_",
                r"earthfixed", r"mar\d{3}", r"deimos", r"phobos", r"/ik/(?!hera_afc)")


# --------------------------------------------------------------------------- kernels

def parse_text_kernel(text: str) -> dict[str, list]:
    """Variables of a SPICE text kernel (``\\begindata`` blocks), as lists.

    Handles ``=`` and ``+=``, scalar and parenthesised values, quoted strings (with ``''``
    escapes) and numbers with ``D`` exponents. String continuation (``+``) is not joined.

    Parameters
    ----------
    text : str
        Kernel text.

    Returns
    -------
    dict of str to list
        Variable name -> list of str and float values.
    """
    data, on = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("\\begindata"):
            on = True
        elif s.startswith("\\begintext"):
            on = False
        elif on:
            data.append(line)
    body = "\n".join(data)
    assign = re.compile(r"([A-Za-z_][\w\-/.]*)\s*(\+?=)\s*(\((?:'(?:[^']|'')*'|[^)'])*\)|'(?:[^']|'')*'|\S+)")
    value = re.compile(r"'((?:[^']|'')*)'|([-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?)")
    out: dict[str, list] = {}
    for name, op, raw in assign.findall(body):
        vals = []
        for sval, num in value.findall(raw):
            if sval or (not num):
                vals.append(sval.replace("''", "'"))
            else:
                vals.append(float(num.replace("D", "E").replace("d", "e")))
        if op == "+=":
            out.setdefault(name, []).extend(vals)
        else:
            out[name] = vals
    return out


def metakernel_files(text: str) -> list[str]:
    """Kernel paths of a metakernel, with its ``PATH_SYMBOLS`` left unexpanded.

    Parameters
    ----------
    text : str
        Metakernel text.

    Returns
    -------
    list of str
        ``KERNELS_TO_LOAD`` entries, e.g. ``"$KERNELS/ck/hera_sc_meas_....bc"``.
    """
    return [str(v) for v in parse_text_kernel(text).get("KERNELS_TO_LOAD", [])]


_SIX = re.compile(r"(?<![0-9A-Za-z])(\d{6})(?=_)_(\d{6})(?![0-9])")


def file_date_range(name: str) -> tuple[dt.date, dt.date] | None:
    """Coverage ``(start, stop)`` encoded as ``_YYMMDD_YYMMDD`` in a kernel file name.

    Parameters
    ----------
    name : str
        File name, e.g. ``hera_sc_meas_261101_261105_s261102_v01.bc`` or
        ``didymos_fsp_000005_260630_270701_v01.bc`` (``000005`` is a version, not a date).

    Returns
    -------
    tuple of datetime.date or None
        The last pair of consecutive six-digit groups that are valid dates from 2010 on, in
        order; None if the name has none.
    """
    stem = Path(name).name
    found = None
    for i in range(len(stem)):
        m = _SIX.match(stem, i)
        if not m or (i and stem[i - 1].isalnum()):
            continue
        a, b = m.groups()
        try:
            d0 = dt.date(2000 + int(a[:2]), int(a[2:4]), int(a[4:]))
            d1 = dt.date(2000 + int(b[:2]), int(b[2:4]), int(b[4:]))
        except ValueError:
            continue
        if d0.year >= 2010 and d0 <= d1:
            found = (d0, d1)
    return found


def select_kernels(files: list[str], start: dt.date | None = None, stop: dt.date | None = None,
                   skip: tuple[str, ...] = DEFAULT_SKIP, keep_dsk: bool = False) -> list[str]:
    """Kernels of a metakernel that the AFC geometry needs.

    Parameters
    ----------
    files : list of str
        Metakernel entries (:func:`metakernel_files`).
    start, stop : datetime.date, optional
        Image date range; SPK and CK files whose file-name range (:func:`file_date_range`)
        misses it are skipped. Files without a date range are kept.
    skip : tuple of str
        Regular expressions of paths to skip.
    keep_dsk : bool
        Keep the shape models (``/dsk/``), which the package does not use.

    Returns
    -------
    list of str
        The entries kept, in metakernel order (the order matters for SPICE precedence).
    """
    pats = [re.compile(p) for p in skip if not (keep_dsk and p == r"/dsk/")]
    out = []
    for f in files:
        if any(p.search(f) for p in pats):
            continue
        rng = file_date_range(f) if re.search(r"/(spk|ck)/", f) else None
        if rng and start and rng[1] < start:
            continue
        if rng and stop and rng[0] > stop:
            continue
        out.append(f)
    return out


def write_metakernel(path: Path, root: Path, files: list[str], symbol: str = "KERNELS") -> Path:
    """Write a metakernel that loads ``files`` (``$SYMBOL/...``) from ``root``.

    Long paths are split with SPICE's ``+`` continuation, so roots with spaces or long
    folder names work.

    Parameters
    ----------
    path : pathlib.Path
        Metakernel to write.
    root : pathlib.Path
        Folder that ``$SYMBOL`` stands for.
    files : list of str
        Entries, ``$SYMBOL/sub/file``.
    symbol : str
        Path symbol.

    Returns
    -------
    pathlib.Path
        ``path``.
    """
    def chunks(s, n=70):
        parts = [s[i:i + n] for i in range(0, len(s), n)]
        return "\n".join(f"                          '{p}+'" for p in parts[:-1]) + \
            ("\n" if len(parts) > 1 else "") + f"                          '{parts[-1]}'"

    lines = ["KPL/MK", "", "Metakernel written by asteroid-colmap (spice.download_kernels).", "",
             "\\begindata", "", "   PATH_VALUES     = (", chunks(str(Path(root).resolve())), "   )",
             f"   PATH_SYMBOLS    = ( '{symbol}' )", "", "   KERNELS_TO_LOAD = ("]
    lines += [f"                       '{f}'" for f in files]
    lines += ["   )", "", "\\begintext", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def download_kernels(base_url: str, metakernel: str, out_dir: Path, start: dt.date | None = None,
                     stop: dt.date | None = None, keep_dsk: bool = False, dry_run: bool = False,
                     workers: int = 4) -> tuple[Path, list[str]]:
    """Download the kernels of a mission metakernel and write a local metakernel.

    Parameters
    ----------
    base_url : str
        The mission's ``kernels/`` URL, ending with ``/``.
    metakernel : str
        Metakernel file in ``base_url + "mk/"``, e.g. ``"hera_ops.tm"``.
    out_dir : pathlib.Path
        Local ``kernels/`` folder; files keep their sub-folders. Existing files are not
        downloaded again.
    start, stop : datetime.date, optional
        Image date range, see :func:`select_kernels`.
    keep_dsk : bool
        Also download the shape models.
    dry_run : bool
        Only list the files.
    workers : int
        Parallel downloads.

    Returns
    -------
    metakernel : pathlib.Path
        ``out_dir/mk/<name>_local.tm``.
    files : list of str
        The entries downloaded (or that would be, with ``dry_run``).
    """
    from concurrent.futures import ThreadPoolExecutor

    from .download import _fetch, make_session

    session = make_session()
    out_dir = Path(out_dir)
    mk_url = base_url + "mk/" + metakernel
    resp = session.get(mk_url, timeout=60)
    resp.raise_for_status()
    files = metakernel_files(resp.text)
    if not files:
        raise RuntimeError(f"{mk_url} lists no kernels")
    sel = select_kernels(files, start, stop, keep_dsk=keep_dsk)
    log.info("%s: %d kernels, %d needed", metakernel, len(files), len(sel))
    mk = out_dir / "mk" / (Path(metakernel).stem + "_local.tm")
    if dry_run:
        return mk, sel
    (out_dir / "mk").mkdir(parents=True, exist_ok=True)
    (out_dir / "mk" / metakernel).write_text(resp.text)
    rel = [f.split("/", 1)[1] if f.startswith("$") else f for f in sel]

    def get(r):
        dest = out_dir / r
        dest.parent.mkdir(parents=True, exist_ok=True)
        return _fetch(session, base_url + r, dest)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        fetched = list(pool.map(get, rel))
    log.info("downloaded %d new kernels to %s", sum(fetched), out_dir)
    return write_metakernel(mk, out_dir, [f"$KERNELS/{r}" for r in rel]), sel


# --------------------------------------------------------------------------- geometry

def _spice():
    try:
        import spiceypy
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("SPICE geometry needs spiceypy: pip install 'asteroid-colmap[hera]' "
                          "(or pip install spiceypy)") from exc
    return spiceypy


def load_kernels(metakernel: str | Path) -> None:
    """Load a metakernel into SPICE (``furnsh``), after clearing any loaded kernels.

    Parameters
    ----------
    metakernel : str or pathlib.Path
        Metakernel, e.g. the one :func:`download_kernels` wrote.
    """
    sp = _spice()
    sp.kclear()
    sp.furnsh(str(metakernel))


def body_radii_km(name: str) -> tuple[float, float, float] | None:
    """Radii of a body from the loaded PCK (``BODYnnn_RADII``), or None."""
    sp = _spice()
    try:
        return tuple(float(r) for r in sp.bodvrd(name, "RADII", 3)[1])
    except Exception:  # noqa: BLE001 - SPICE raises its own errors
        return None


def image_geometry(utc: str | dt.datetime, body: Body, camera: FramingCamera, camera_frame: str,
                   observer: str, exclude: tuple[str, ...] = (), abcorr: str = "LT+S") -> dict:
    """Metadata columns of one image from the loaded SPICE kernels.

    Parameters
    ----------
    utc : str or datetime.datetime
        Image time (UTC), ideally mid-exposure.
    body : Body
        Target, with :attr:`~asteroid_colmap.config.Body.naif_name` and
        :attr:`~asteroid_colmap.config.Body.spice_frame`.
    camera : FramingCamera
        Camera model, for the pixel scale.
    camera_frame : str
        SPICE frame of the camera, e.g. ``"HERA_AFC-1"``.
    observer : str
        SPICE name of the spacecraft, e.g. ``"HERA"``.
    exclude : tuple of str
        Other bodies to mask (``excl{k}_*`` columns: spacecraft -> body in J2000 and the
        largest radius from the PCK).
    abcorr : str
        Aberration correction of the target and Sun positions.

    Returns
    -------
    dict
        ``utc``; the camera quaternion ``qw..qz`` (J2000 -> camera); ``sc2tgt_*_km``,
        ``sc2sun_*_km`` (J2000); ``bf_qw..bf_qz`` (J2000 -> body-fixed); ``sc_bf_*_km``;
        ``range_km``, ``altitude_km``, ``subsc_lat_deg``, ``subsc_lon_deg``,
        ``subsolar_lat_deg``, ``subsolar_lon_deg``, ``phase_deg``, boresight ``ra_deg`` and
        ``dec_deg``; where the boresight meets the ellipsoid ``center_lat_deg``,
        ``center_lon_deg``, ``incidence_deg``, ``emission_deg`` and ``pixel_scale_km``
        (NaN otherwise); ``target_offset_deg`` (target centre from the boresight);
        ``subsc_lat_model_deg``/``subsc_lon_model_deg`` (the same as ``subsc_*``) and
        ``rotation_model_check_deg``: the angle by which :class:`Body`'s own rotation model
        moves the spacecraft relative to SPICE (NaN for placeholder models).
    """
    sp = _spice()
    if body.naif_name is None or body.spice_frame is None:
        raise ValueError(f"{body.name} has no SPICE name/frame in its preset")
    if isinstance(utc, dt.datetime):
        utc = utc.isoformat()
    et = sp.str2et(str(utc))
    tgt, lt = sp.spkpos(body.naif_name, et, "J2000", abcorr, observer)
    tgt = np.asarray(tgt, float)
    sun, _ = sp.spkpos("SUN", et, "J2000", abcorr, observer)
    sun = np.asarray(sun, float)
    R_cam = np.asarray(sp.pxform("J2000", camera_frame, et))
    R_bf = np.asarray(sp.pxform("J2000", body.spice_frame, et - lt))
    sc_bf = R_bf @ -tgt
    sun_dir_bf = R_bf @ ((sun - tgt) / np.linalg.norm(sun - tgt))
    lat, lon, rng = (float(v[0]) for v in cart_to_latlonr(sc_bf))
    slat, slon, _ = (float(v[0]) for v in cart_to_latlonr(sun_dir_bf))
    up = sc_bf / rng
    rec = {"utc": _iso_ms(sp.et2utc(et, "ISOC", 3))}
    rec.update(dict(zip(("qw", "qx", "qy", "qz"), matrix_to_quat(R_cam))))
    rec.update(dict(zip(("sc2tgt_x_km", "sc2tgt_y_km", "sc2tgt_z_km"), tgt)))
    rec.update(dict(zip(("sc2sun_x_km", "sc2sun_y_km", "sc2sun_z_km"), sun)))
    rec.update(dict(zip(("bf_qw", "bf_qx", "bf_qy", "bf_qz"), matrix_to_quat(R_bf))))
    rec.update(dict(zip(("sc_bf_x_km", "sc_bf_y_km", "sc_bf_z_km"), sc_bf)))
    bore = R_cam.T @ np.array([0.0, 0.0, 1.0])
    rec.update({
        "range_km": rng,
        "altitude_km": rng - float(ellipsoid_radius(lat, lon, body.radii_km)),
        "subsc_lat_deg": lat, "subsc_lon_deg": lon,
        "subsolar_lat_deg": slat, "subsolar_lon_deg": slon,
        "phase_deg": float(np.degrees(np.arccos(np.clip(up @ sun_dir_bf, -1, 1)))),
        "ra_deg": float(np.degrees(np.arctan2(bore[1], bore[0])) % 360.0),
        "dec_deg": float(np.degrees(np.arcsin(np.clip(bore[2], -1, 1)))),
        "target_offset_deg": float(np.degrees(np.arccos(np.clip(bore @ tgt / np.linalg.norm(tgt), -1, 1)))),
        "subsc_lat_model_deg": lat, "subsc_lon_model_deg": lon,
    })
    pt, hit = ray_ellipsoid(sc_bf, R_bf @ bore, body.radii_km)
    if hit:
        n = pt / np.square(body.radii_km)
        n /= np.linalg.norm(n)
        clat, clon, _ = (float(v[0]) for v in cart_to_latlonr(pt))
        d = np.linalg.norm(pt - sc_bf)
        rec.update({"center_lat_deg": clat, "center_lon_deg": clon,
                    "incidence_deg": float(np.degrees(np.arccos(np.clip(n @ sun_dir_bf, -1, 1)))),
                    "emission_deg": float(np.degrees(np.arccos(np.clip(n @ (sc_bf - pt) / d, -1, 1)))),
                    "pixel_scale_km": float(d * camera.ifov_rad)})
    else:
        rec.update({k: np.nan for k in ("center_lat_deg", "center_lon_deg", "incidence_deg",
                                        "emission_deg", "pixel_scale_km")})
    if body.rotation_is_approximate:
        rec["rotation_model_check_deg"] = np.nan
    else:
        from .geometry import body_from_j2000

        t = dt.datetime.fromisoformat(rec["utc"])
        m = body_from_j2000(body, t) @ -tgt
        rec["rotation_model_check_deg"] = float(np.degrees(np.arccos(np.clip(
            m @ sc_bf / (np.linalg.norm(m) * rng), -1, 1))))
    for k, name in enumerate(exclude):
        v, _ = sp.spkpos(name, et, "J2000", abcorr, observer)
        radii = body_radii_km(name)
        rec[f"excl{k}_name"] = name
        rec.update(dict(zip((f"excl{k}_x_km", f"excl{k}_y_km", f"excl{k}_z_km"), np.asarray(v, float))))
        rec[f"excl{k}_radius_km"] = max(radii) if radii else np.nan
    return rec


def _iso_ms(s: str) -> str:
    """SPICE ``ISOC`` time (``YYYY-MM-DDTHH:MM:SS.fff``) as used in ``metadata.csv``."""
    return dt.datetime.fromisoformat(s).isoformat(timespec="milliseconds")
