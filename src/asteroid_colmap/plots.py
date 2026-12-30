"""Figures for every pipeline stage (written to ``<workdir>/plots``).

Every public ``plot_*`` function draws one figure, saves it in :attr:`Workspace.plots` as a
vector PDF (the ``formats=`` keyword of every figure function adds a PNG preview or selects
other formats) and returns its path. The figures follow the house style of
:mod:`~asteroid_colmap.figstyle`, which is applied with :func:`matplotlib.pyplot.rc_context`
inside each call, so importing this module or calling a plot function never changes global
matplotlib settings, which keeps notebooks clean. The backend is not forced either: the
command-line interface selects ``Agg`` itself.

Figures
-------
01 montage, 02 geometry, 03 orientation check, 04 features, 05 co-visibility,
06 alignment, 07 globe views, 08 landmark maps, 09 quality, 10 radius vs latitude,
11 landmark chips, plus ``pointcloud.html`` (interactive, needs plotly).

Navigation figures
------------------
Written by :func:`make_navigation_plots` for an NCC matching run on new images
(``<workdir>/navigation/<name>/plots``): 01 matches in one image, 02 maplet / template /
image chips, 03 pointing error and fit residuals, 04 correction, residuals and counts per
image, 05 relative pose (:mod:`~asteroid_colmap.pose`). These functions take the run's tables
and an output directory, not a workspace.

Style
-----
The "MCMC journal look" of the figure style guide shared by the author's MCMC, visual
odometry and cylindrical-harmonics repositories; :mod:`~asteroid_colmap.figstyle` is its
Appendix A, verbatim.

* Every figure is drawn at its printed width, the ``new-aiaa`` text width
  (:data:`WIDTH`, 6.50 in) or a fraction of it, and then cropped to exactly that width
  (:func:`~asteroid_colmap.figstyle.fit_width`), so 6-8 pt text prints at 6-8 pt.
* Text is Computer Modern (CMU Serif), labels are Title Case with the unit in brackets.
* Okabe-Ito colours have one job each across all figures (:data:`ROLE`): blue for what is
  measured or estimated, vermillion for the a priori (label) prediction, green for the
  COLMAP reconstruction, grey for rejected points and context. Grades are blue, green and
  orange. Magnitudes use viridis, signed heights RdBu_r with symmetric limits, images grey.
* Keys sit above the data and have no frame, markers have white edges, axes have no top or
  right spine, ticks point inward, and only value axes and maps get a faint grid.
* PDFs are vector with TrueType fonts; dense scatters and images are rasterised at 600 dpi.
  PNG previews, when asked for, are written at :data:`PNG_DPI`.

Lengths are in km, or in m for bodies smaller than :data:`SMALL_BODY_KM` (Didymos,
Dimorphos) and for position errors below 0.5 km.
"""

from __future__ import annotations

import contextvars
import functools
import logging
from pathlib import Path

import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator, StrMethodFormatter
from PIL import Image

from .camera import get_camera
from .catalog import GRADES
from .config import Dataset
from .geometry import ellipsoid_radius, latlon_to_unit
from .metadata import load_metadata
from .workspace import Workspace

# figstyle sets the shared rcParams when it is imported; importing it inside rc_context
# undoes that at once, and each figure function applies FIG.STYLE inside its own call
with matplotlib.rc_context():
    from . import figstyle as FIG

log = logging.getLogger(__name__)


class _QuietCMU(logging.Filter):
    """Drop font-manager notes that CMU Serif has weight 500 where 400 was asked for.

    The CMU regular face declares a medium weight, so matplotlib logs a note for every
    text size; the face it falls back to is the right one.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Keep every record except the CMU weight note."""
        return "for CMU Serif, now using" not in record.getMessage()


logging.getLogger("matplotlib.font_manager").addFilter(_QuietCMU())

WIDTH = FIG.AIAA_TW
"""Printed width of a full-width figure (in): the ``new-aiaa`` journal text width."""
PNG_DPI = 300
"""Resolution of the PNG previews (dots per inch); the PDFs rasterise at 600 dpi."""
SMALL_BODY_KM = 5.0
"""Bodies with a mean radius below this (km) have their heights drawn in metres."""

ROLE = {"measured": FIG.BLUE, "predicted": FIG.VERMILLION, "colmap": FIG.GREEN,
        "rejected": FIG.GREY}
"""Fixed colour of each role in every figure (the style guide's ``CASE_COLOR``)."""
GRADE_COLORS = {"A": FIG.BLUE, "B": FIG.GREEN, "C": FIG.ORANGE}
SEQUENTIAL = matplotlib.colormaps[FIG.CMAP_SEQ]
# viridis without its palest yellow, for small marks drawn on the white surface
SEQUENTIAL_MARKS = LinearSegmentedColormap.from_list("viridis_marks",
                                                     SEQUENTIAL(np.linspace(0.0, 0.88, 256)))
DIVERGING = matplotlib.colormaps[FIG.CMAP_DIV]
REF = "0.35"  # reference lines (zero lines, thresholds)
HALO = [pe.withStroke(linewidth=1.6, foreground="w")]

_FORMATS: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "formats", default=("pdf",))


def _check_formats(formats) -> tuple[str, ...]:
    """Normalise ``formats`` (``"pdf"``, ``".png"``, ...) to a non-empty tuple of extensions."""
    out = tuple(dict.fromkeys(str(f).lower().lstrip(".") for f in formats))
    if not out:
        raise ValueError("formats must name at least one file format, e.g. ('pdf', 'png')")
    return out


def _styled(func):
    """Run a plotting function inside ``plt.rc_context`` with :data:`figstyle.STYLE`.

    The wrapped function also takes a keyword ``formats`` (default ``("pdf",)``), the
    file formats :func:`_save` writes during the call, including the calls it makes itself.

    Parameters
    ----------
    func : callable
        Function that creates, saves and closes its figures.

    Returns
    -------
    callable
        Wrapped function with the same docstring.
    """
    @functools.wraps(func)
    def wrapper(*args, formats=None, **kwargs):
        """Call ``func`` with the house style active and the requested formats."""
        token = _FORMATS.set(_check_formats(formats)) if formats is not None else None
        try:
            with plt.rc_context(FIG.STYLE):
                return func(*args, **kwargs)
        finally:
            if token is not None:
                _FORMATS.reset(token)
    return wrapper


def _save(fig, path: Path, width: float | None = None) -> Path:
    """Crop a figure to its printed width, write every requested format and close it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure.
    path : pathlib.Path
        Output path; its suffix is replaced by each format's.
    width : float, optional
        Printed width (in); defaults to :data:`WIDTH`.

    Returns
    -------
    pathlib.Path
        The PNG, or the first format written when no PNG was asked for.
    """
    FIG.fit_width(fig, width or WIDTH)
    path = Path(path)
    written = []
    for fmt in _FORMATS.get():
        p = path.with_suffix("." + fmt)
        kw = {"dpi": PNG_DPI} if fmt in ("png", "jpg", "jpeg", "tif", "tiff") else {}
        if FIG.save(fig, p, bbox_inches="tight", **kw):
            written.append(p)
            log.info("wrote %s", p)
    plt.close(fig)
    if not written:
        raise OSError(f"could not write {path.with_suffix('')}.*")
    return next((p for p in written if p.suffix == ".png"), written[0])


# ---------------------------------------------------------------- small helpers

def _seq_colors(sequences) -> dict[str, str]:
    """Assign a colour of the shared cycle to each sequence, in fixed order.

    Parameters
    ----------
    sequences : iterable of str
        Sequence names in display order (for example ``RC3``, ``RC3B``).

    Returns
    -------
    dict
        ``{sequence: colour}``: blue, vermillion, green, purple, orange, sky blue, then
        near-black, repeating after seven sequences.
    """
    names = list(sequences)
    return dict(zip(names, FIG.palette(len(names))))


def _legend_handles(colors: dict[str, str], marker="o", labels: dict[str, str] | None = None):
    """Build legend proxies for a ``{name: colour}`` mapping.

    Parameters
    ----------
    colors : dict
        ``{name: colour}``, in legend order.
    marker : str or None
        Marker of each proxy; ``None`` draws a line instead.
    labels : dict, optional
        ``{name: label text}``; defaults to the names themselves.

    Returns
    -------
    list of matplotlib.lines.Line2D
    """
    labels = labels or {}
    if marker is None:
        return [Line2D([], [], color=c, lw=1.2, label=labels.get(s, s)) for s, c in colors.items()]
    return [Line2D([], [], ls="none", marker=marker, ms=4.5, label=labels.get(s, s),
                   **FIG.marker(c)) for s, c in colors.items()]


def _time_col(df: pd.DataFrame) -> str:
    """Name of the timestamp column: ``time`` (metadata) or ``utc`` (cameras.csv)."""
    return "time" if "time" in df else "utc"


def _lon_col(df: pd.DataFrame) -> str:
    """Sub-spacecraft longitude column: the rotation-model one when present."""
    return "subsc_lon_model_deg" if "subsc_lon_model_deg" in df else "subsc_lon_deg"


def _hours_since_start(df: pd.DataFrame, time_col: str | None = None) -> pd.Series:
    """Elapsed time of each row since the first image of its sequence.

    Parameters
    ----------
    df : pandas.DataFrame
        Table with a ``sequence`` column and a timestamp column.
    time_col : str, optional
        Timestamp column; defaults to :func:`_time_col`.

    Returns
    -------
    pandas.Series
        Hours since the sequence start, aligned with ``df``.
    """
    t = pd.to_datetime(df[time_col or _time_col(df)])
    return (t - t.groupby(df["sequence"]).transform("min")).dt.total_seconds() / 3600.0


def _seq_labels(df: pd.DataFrame, time_col: str | None = None) -> dict[str, str]:
    """Legend labels that name each sequence and its start time.

    Parameters
    ----------
    df : pandas.DataFrame
        Table with a ``sequence`` column and a timestamp column.
    time_col : str, optional
        Timestamp column; defaults to :func:`_time_col`.

    Returns
    -------
    dict
        ``{sequence: "RC3 (from 24 Jul 2011 06:00 UTC)"}``.
    """
    t = pd.to_datetime(df[time_col or _time_col(df)])
    t0 = t.groupby(df["sequence"], sort=False).min()
    return {s: f"{s} (from {v:%d %b %Y %H:%M} UTC)" for s, v in t0.items()}


def _break_wraps(x, y, jump: float = 180.0):
    """Insert NaN gaps where a longitude series wraps around 0/360°.

    Parameters
    ----------
    x, y : array_like
        Longitude (degrees) and the matching ordinate.
    jump : float
        Smallest step in ``x`` that counts as a wrap.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y)`` with NaN inserted before every wrap, so a line plot does not draw
        a segment across the whole map.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    cut = np.flatnonzero(np.abs(np.diff(x)) > jump) + 1
    return np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)


def _polar_night(subsolar_lat_deg) -> tuple[float, float] | None:
    """Latitude band that never sees the Sun during a full rotation.

    Parameters
    ----------
    subsolar_lat_deg : array_like
        Sub-solar latitudes of the images (degrees).

    Returns
    -------
    tuple of float or None
        ``(low, high)`` latitude limits in degrees, or ``None`` when the Sun is within 1°
        of the equator or no latitude is available.
    """
    s = np.asarray(subsolar_lat_deg, float)
    s = s[np.isfinite(s)]
    if s.size == 0 or abs(s.mean()) < 1.0:
        return None
    m = float(s.mean())
    return (90.0 + m, 90.0) if m < 0 else (-90.0, -90.0 + m)


def _unit_for_radius(radius_km: float | None) -> tuple[str, float]:
    """Length unit and factor from km: metres for bodies below :data:`SMALL_BODY_KM`."""
    small = radius_km is not None and np.isfinite(radius_km) and radius_km < SMALL_BODY_KM
    return ("m", 1e3) if small else ("km", 1.0)


def _unit_for_values(values_km, threshold_km: float = 0.5) -> tuple[str, float]:
    """Length unit and factor from km: metres when 90 % of ``|values|`` are below ``threshold_km``."""
    v = np.abs(np.asarray(values_km, float))
    v = v[np.isfinite(v)]
    return ("m", 1e3) if v.size and np.percentile(v, 90) < threshold_km else ("km", 1.0)


def _landmark_radius(lm: pd.DataFrame) -> float:
    """Median distance of the landmarks from the body centre (km)."""
    xyz = lm[["x_km", "y_km", "z_km"]].to_numpy(float)
    return float(np.nanmedian(np.linalg.norm(xyz, axis=1))) if len(xyz) else float("nan")


def _log_ticks(cb, vmin: float, vmax: float):
    """Put plain-number ticks (1, 2, 5, 10, ...) on a logarithmic colorbar.

    Parameters
    ----------
    cb : matplotlib.colorbar.Colorbar
        Colorbar whose long axis is logarithmic.
    vmin, vmax : float
        Data range of the colorbar; the tick density adapts to the number of decades.
    """
    decades = np.log10(max(vmax, 1e-9) / max(vmin, 1e-9))
    mantissas = (1, 2, 3, 5) if decades <= 1.5 else (1, 2, 5) if decades <= 2.2 else \
        (1, 3) if decades <= 3 else (1,)
    ticks = [m * 10.0 ** e for e in range(-2, 8) for m in mantissas]
    ticks = [t for t in ticks if vmin * 0.999 <= t <= vmax * 1.001]
    axis = cb.ax.yaxis if cb.orientation == "vertical" else cb.ax.xaxis
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(StrMethodFormatter("{x:,g}"))
    axis.set_minor_locator(NullLocator())


def _colorbar(fig, mappable, label: str, **kw):
    """Add a slim colour bar (0.4 pt outline, 6 pt ticks, 6.5 pt label); ``kw`` go to ``fig.colorbar``."""
    cb = fig.colorbar(mappable, **kw)
    cb.set_label(label, fontsize=FIG.FS_NOTE)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(which="both", direction="in", labelsize=FIG.FS_SMALL, width=0.4)
    cb.ax.minorticks_off()
    return cb


def _signed(x: float, fmt: str = "+.0f") -> str:
    """Format a signed number with a typographic minus sign (U+2212) instead of a hyphen."""
    return format(x, fmt).replace("-", "\u2212")


def _no_ticks(ax):
    """Remove all ticks and tick labels from an image panel."""
    ax.tick_params(which="both", left=False, right=False, top=False, bottom=False,
                   labelleft=False, labelbottom=False)
    ax.grid(False)


def _no_frame(ax):
    """Image panel without ticks or spines."""
    _no_ticks(ax)
    for s in ax.spines.values():
        s.set_visible(False)


def _no_minor(ax, axis: str = "both"):
    """Turn off the minor ticks of a categorical axis (``"x"``, ``"y"`` or ``"both"``)."""
    for name in ("x", "y") if axis == "both" else (axis,):
        getattr(ax, f"{name}axis").set_minor_locator(NullLocator())


def _value_grid(ax, axis: str = "y"):
    """Faint solid grid on the value axis, below the data (style rule 11)."""
    ax.grid(True, axis=axis, color="0.9", lw=0.4)
    ax.set_axisbelow(True)


def _title(ax, text: str, **kw):
    """Panel title at the left, at :data:`figstyle.FS_TEXT`."""
    kw.setdefault("fontsize", FIG.FS_TEXT)
    kw.setdefault("loc", "left")
    return ax.set_title(text, **kw)


def _key_columns(ax, labels, fontsize: float = FIG.FS_NOTE) -> int:
    """Most legend columns whose estimated width fits the width of ``ax``.

    Entries are about 0.42 em per character plus 0.3 in for the handle and the gaps, and
    the panel is taken 15 % wider than before the layout engine runs; columns are filled
    top to bottom, as matplotlib does.
    """
    labels = [str(t) for t in labels]
    if not labels:
        return 1
    width = 1.15 * ax.get_position().width * ax.figure.get_figwidth()
    entry = [0.42 * fontsize / 72 * max(len(line) for line in t.split("\n")) + 0.3 for t in labels]
    for ncol in range(len(labels), 1, -1):
        rows = int(np.ceil(len(labels) / ncol))
        cols = [entry[i:i + rows] for i in range(0, len(labels), rows)]
        if len(cols) == ncol and sum(max(c) for c in cols) <= width:
            return ncol
    return 1


def _title_and_key(ax, title: str, handles=None, labels=None, ncol: int | None = None,
                   **kw):
    """Panel title at the left, with the panel's key centred between it and the frame.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel.
    title : str
        Panel title.
    handles, labels : list, optional
        Legend entries; default: the labelled artists of ``ax``.
    ncol : int, optional
        Legend columns; default: all entries on one row.
    **kw
        Passed to :func:`figstyle.legend_above`.
    """
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    if labels is None:
        labels = [h.get_label() for h in handles]
    ncol = ncol or _key_columns(ax, labels)
    rows = int(np.ceil(len(handles) / ncol)) + sum(str(t).count("\n") for t in labels) // ncol
    kw.setdefault("fontsize", FIG.FS_NOTE)
    FIG.legend_above(ax, handles, labels, ncol=ncol, **kw)
    _title(ax, title, pad=6.0 + 10.5 * rows)


def _fig_key(fig, handles, labels=None, ncol: int | None = None, title: str | None = None,
             **kw):
    """Frameless key centred above all panels of a constrained-layout figure."""
    if labels is None:
        labels = [h.get_label() for h in handles]
    kw.setdefault("fontsize", FIG.FS_NOTE)
    return fig.legend(handles, labels, loc="outside upper center",
                      ncol=ncol or max(len(handles), 1),
                      frameon=False, title=title, title_fontsize=FIG.FS_NOTE,
                      handletextpad=0.5, columnspacing=1.2, **kw)


def _night_band(ax, night: tuple[float, float], x: float = 4.0):
    """Shade the polar-night latitude band of a map panel and label it at longitude ``x``."""
    ax.axhspan(*night, color=FIG.SPAN, lw=0, zorder=0)
    hemi = "north" if night[1] == 90 else "south"
    edge = night[0] if hemi == "north" else night[1]
    ax.text(x, np.mean(night), f"Polar Night ({hemi.title()} of {abs(edge):.0f}°"
            f"{'N' if hemi == 'north' else 'S'})", va="center", fontsize=FIG.FS_SMALL,
            style="italic", color=FIG.DARK, zorder=1)


def _map_axes(ax, title: str, night: tuple[float, float] | None, xstep: int = 60,
              ylabel: str = "Latitude  [deg]", grid_on_top: bool = True):
    """Format an equirectangular longitude/latitude panel and shade polar night."""
    if night:
        _night_band(ax, night)
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)
    ax.set_xticks(range(0, 361, xstep))
    ax.set_yticks(range(-90, 91, 30))
    if grid_on_top:  # a faint graticule over dense data (style recipe 7.9)
        ax.grid(True, color="0.25", lw=0.3, alpha=0.35)
        ax.set_axisbelow(False)
    else:
        ax.grid(True, color="0.88", lw=0.4)
        ax.set_axisbelow(True)
    ax.set_aspect("equal")
    ax.set_xlabel("East Longitude  [deg]")
    ax.set_ylabel(ylabel)
    _title(ax, title)


# ---------------------------------------------------------------- inputs & geometry

@_styled
def plot_montage(ws: Workspace, meta: pd.DataFrame, colors, n: int = 24, ncols: int = 8) -> Path:
    """Figure 01: a grid of prepared input images, evenly spaced in time.

    Parameters
    ----------
    ws : Workspace
        Workspace with prepared PNGs in ``ws.images``.
    meta : pandas.DataFrame
        Image metadata from :func:`~asteroid_colmap.metadata.load_metadata`.
    colors : dict
        ``{sequence: colour}`` from :func:`_seq_colors`.
    n : int
        Maximum number of images shown.
    ncols : int
        Images per row.

    Returns
    -------
    pathlib.Path
        ``plots/01_montage.pdf`` (the PNG instead, when one is written).
    """
    idx = np.unique(np.linspace(0, len(meta) - 1, min(n, len(meta))).round().astype(int))
    ncols = min(ncols, len(idx))
    nrows = int(np.ceil(len(idx) / ncols))
    tile = WIDTH / ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(WIDTH, nrows * (tile + 0.2) + 0.3),
                             squeeze=False, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.005, h_pad=0.01, wspace=0.01, hspace=0.02)
    tcol, lcol = _time_col(meta), _lon_col(meta)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, idx):
        r = meta.iloc[i]
        ax.imshow(Image.open(ws.images / r["image"]), cmap=FIG.CMAP_IMG, vmin=0, vmax=255)
        ax.add_patch(Rectangle((0, 0.965), 1, 0.035, transform=ax.transAxes,
                               color=colors[r["sequence"]], lw=0))
        ax.set_title(f"{r['sequence']}  {pd.Timestamp(r[tcol]):%H:%M}\n"
                     f"{_signed(r['subsc_lat_deg'])}°, {r[lcol] % 360:.0f}°E",
                     fontsize=FIG.FS_SMALL, color=FIG.DARK, loc="center", pad=2, linespacing=1.1)
    labels = _seq_labels(meta, tcol)
    _fig_key(fig, _legend_handles(colors, marker="s", labels=labels),
             title=f"{len(idx)} of {len(meta)} Prepared Frames (8-Bit Stretch, Orientation-"
                   "Corrected); Titles: Sequence, UTC, Sub-Spacecraft Latitude and Longitude")
    return _save(fig, ws.plots / "01_montage.pdf")


@_styled
def plot_geometry(ws: Workspace, meta: pd.DataFrame, colors, body: str | None = None) -> Path:
    """Figure 02: sub-spacecraft ground track, range and phase angle.

    The left panel maps the sub-spacecraft point of every image on a latitude/longitude
    grid and shades the polar-night band; the right panels show range and phase against
    hours since the start of each sequence, so the sequences overlay. The key gives, per
    sequence, its start time and its latitude, phase and time span.

    Parameters
    ----------
    ws : Workspace
        Output workspace.
    meta : pandas.DataFrame
        Image metadata (:func:`~asteroid_colmap.metadata.load_metadata`) or the catalog's
        ``cameras.csv``. Needs ``sequence``, ``time`` or ``utc``, ``subsc_lat_deg``,
        ``subsc_lon_model_deg`` or ``subsc_lon_deg``, ``range_km`` and ``phase_deg``; the
        polar-night band is drawn only when ``subsolar_lat_deg`` is present.
    colors : dict
        ``{sequence: colour}`` from :func:`_seq_colors`.
    body : str, optional
        Target name for panel (b).

    Returns
    -------
    pathlib.Path
        ``plots/02_geometry.pdf`` (the PNG instead, when one is written).
    """
    tcol = _time_col(meta)
    m = meta.assign(hours=_hours_since_start(meta, tcol), lon=meta[_lon_col(meta)] % 360)
    m = m.sort_values(["sequence", tcol])
    fig = plt.figure(figsize=(WIDTH, 3.15), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.04)
    gs = fig.add_gridspec(2, 2, width_ratios=(1.85, 1))
    ax_t = fig.add_subplot(gs[:, 0])
    ax_r = fig.add_subplot(gs[0, 1])
    ax_p = fig.add_subplot(gs[1, 1], sharex=ax_r)

    night = _polar_night(meta["subsolar_lat_deg"]) if "subsolar_lat_deg" in meta else None
    labels = _seq_labels(m, tcol)
    for seq, grp in m.groupby("sequence", sort=False):
        c = colors[seq]
        x, y = _break_wraps(grp["lon"], grp["subsc_lat_deg"])
        ax_t.plot(x, y, "-", color=c, lw=0.8, zorder=2)
        ax_t.plot(grp["lon"], grp["subsc_lat_deg"], "o", ms=2.6, zorder=3,
                  **FIG.marker(c))
        for ax, col in ((ax_r, "range_km"), (ax_p, "phase_deg")):
            ax.plot(grp["hours"], grp[col], "-o", lw=0.8, ms=2.6, **FIG.marker(c))
        lat, ph = grp["subsc_lat_deg"], grp["phase_deg"]
        labels[seq] += (f": {_signed(lat.min())}° to {_signed(lat.max())}° Latitude, "
                        f"{ph.min():.0f}–{ph.max():.0f}° Phase, {grp['hours'].max():.1f} h")
    _map_axes(ax_t, "(a) Sub-Spacecraft Point", night, xstep=30,
              ylabel="Planetocentric Latitude  [deg]", grid_on_top=False)
    _title(ax_r, f"(b) Range to {body or 'the Body'} Centre")
    _title(ax_p, "(c) Phase Angle")
    ax_r.set_ylabel("Range  [km]")
    ax_p.set_ylabel("Phase  [deg]")
    ax_r.tick_params(labelbottom=False)
    ax_p.set_xlabel("Hours Since Sequence Start  [h]")
    for ax in (ax_r, ax_p):
        _value_grid(ax)
    _fig_key(fig, _legend_handles(colors, labels=labels), ncol=1,
             title=f"{len(m)} Images from {m.range_km.min():,.0f}–{m.range_km.max():,.0f} km")
    return _save(fig, ws.plots / "02_geometry.pdf")


@_styled
def plot_orientation(ws: Workspace, ds: Dataset, meta: pd.DataFrame, prep: dict) -> Path | None:
    """Figure 03: observed body silhouettes against the label-predicted lit ellipsoid.

    Three images (first, middle, last) show the observed body mask and the silhouette
    predicted from the label geometry; a bar chart ranks the candidate array flips by
    mean silhouette IoU.

    Parameters
    ----------
    ws : Workspace
        Workspace with prepared PNGs.
    ds : Dataset
        Dataset definition (camera and body).
    meta : pandas.DataFrame
        Image metadata with ``fit_path``.
    prep : dict
        Contents of ``prepare.json`` (``flip``, ``rel_threshold``, ``orientation_scores``
        and, when the target is picked by overlap, ``component``).

    Returns
    -------
    pathlib.Path
        ``plots/03_orientation_check.pdf`` (the PNG instead, when one is written).
    """
    from .preprocess import ALL_FLIPS, apply_flip, body_mask, load_image, predicted_lit_mask

    scores = pd.DataFrame(prep.get("orientation_scores") or [])
    cam = get_camera(ds.camera)
    picks = list(dict.fromkeys([0, len(meta) // 2, len(meta) - 1]))
    tcol = _time_col(meta)
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.05), layout="constrained",
                             width_ratios=[1, 1, 1, 1.1])
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.03)
    by_overlap = prep.get("component") == "predicted"
    for k, ax in enumerate(axes[:3]):
        if k >= len(picks):
            ax.axis("off")
            continue
        r = meta.iloc[picks[k]]
        img = apply_flip(load_image(r["fit_path"]), prep["flip"])
        ax.imshow(np.array(Image.open(ws.images / r["image"])), cmap=FIG.CMAP_IMG)
        pred = predicted_lit_mask(r, ds.body, cam, step=2)
        ext = (0, cam.width, cam.height, 0)
        mask = body_mask(img, prep["rel_threshold"], predicted=pred if by_overlap else None,
                         step=2)
        ax.contour(mask.astype(float), levels=[0.5], colors=[ROLE["measured"]], linewidths=0.9)
        ax.contour(pred.astype(float), levels=[0.5], colors=[ROLE["predicted"]], linewidths=0.9,
                   linestyles="--", extent=ext, origin="upper")
        _title(ax, f"({'abc'[k]}) {r['sequence']} {pd.Timestamp(r[tcol]):%d %b %H:%M}")
        _no_frame(ax)
    _fig_key(fig, [Line2D([], [], color=ROLE["measured"], lw=0.9, label="Observed Body Mask"),
                   Line2D([], [], color=ROLE["predicted"], ls="--", lw=0.9,
                          label="Label Geometry + Ellipsoid")])
    ax = axes[3]
    if len(scores):
        mean = scores.groupby("flip")["iou"].mean()
        mean = mean.reindex([f for f in ALL_FLIPS if f in mean.index]
                            + [f for f in mean.index if f not in ALL_FLIPS])
        y = np.arange(len(mean))
        ax.barh(y, mean.values, height=0.6, edgecolor="w", lw=0.3,
                color=[ROLE["measured"] if f == prep["flip"] else FIG.tint(FIG.GREY, 0.6)
                       for f in mean.index])
        for yy, v in zip(y, mean.values):
            ax.text(v + 0.02, yy, f"{v:.3f}", va="center", fontsize=FIG.FS_SMALL, color=FIG.DARK)
        ax.set_yticks(y, mean.index)
        ax.set_xlim(0, 1.18)
        ax.set_xticks([0, 0.5, 1.0])
        ax.invert_yaxis()
        ax.set_xlabel("Mean Silhouette IoU  [-]")
        _title(ax, f"(d) Array Flip (Selected: {prep['flip']})")
        ax.tick_params(axis="y", length=0)
        _value_grid(ax, "x")
    else:
        ax.axis("off")
    return _save(fig, ws.plots / "03_orientation_check.pdf")


# ---------------------------------------------------------------- reconstruction

@_styled
def plot_features(ws: Workspace, cams: pd.DataFrame, obs: pd.DataFrame, lm: pd.DataFrame,
                  colors) -> Path:
    """Figure 04: landmark observations on the best-connected image of each sequence.

    Parameters
    ----------
    ws : Workspace
        Workspace with prepared PNGs.
    cams : pandas.DataFrame
        Catalog ``cameras.csv``.
    obs : pandas.DataFrame
        Catalog ``observations.csv`` (``u``, ``v`` in COLMAP pixel-edge convention).
    lm : pandas.DataFrame
        Catalog ``landmarks.csv``; the dots are coloured by track length.
    colors : dict
        ``{sequence: colour}``; kept for a uniform call signature.

    Returns
    -------
    pathlib.Path
        ``plots/04_features.pdf`` (the PNG instead, when one is written).
    """
    track = lm.set_index("landmark_id").track_length
    picks = (cams[cams.registered].sort_values("num_landmarks", ascending=False)
             .drop_duplicates("sequence").sort_values("utc"))
    n = max(len(picks), 1)
    panel = min((WIDTH - 0.55) / n, 3.1)
    width = n * panel + 0.55
    fig, axes = plt.subplots(1, n, figsize=(width, panel + 0.35), squeeze=False,
                             layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.02)
    vmax = float(max(np.percentile(track, 99), 4))
    sc = None
    for k, (ax, (_, r)) in enumerate(zip(axes[0], picks.iterrows())):
        o = obs[obs.image == r["image"]]
        ax.imshow(np.array(Image.open(ws.images / r["image"])), cmap=FIG.CMAP_IMG)
        sc = ax.scatter(o.u - 0.5, o.v - 0.5, c=o.landmark_id.map(track), cmap=SEQUENTIAL,
                        norm=LogNorm(3, vmax), s=1.0, linewidths=0, rasterized=True)
        _title(ax, f"({chr(97 + k)}) {r['sequence']} · {Path(r['image']).stem}: "
                   f"{len(o):,} Landmarks")
        _no_frame(ax)
    if sc is not None:
        cb = _colorbar(fig, sc, "Track Length  [Images]", ax=axes[0].tolist(), fraction=0.03,
                       pad=0.01, shrink=0.8, aspect=30)
        _log_ticks(cb, 3, vmax)
    return _save(fig, ws.plots / "04_features.pdf", width=width)


@_styled
def plot_covisibility(ws: Workspace, cams: pd.DataFrame, obs: pd.DataFrame) -> Path:
    """Figure 05: number of landmarks shared by every pair of images.

    The off-diagonal blocks show how strongly the sequences are tied together.

    Parameters
    ----------
    ws : Workspace
        Output workspace.
    cams : pandas.DataFrame
        Registered rows of ``cameras.csv``; sets the time order and sequence blocks.
    obs : pandas.DataFrame
        Catalog ``observations.csv``.

    Returns
    -------
    pathlib.Path
        ``plots/05_covisibility.pdf`` (the PNG instead, when one is written).
    """
    order = cams.sort_values("utc").image.tolist()
    pos = {n: i for i, n in enumerate(order)}
    o = obs[["landmark_id", "image"]].assign(i=obs.image.map(pos)).dropna(subset=["i"])
    inc = pd.crosstab(o.landmark_id, o.i.astype(int)).reindex(columns=range(len(order)),
                                                              fill_value=0)
    A = (inc.T.values @ inc.values).astype(float)
    np.fill_diagonal(A, np.nan)
    A[A == 0] = np.nan
    width = 0.62 * WIDTH
    fig, ax = plt.subplots(figsize=(width, 0.86 * width))
    vmax = float(np.nanmax(A)) if np.isfinite(A).any() else 1.0
    im = ax.imshow(A, cmap=SEQUENTIAL, norm=LogNorm(1, max(vmax, 2)), interpolation="nearest",
                   rasterized=True)
    seq = cams.sort_values("utc").sequence.to_numpy()
    edges = np.flatnonzero(seq[1:] != seq[:-1]) + 0.5
    for e in edges:
        ax.axhline(e, color="w", lw=0.8)
        ax.axvline(e, color="w", lw=0.8)
    bounds = np.r_[-0.5, edges, len(seq) - 0.5]
    centres = (bounds[:-1] + bounds[1:]) / 2
    labels = [seq[int(np.ceil(b + 0.5))] for b in bounds[:-1]]
    ax.set_xticks(centres, labels)
    ax.set_yticks(centres, labels, rotation=90, va="center")
    ax.tick_params(which="both", length=0, labelsize=FIG.FS_TEXT)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Image (Time Order)")
    ax.set_ylabel("Image (Time Order)")
    cb = _colorbar(fig, im, "Shared Landmarks  [-]", ax=ax, fraction=0.046, pad=0.03, aspect=25)
    _log_ticks(cb, 1, max(vmax, 2))
    return _save(fig, ws.plots / "05_covisibility.pdf", width=width)


@_styled
def plot_alignment(ws: Workspace, cams: pd.DataFrame, colors, summary: dict) -> Path:
    """Figure 06: per-image residuals between the COLMAP and label camera poses.

    Four panels against hours since sequence start: the camera-position residual after the
    similarity fit, split into its line-of-sight (signed) and sideways parts; the pointing
    difference in pixels, both at the boresight and at the catalog landmarks (median offset
    of the landmarks projected with the label pose from where they are measured); and the
    twist about the boresight. A sideways shift paired with a turn that keeps the target
    centred moves the boresight but hardly the landmarks, so the two pixel curves differ.

    Parameters
    ----------
    ws : Workspace
        Output workspace.
    cams : pandas.DataFrame
        Catalog ``cameras.csv``.
    colors : dict
        ``{sequence: colour}`` from :func:`_seq_colors`.
    summary : dict
        Catalog ``summary.json``; its ``alignment`` block feeds the key's title.

    Returns
    -------
    pathlib.Path
        ``plots/06_alignment.pdf`` (the PNG instead, when one is written).
    """
    c = cams[cams.registered].copy()
    c["hours"] = _hours_since_start(c, "utc")
    c["boresight_px"] = np.hypot(c.boresight_du_px, c.boresight_dv_px)
    c["landmark_px"] = np.hypot(c.label_offset_u_px, c.label_offset_v_px)
    c["twist_arcsec"] = c.twist_deg * 3600.0
    fit = c.used_in_fit.astype(bool)
    rms = {k: float(np.sqrt(np.mean(c.loc[fit, k] ** 2)))
           for k in ("position_residual_km", "position_range_km", "position_lateral_km")}
    unit, f = _unit_for_values(c.position_residual_km)
    for k in ("position_range_km", "position_lateral_km"):
        c[k + "_u"] = c[k] * f
    hollow = {"ls": "--", "mfc": "w", "mec": None}
    panels = [
        ([("position_range_km_u", {})], f"Residual  [{unit}]",
         f"(a) Camera Position Residual Along the Line of Sight (RMS "
         f"{rms['position_range_km'] * f:.2f} {unit}; + = COLMAP Farther Than the Label)"),
        ([("position_lateral_km_u", {})], f"Residual  [{unit}]",
         f"(b) Camera Position Residual Sideways (RMS {rms['position_lateral_km'] * f:.2f} {unit})"),
        ([("boresight_px", {}), ("landmark_px", hollow)], "Pointing  [px]",
         f"(c) Pointing Difference, COLMAP vs Label: Boresight (Median "
         f"{c.boresight_px.median():.1f} px) and Landmarks Under the Label Pose (Median "
         f"{c.landmark_px.median():.1f} px)"),
        ([("twist_arcsec", {})], "Twist  [arcsec]",
         f"(d) Twist About the Boresight, COLMAP vs Label (Median |Twist| "
         f"{c.twist_arcsec.abs().median():.0f} arcsec)"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(WIDTH, 5.4), sharex=True, layout="constrained")
    fig.get_layout_engine().set(h_pad=0.03, hspace=0.04)
    for ax, (series, ylabel, title) in zip(axes, panels):
        for col, kw in series:
            for seq, grp in c.sort_values("utc").groupby("sequence", sort=False):
                style = {**FIG.marker(colors[seq]), "marker": "o", "ls": "-", **kw}
                if style.get("mec") is None:
                    style["mec"] = colors[seq]
                    style["mew"] = 0.6
                ax.plot(grp.hours, grp[col], lw=0.8, ms=2.6, **style)
        _title(ax, title)
        ax.set_ylabel(ylabel)
        _value_grid(ax)
    for ax in (axes[1], axes[2]):
        ax.set_ylim(bottom=0)
    for ax in (axes[0], axes[3]):
        ax.axhline(0, color=REF, lw=0.6, zorder=1)
    axes[3].set_xlabel("Hours Since Sequence Start  [h]")
    a = summary["alignment"]
    n_fit = "" if fit.all() else f" over {int(fit.sum())} of {len(c)} Images"
    handles = _legend_handles(colors, labels=_seq_labels(c, "utc")) + [
        Line2D([], [], color=FIG.DARK, marker="o", ms=3, lw=0.8, mec="w", mew=0.4,
               label="Boresight (c)"),
        Line2D([], [], color=FIG.DARK, marker="o", ms=3, lw=0.8, ls="--", mfc="w",
               mec=FIG.DARK, mew=0.6, label="Landmarks (c)")]
    _fig_key(fig, handles, ncol=len(handles),
             title=f"Position RMS {rms['position_residual_km'] * f:.2f} {unit}{n_fit} "
                   f"({rms['position_range_km'] * f:.2f} {unit} Line of Sight, "
                   f"{rms['position_lateral_km'] * f:.2f} {unit} Sideways); Attitude "
                   f"{a['attitude_median_deg'] * 3600:.0f}$^{{\\prime\\prime}}$ = {c.boresight_px.median():.1f} px at "
                   f"the Boresight, {c.landmark_px.median():.1f} px at the Landmarks")
    return _save(fig, ws.plots / "06_alignment.pdf")


# ---------------------------------------------------------------- catalog

def _height_norm(h) -> TwoSlopeNorm:
    """Symmetric diverging norm centred on 0, clipped at the 98th percentile of ``|h|``."""
    lim = float(np.nanpercentile(np.abs(np.asarray(h, float)), 98)) or 1.0
    return TwoSlopeNorm(0.0, -lim, lim)


def _view_basis(lat0: float, lon0: float):
    """Orthographic camera basis for a view centred on ``(lat0, lon0)``.

    Parameters
    ----------
    lat0, lon0 : float
        Planetocentric latitude and east longitude of the view centre (degrees).

    Returns
    -------
    tuple of numpy.ndarray
        ``(d, right, up)``: unit vector towards the viewer, then the screen axes. The
        basis is right-handed (``right × up = d``), so the view is not mirrored; ``up``
        points to the north pole, or to 0°E when looking straight at a pole.
    """
    d = latlon_to_unit(lat0, lon0)
    lo = np.radians(lon0)
    right = np.array([-np.sin(lo), np.cos(lo), 0.0])
    up = np.cross(d, right)
    return d, right, up / np.linalg.norm(up)


def _globe_view(ax, xyz: np.ndarray, values, cmap, norm, radii, lat0: float, lon0: float,
                s: float = 0.25):
    """Draw landmarks on an orthographic globe with graticule, limb and labels.

    Points on the far side (outward ellipsoid normal facing away from the viewer) are
    culled, and the rest are drawn far to near so nearer points cover farther ones.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target 2-D axes; its frame is switched off.
    xyz : numpy.ndarray
        ``(N, 3)`` body-fixed landmark positions (km).
    values : array_like
        ``(N,)`` values mapped through ``cmap`` and ``norm``.
    cmap, norm : matplotlib colormap and norm
    radii : sequence of float
        Reference ellipsoid semi-axes ``(a, b, c)`` in km.
    lat0, lon0 : float
        View centre (degrees).
    s : float
        Marker area (points²).

    Returns
    -------
    tuple
        The scatter (for a colorbar) and the half-extents ``(x, y)`` of the limb (km).
    """
    a = np.asarray(radii, float)
    d, right, up = _view_basis(lat0, lon0)
    facing = (xyz / a ** 2) @ d > 0
    p, v = xyz[facing], np.asarray(values)[facing]
    order = np.argsort(p @ d)
    sc = ax.scatter((p @ right)[order], (p @ up)[order], c=v[order], cmap=cmap, norm=norm, s=s,
                    linewidths=0, rasterized=True, zorder=2)

    def surface(lat, lon):
        """Project ellipsoid surface points onto the view plane; far-side points become NaN."""
        X = ellipsoid_radius(lat, lon, a)[..., None] * latlon_to_unit(lat, lon)
        vis = (X / a ** 2) @ d > 0
        x, y = X @ right, X @ up
        x[~vis] = np.nan
        y[~vis] = np.nan
        return x, y, vis

    grat = dict(color="0.25", alpha=0.35, zorder=3)
    for lat in range(-60, 61, 30):
        x, y, _ = surface(np.full(361, lat), np.arange(361.0))
        ax.plot(x, y, lw=0.5 if lat == 0 else 0.3, **grat)
    for lon in range(0, 360, 30):
        x, y, _ = surface(np.linspace(-90, 90, 181), np.full(181, lon))
        ax.plot(x, y, lw=0.5 if lon == 0 else 0.3, **grat)
    for lon in range(0, 360, 90):
        x, y, vis = surface(np.array([0.0]), np.array([float(lon)]))
        X = ellipsoid_radius(0.0, lon, a) * latlon_to_unit(0.0, lon)
        if vis[0] and (X / np.linalg.norm(X)) @ d > 0.25:
            ax.text(x[0], y[0], f"{lon}°E", fontsize=FIG.FS_SMALL, color=FIG.DARK, ha="center",
                    va="bottom", path_effects=HALO, zorder=4)
    for lat, name in ((-90.0, "S"), (90.0, "N")):
        x, y, vis = surface(np.array([lat]), np.array([0.0]))
        if vis[0] and abs(np.sin(np.radians(lat)) * d[2]) > 0.25:
            ax.plot(x, y, "+", color="0.15", ms=4, mew=0.6, zorder=4)
            ax.text(x[0], y[0], f" {name}", fontsize=FIG.FS_SMALL, color="0.15", ha="left",
                    va="center", path_effects=HALO, zorder=4)

    w = d / a
    w /= np.linalg.norm(w)
    ref = np.array([0.0, 0.0, 1.0]) if abs(w[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    p1 = np.cross(w, ref)
    p1 /= np.linalg.norm(p1)
    q1 = np.cross(w, p1)
    t = np.linspace(0, 2 * np.pi, 721)[:, None]
    limb = a * (np.cos(t) * p1 + np.sin(t) * q1)
    lx, ly = limb @ right, limb @ up
    ax.plot(lx, ly, color="0.15", lw=0.6, zorder=3)
    ax.set_aspect("equal")
    ax.axis("off")
    return sc, (float(np.abs(lx).max()), float(np.abs(ly).max()))


def _lat_label(lat: float) -> str:
    """Format a latitude as ``30°S`` / ``0°`` / ``15°N``."""
    return "0°" if lat == 0 else f"{abs(lat):g}°{'N' if lat > 0 else 'S'}"


@_styled
def plot_pointcloud(ws: Workspace, lm: pd.DataFrame, radii=None, max_points: int = 60000,
                    lat0: float = -30.0) -> Path:
    """Figure 07: four orthographic globe views of the landmarks, coloured by height.

    Parameters
    ----------
    ws : Workspace
        Output workspace.
    lm : pandas.DataFrame
        Landmarks (``landmarks.csv`` or the curated subset) with ``x_km``, ``y_km``,
        ``z_km``, ``height_km`` and ``outlier``.
    radii : sequence of float, optional
        Reference ellipsoid semi-axes in km (used for culling, graticule and limb);
        default: a sphere of the median landmark radius.
    max_points : int
        Random subsample size, for speed.
    lat0 : float
        Latitude of the four view centres (degrees); the centres are 0, 90, 180 and 270°E.

    Returns
    -------
    pathlib.Path
        ``plots/07_pointcloud.pdf`` (the PNG instead, when one is written).
    """
    g = lm[~lm.outlier]
    n_all = len(g)
    if len(g) > max_points:
        g = g.sample(max_points, random_state=0)
    if radii is None:
        radii = (_landmark_radius(g),) * 3
    unit, f = _unit_for_radius(float(np.mean(radii)))
    h = g.height_km.to_numpy() * f
    norm = _height_norm(h)
    xyz = g[["x_km", "y_km", "z_km"]].to_numpy()
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.95), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.005, h_pad=0.01, wspace=0.005)
    ext = []
    for k, (ax, lon0) in enumerate(zip(axes, (0, 90, 180, 270))):
        sc, e = _globe_view(ax, xyz, h, DIVERGING, norm, radii, lat0, lon0)
        ext.append(e)
        _title(ax, f"({'abcd'[k]}) Centred on {_lat_label(lat0)}, {lon0}°E", loc="center")
    xl, yl = 1.06 * max(e[0] for e in ext), 1.06 * max(e[1] for e in ext)
    for ax in axes:  # one frame for all views: the same scale and a shared title baseline
        ax.set_xlim(-xl, xl)
        ax.set_ylim(-yl, yl)
    a, b, c = (float(r) * f for r in radii)
    _fig_key(fig, [], title=f"{n_all:,} Landmarks Coloured by Height Above the {a:.4g} × {b:.4g} × "
                            f"{c:.4g} {unit} Ellipsoid\nOrthographic Views; Graticule Every 30° "
                            "(Equator and Prime Meridian Thicker)")
    _colorbar(fig, sc, f"Height Above Ellipsoid  [{unit}]", ax=axes.tolist(), fraction=0.02,
              pad=0.01, shrink=0.8, aspect=20, extend="both")
    return _save(fig, ws.plots / "07_pointcloud.pdf")


def _polar_xy(lat, lon):
    """South-polar azimuthal-equidistant coordinates: radius 90° + latitude, 0°E up.

    East longitude runs clockwise, as seen from below the south pole.
    """
    r = 90.0 + np.asarray(lat, float)
    lo = np.radians(lon)
    return r * np.sin(lo), r * np.cos(lo)


def _polar_frame(ax):
    """Draw latitude rings, longitude spokes and labels on a south-polar panel."""
    t = np.radians(np.arange(361))
    az = np.radians(15.0)
    grat = dict(color="0.25", alpha=0.35, zorder=3)
    for lat in (-80, -60, -40, -20, 0):
        r = 90 + lat
        ax.plot(r * np.sin(t), r * np.cos(t), lw=0.6 if lat == 0 else 0.3, **grat)
        if lat:  # the outer ring is the equator; the spoke labels sit just outside it
            ax.text(r * np.sin(az), r * np.cos(az), f"{abs(lat)}°S", fontsize=FIG.FS_SMALL,
                    color=FIG.DARK, ha="center", va="center", zorder=4, path_effects=HALO)
    for lon in range(0, 360, 30):
        lo = np.radians(lon)
        ax.plot([0, 90 * np.sin(lo)], [0, 90 * np.cos(lo)], lw=0.5 if lon == 0 else 0.3, **grat)
        ax.text(98 * np.sin(lo), 98 * np.cos(lo), f"{lon}°E", fontsize=FIG.FS_SMALL,
                color=FIG.DARK, ha="center", va="center")
    ax.set_xlim(-106, 106)
    ax.set_ylim(-106, 106)
    ax.set_aspect("equal")
    ax.axis("off")


@_styled
def plot_map(ws: Workspace, lm: pd.DataFrame, curated: pd.DataFrame,
             spacing_km: float | None = None, night_lat_deg: tuple[float, float] | None = None
             ) -> Path:
    """Figure 08: landmark maps.

    Top left: every landmark on an equirectangular map, coloured by height. Bottom left:
    the curated subset coloured by track length. Right: the southern hemisphere in a
    south-polar azimuthal-equidistant view (rings every 20°, outer ring = equator,
    longitude clockwise), coloured by height. Planetocentric latitude in the body-fixed
    frame of the dataset.

    Parameters
    ----------
    ws : Workspace
        Output workspace; ``catalog/summary.json`` supplies the curated cell size when
        ``spacing_km`` is not given.
    lm : pandas.DataFrame
        All landmarks (needs ``lat_deg``, ``lon_deg``, ``height_km``, ``outlier`` and the
        positions).
    curated : pandas.DataFrame
        Curated landmarks (needs ``track_length``).
    spacing_km : float, optional
        Curated cell size, shown in the panel title.
    night_lat_deg : tuple of float, optional
        Latitude band to shade as polar night (see :func:`_polar_night`).

    Returns
    -------
    pathlib.Path
        ``plots/08_landmark_map.pdf`` (the PNG instead, when one is written).
    """
    spacing_km = spacing_km if spacing_km is not None else _curated_spacing(ws)
    g = lm[~lm.outlier]
    c = curated[~curated.outlier] if "outlier" in curated else curated
    unit, f = _unit_for_radius(_landmark_radius(g))
    norm = _height_norm(g.height_km * f)
    fig = plt.figure(figsize=(WIDTH, 3.75), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.03, hspace=0.04)
    gs = fig.add_gridspec(2, 2, width_ratios=(1.15, 1))
    ax_h, ax_t, ax_p = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])

    order = np.argsort(np.abs(g.height_km.to_numpy()))  # extreme heights drawn on top
    gh = g.iloc[order]
    sc = ax_h.scatter(gh.lon_deg % 360, gh.lat_deg, c=gh.height_km * f, cmap=DIVERGING, norm=norm,
                      s=0.15, linewidths=0, rasterized=True, zorder=2)
    _map_axes(ax_h, f"(a) All Landmarks ({len(g):,}), Coloured by Height", night_lat_deg)
    _colorbar(fig, sc, f"Height  [{unit}]", ax=ax_h, pad=0.01, fraction=0.03, aspect=15,
              extend="both")

    tmax = float(max(c.track_length.max(), 4))
    ct = c.sort_values("track_length")
    sc = ax_t.scatter(ct.lon_deg % 360, ct.lat_deg, c=ct.track_length, cmap=SEQUENTIAL_MARKS,
                      norm=LogNorm(max(float(c.track_length.min()), 1.0), tmax), s=0.8,
                      linewidths=0, rasterized=True, zorder=2)
    spacing = f"{spacing_km * 1e3:g} m" if unit == "m" else f"{spacing_km:g} km"
    _map_axes(ax_t, f"(b) Curated Subset ({len(c):,}): Best A/B Landmark per {spacing} Cell",
              night_lat_deg)
    cb = _colorbar(fig, sc, "Track Length  [Images]", ax=ax_t, pad=0.01, fraction=0.03,
                   aspect=15)
    _log_ticks(cb, float(c.track_length.min()), tmax)

    s = gh[gh.lat_deg <= 0]
    x, y = _polar_xy(s.lat_deg, s.lon_deg)
    sc = ax_p.scatter(x, y, c=s.height_km * f, cmap=DIVERGING, norm=norm, s=0.2, linewidths=0,
                      rasterized=True, zorder=2)
    _polar_frame(ax_p)
    _title(ax_p, f"(c) Southern Hemisphere From Below ({len(s):,} Landmarks)")
    _colorbar(fig, sc, f"Height Above Ellipsoid  [{unit}]", ax=ax_p, orientation="horizontal",
              shrink=0.6, pad=0.01, aspect=30, extend="both")
    return _save(fig, ws.plots / "08_landmark_map.pdf")


def _curated_spacing(ws: Workspace) -> float:
    """Curated cell size (km) from ``catalog/summary.json``, or 10 km when unavailable."""
    try:
        return float(ws.read_json(ws.catalog / "summary.json").get("curated_spacing_km") or 10.0)
    except (FileNotFoundError, ValueError):
        return 10.0


def _stacked_hist(ax, data, bins, colors):
    """Stacked histogram in the journal look: light fills with a crisp outline per layer.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    data : list of array_like
        One sample per layer, bottom layer first.
    bins : array_like
        Bin edges.
    colors : list of str
        Colour of each layer.

    Returns
    -------
    numpy.ndarray
        Bin counts of the top layer (the stack total).
    """
    bottom = np.zeros(len(bins) - 1)
    for x, c in zip(data, colors):
        top = bottom + np.histogram(x, bins=bins)[0]
        ax.stairs(top, bins, baseline=bottom, fill=True, color=FIG.tint(c, 0.4), lw=0, zorder=2)
        ax.stairs(top, bins, baseline=None, color=c, lw=0.6, zorder=3)
        bottom = top
    return bottom


@_styled
def plot_quality(ws: Workspace, lm: pd.DataFrame) -> Path:
    """Figure 09: distributions of the landmark quality metrics, stacked by grade.

    Panels: track length (log count axis), mean reprojection error, maximum
    triangulation angle and height. Dashed lines mark the grade thresholds of
    :data:`asteroid_colmap.catalog.GRADES`; a grade needs all three. Each x axis is
    clipped at a high percentile (99.5-99.8th) so a few extreme values do not squash the
    histogram.

    Parameters
    ----------
    ws : Workspace
        Output workspace.
    lm : pandas.DataFrame
        Landmarks with ``track_length``, ``reproj_error_px``, ``max_tri_angle_deg``,
        ``height_km``, ``grade``, ``outlier`` and the positions.

    Returns
    -------
    pathlib.Path
        ``plots/09_quality.pdf`` (the PNG instead, when one is written).
    """
    g = lm[~lm.outlier]
    unit, f = _unit_for_radius(_landmark_radius(g))
    g = g.assign(height_u=g.height_km * f)
    grades = [k for k in ("A", "B", "C") if (g.grade == k).any()]
    t_hi = max(float(np.percentile(g.track_length, 99.5)), GRADES["A"][0] + 2)
    e_hi = max(float(np.percentile(g.reproj_error_px, 99.8)), GRADES["B"][2] * 1.1)
    a_hi = float(np.percentile(g.max_tri_angle_deg, 99.8))
    h_lo, h_hi = np.percentile(g.height_u, [0.5, 99.5])
    nA, nB = GRADES["A"], GRADES["B"]
    specs = [
        ("track_length", "(a) Track Length", "Track Length  [Images]",
         np.arange(2.5, np.floor(t_hi) + 1.5, 1.0),
         [(nB[0] - 0.5, f"B$\\geq${nB[0]}"), (nA[0] - 0.5, f"A$\\geq${nA[0]}")], True),
        ("reproj_error_px", "(b) Mean Reprojection Error", "Reprojection Error  [px]",
         np.linspace(0, e_hi, 51), [(nA[2], f"A$\\leq${nA[2]:g}"), (nB[2], f"B$\\leq${nB[2]:g}")], False),
        ("max_tri_angle_deg", "(c) Maximum Triangulation Angle", "Triangulation Angle  [deg]",
         np.arange(0, a_hi + 2, 2.0), [(nB[1], f"B$\\geq${nB[1]:g}°"), (nA[1], f"A$\\geq${nA[1]:g}°")],
         False),
        ("height_u", "(d) Height Above Ellipsoid", f"Height  [{unit}]",
         np.linspace(h_lo, h_hi, 61), [(0.0, "Ellipsoid")], False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.9), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.05, hspace=0.06)
    colors = [GRADE_COLORS[k] for k in grades]
    for ax, (col, title, xlabel, bins, lines, logy) in zip(axes.flat, specs):
        data = [g.loc[(g.grade == k) & g[col].between(bins[0], bins[-1]), col] for k in grades]
        top = _stacked_hist(ax, data, bins, colors)
        for i, (x, label) in enumerate(lines):
            ax.axvline(x, color=REF, lw=0.6, ls="--", zorder=4)
            right = (x - bins[0]) / (bins[-1] - bins[0]) > 0.85  # label inside the frame
            ax.annotate(label, (x, 0.97 - 0.1 * i), xycoords=ax.get_xaxis_transform(),
                        xytext=(-2 if right else 2, 0), textcoords="offset points",
                        ha="right" if right else "left", va="top",
                        fontsize=FIG.FS_SMALL, color=FIG.DARK, zorder=5,
                        bbox=dict(fc="w", ec="none", alpha=0.85, pad=0.6))
        if logy:
            ax.set_yscale("log")
        else:  # headroom so the threshold labels clear the tallest bar
            ax.set_ylim(0, max(np.max(top), 1) / 0.8)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,g}"))
        ax.set_xlim(bins[0], bins[-1])
        _title(ax, title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Landmarks  [-]")
        _value_grid(ax)
    counts = lm.grade.value_counts()
    rule = {"A": nA, "B": nB}
    labels = {k: f"Grade {k} ({counts.get(k, 0):,})" + (
        f": Track$\\geq${rule[k][0]}, Angle$\\geq${rule[k][1]:g}°, Error$\\leq${rule[k][2]:g} px"
        if k in rule else ": the Rest") for k in grades}
    _fig_key(fig, [Patch(fc=FIG.tint(GRADE_COLORS[k], 0.4), ec=GRADE_COLORS[k], lw=0.6,
                         label=labels[k]) for k in grades],
             ncol=2, title=f"{len(g):,} Landmarks Stacked by Grade; a Grade Needs All Three "
                           "Thresholds")
    return _save(fig, ws.plots / "09_quality.pdf")


@_styled
def plot_radius(ws: Workspace, lm: pd.DataFrame) -> Path:
    """Figure 10: landmark height above the ellipsoid against latitude.

    A logarithmic hexbin density, with the median and the 25th/75th percentiles in 5°
    latitude bands (bands with at least 20 landmarks). The plotted range excludes the
    0.25 % most extreme heights and 0.05 % most extreme latitudes on each side.

    Parameters
    ----------
    ws : Workspace
        Output workspace.
    lm : pandas.DataFrame
        Landmarks with ``lat_deg``, ``height_km``, ``outlier`` and the positions.

    Returns
    -------
    pathlib.Path
        ``plots/10_radius_vs_latitude.pdf`` (the PNG instead, when one is written).
    """
    g = lm[~lm.outlier]
    unit, f = _unit_for_radius(_landmark_radius(g))
    g = g.assign(h=g.height_km * f)
    lat_lo, lat_hi = np.percentile(g.lat_deg, [0.05, 99.95])
    lat_lo, lat_hi = 5 * np.floor(lat_lo / 5), 5 * np.ceil(lat_hi / 5)
    h_lo, h_hi = np.percentile(g.h, [0.25, 99.75])
    pad = 0.05 * (h_hi - h_lo)
    h_lo, h_hi = h_lo - pad, h_hi + pad
    shown = g[g.lat_deg.between(lat_lo, lat_hi) & g.h.between(h_lo, h_hi)]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.55), layout="constrained")
    hb = ax.hexbin(shown.lat_deg, shown.h, gridsize=(80, 32), extent=(lat_lo, lat_hi, h_lo, h_hi),
                   cmap=SEQUENTIAL, norm=LogNorm(), mincnt=1, linewidths=0, rasterized=True)
    ax.axhline(0, color=REF, lw=0.6, zorder=1)
    bins = np.arange(lat_lo, lat_hi + 5, 5)
    band = g[g.lat_deg.between(lat_lo, lat_hi)]
    grp = band.groupby(pd.cut(band.lat_deg, bins), observed=False).h
    q = grp.quantile([0.25, 0.5, 0.75]).unstack()
    q[grp.size().to_numpy() < 20] = np.nan
    mid = (bins[:-1] + bins[1:]) / 2
    halo = [pe.withStroke(linewidth=2.2, foreground="w")]
    ax.plot(mid, q[0.5].to_numpy(), color="0.15", lw=1.0, label="Median per 5° Band",
            path_effects=halo, zorder=3)
    ax.plot(mid, q[0.25].to_numpy(), color="0.15", lw=0.6, ls="--",
            label="25th / 75th Percentile", path_effects=halo, zorder=3)
    ax.plot(mid, q[0.75].to_numpy(), color="0.15", lw=0.6, ls="--", path_effects=halo, zorder=3)
    ax.set_xlim(lat_lo, lat_hi)
    ax.set_ylim(h_lo, h_hi)
    ax.xaxis.set_major_locator(MultipleLocator(15))
    FIG.legend_above(ax, ncol=2, fontsize=FIG.FS_NOTE,
                     title=f"{len(shown) / len(g):.1%} of {len(g):,} Landmarks; 0 = Reference "
                           "Ellipsoid", title_fontsize=FIG.FS_NOTE)
    counts = hb.get_array()
    cb = _colorbar(fig, hb, "Landmarks per Cell  [-]", ax=ax, pad=0.01, aspect=20)
    if counts.size:
        _log_ticks(cb, float(counts.min()), float(counts.max()))
    ax.set_xlabel("Planetocentric Latitude  [deg]")
    ax.set_ylabel(f"Height Above Ellipsoid  [{unit}]")
    return _save(fig, ws.plots / "10_radius_vs_latitude.pdf")


@_styled
def plot_chips(ws: Workspace, curated: pd.DataFrame, obs: pd.DataFrame, cams: pd.DataFrame,
               n_landmarks: int = 8, n_views: int = 7, half: int = 24) -> Path:
    """Figure 11: image chips of a few grade-A landmarks across their views.

    Landmarks are picked from the curated set (grade A when possible), spread in
    longitude and preferring long tracks; each row shows ``n_views`` chips from the
    earliest to the latest observation, with the measured keypoint at the centre and the
    day and UTC time above.

    Parameters
    ----------
    ws : Workspace
        Workspace with prepared PNGs.
    curated : pandas.DataFrame
        Catalog ``landmarks_curated.csv``.
    obs : pandas.DataFrame
        Catalog ``observations.csv``.
    cams : pandas.DataFrame
        Catalog ``cameras.csv`` (image times).
    n_landmarks : int
        Number of rows.
    n_views : int
        Chips per row.
    half : int
        Chip half-width in pixels (chips are ``2 * half + 1`` square).

    Returns
    -------
    pathlib.Path
        ``plots/11_landmark_chips.pdf`` (the PNG instead, when one is written).
    """
    cand = curated[curated.grade == "A"]
    if len(cand) < n_landmarks:
        cand = curated
    # spread the picks over longitude
    cand = cand.assign(lon_bin=(cand.lon_deg // (360 / n_landmarks)).astype(int))
    picks = (cand.sort_values("track_length", ascending=False).drop_duplicates("lon_bin")
             .sort_values("lon_deg").head(n_landmarks))
    if len(picks) < n_landmarks:
        extra = cand[~cand.landmark_id.isin(picks.landmark_id)].nlargest(n_landmarks - len(picks),
                                                                          "track_length")
        picks = pd.concat([picks, extra]).sort_values("lon_deg")
    times = cams.set_index("image").utc
    size = Image.open(ws.images / obs.image.iloc[0]).size  # (width, height)
    inside = ((obs.u - 0.5 >= half) & (obs.u - 0.5 <= size[0] - 1 - half)
              & (obs.v - 0.5 >= half) & (obs.v - 0.5 <= size[1] - 1 - half))
    obs = obs[inside]
    n_inside = obs.groupby("landmark_id").size()
    cand = cand[cand.landmark_id.map(n_inside).fillna(0) >= min(n_views, 4)]
    picks = picks[picks.landmark_id.isin(cand.landmark_id)]
    if len(picks) < n_landmarks:
        extra = cand[~cand.landmark_id.isin(picks.landmark_id)].nlargest(n_landmarks - len(picks),
                                                                          "track_length")
        picks = pd.concat([picks, extra]).sort_values("lon_deg")
    label_w, key_h = 1.05, 0.32
    chip = (WIDTH - label_w) / n_views
    row_h = chip + 0.14
    H = max(len(picks), 1) * row_h + key_h
    fig, axes = plt.subplots(max(len(picks), 1), n_views, figsize=(WIDTH, H), squeeze=False)
    fig.subplots_adjust(left=label_w / WIDTH, right=1.0, bottom=0.0, top=1 - key_h / H,
                        wspace=0.04, hspace=0.14 / chip)
    cache: dict[str, np.ndarray] = {}
    for row, (_, lmk) in zip(axes, picks.iterrows()):
        o = obs[obs.landmark_id == lmk.landmark_id].assign(t=lambda d: d.image.map(times)).sort_values("t")
        sel = o.iloc[np.unique(np.linspace(0, len(o) - 1, min(n_views, len(o))).round().astype(int))]
        for ax in row:
            ax.axis("off")
        for ax, (_, ob) in zip(row, sel.iterrows()):
            img = cache.setdefault(ob.image, np.array(Image.open(ws.images / ob.image)))
            c, r = int(round(ob.u - 0.5)), int(round(ob.v - 0.5))
            sub = img[r - half:r + half + 1, c - half:c + half + 1]
            ax.imshow(sub, cmap=FIG.CMAP_IMG, vmin=np.percentile(sub, 1),
                      vmax=np.percentile(sub, 99.5))
            ax.plot(half, half, "+", color=ROLE["measured"], ms=6, mew=0.9, path_effects=HALO)
            ax.set_title(pd.Timestamp(ob.t).strftime("%d %H:%M"), fontsize=FIG.FS_SMALL,
                         color=FIG.DARK, loc="center", pad=1.5)
        row[0].text(-0.08, 0.5, f"{lmk.landmark_id}\n{_signed(lmk.lat_deg, '+.1f')}°, "
                    f"{lmk.lon_deg:.1f}°E\n{lmk.track_length} Views, Grade {lmk.grade}",
                    transform=row[0].transAxes, ha="right", va="center", fontsize=FIG.FS_SMALL,
                    color="0.1", linespacing=1.15)
    fig.legend([Line2D([], [], ls="none", marker="+", color=ROLE["measured"], ms=6, mew=0.9)],
               ["Measured Keypoint"], loc="lower center", bbox_to_anchor=(0.5, 1 - key_h / H + 0.12 / H),
               ncol=1, frameon=False, fontsize=FIG.FS_NOTE, title_fontsize=FIG.FS_NOTE,
               title=f"{2 * half + 1} × {2 * half + 1} px Around Each Observation, Earliest to "
                     "Latest View (Titles: Day and UTC Time)")
    return _save(fig, ws.plots / "11_landmark_chips.pdf")


def interactive_figure(lm: pd.DataFrame, max_points: int = 80000, title: str | None = None,
                       body: str | None = None):
    """Build a rotatable 3-D plotly scatter of the landmarks, coloured by height.

    Parameters
    ----------
    lm : pandas.DataFrame
        Landmarks (all or curated) with positions, ``height_km``, ``lat_deg``, ``lon_deg``,
        ``track_length``, ``grade``, ``landmark_id`` and ``outlier``.
    max_points : int
        Random subsample size; the browser slows down above about 100k points.
    title : str, optional
        Figure title; default names ``body`` and the number of landmarks.
    body : str, optional
        Target name for the default title.

    Returns
    -------
    plotly.graph_objects.Figure

    Raises
    ------
    ImportError
        If plotly is not installed.
    """
    import plotly.graph_objects as go

    g = lm[~lm.outlier]
    if len(g) > max_points:
        g = g.sample(max_points, random_state=0)
    unit, f = _unit_for_radius(_landmark_radius(g))
    h = g.height_km * f
    lim = float(np.nanpercentile(np.abs(h), 98)) or 1.0
    hover = (g.landmark_id + "<br>lat " + g.lat_deg.round(2).astype(str) + "°, lon "
             + g.lon_deg.round(2).astype(str) + "°E<br>h " + h.round(2).astype(str)
             + f" {unit}<br>track " + g.track_length.astype(str) + ", grade " + g.grade)
    fig = go.Figure(go.Scatter3d(
        x=g.x_km, y=g.y_km, z=g.z_km, mode="markers", text=hover, hoverinfo="text",
        marker=dict(size=1.6, color=h, colorscale="RdBu_r", cmin=-lim, cmax=lim,
                    colorbar=dict(title=f"Height [{unit}]", thickness=12))))
    fig.update_layout(
        title=title or f"{body + ' ' if body else ''}Landmark Catalog ({len(g):,} Landmarks, "
                       "Body-Fixed km)",
        paper_bgcolor="white",
        scene=dict(aspectmode="data", xaxis_title="x [km]", yaxis_title="y [km]",
                   zaxis_title="z [km]"),
        margin=dict(l=0, r=0, t=40, b=0),
        font=dict(family="CMU Serif, Latin Modern Roman, Computer Modern, serif", color="#1a1a1a"))
    return fig


def plot_interactive(ws: Workspace, lm: pd.DataFrame, max_points: int = 80000,
                     body: str | None = None) -> Path | None:
    """Write ``plots/pointcloud.html``, the interactive version of figure 07.

    Parameters
    ----------
    ws : Workspace
        Output workspace.
    lm : pandas.DataFrame
        Landmarks, as for :func:`interactive_figure`.
    max_points : int
        Random subsample size.
    body : str, optional
        Target name for the title.

    Returns
    -------
    pathlib.Path or None
        The HTML path, or ``None`` when plotly is not installed. The page loads plotly.js
        from its CDN, so viewing it needs a network connection.
    """
    try:
        fig = interactive_figure(lm, max_points, body=body)
    except ImportError:
        log.info("plotly not installed - skipping the interactive page (pip install plotly)")
        return None
    path = ws.plots / "pointcloud.html"
    fig.write_html(path, include_plotlyjs="cdn")
    log.info("wrote %s", path)
    return path


def _all_formats(paths) -> list[Path]:
    """Every file the figure functions wrote: each returned path in each requested format."""
    out = []
    for p in paths:
        if p is None:
            continue
        if p.suffix == ".html":
            out.append(p)
        else:
            out += [p.with_suffix("." + f) for f in _FORMATS.get()]
    return list(dict.fromkeys(out))


@_styled
def make_all(ws: Workspace, ds: Dataset, interactive: bool = True) -> list[Path]:
    """Draw every figure the workspace has data for.

    Geometry needs only ``metadata.csv``; the montage and orientation check need
    ``prepare.json``; figures 04-11 need the catalog.

    Parameters
    ----------
    ws : Workspace
        Pipeline workspace.
    ds : Dataset
        Dataset definition (camera, body).
    interactive : bool
        Also write ``pointcloud.html`` when plotly is available.
    formats : tuple of str, optional
        Keyword only: file formats of every figure (default ``("pdf",)``; add ``"png"`` for previews).

    Returns
    -------
    list of pathlib.Path
        Files written, in figure order (each figure in each format).
    """
    ws.plots.mkdir(parents=True, exist_ok=True)
    meta = load_metadata(ws.metadata_csv)
    colors = _seq_colors(dict.fromkeys(meta.sequence))
    night = _polar_night(meta["subsolar_lat_deg"]) if "subsolar_lat_deg" in meta else None
    out = [plot_geometry(ws, meta, colors, body=ds.body.name)]
    if ws.prepare_json.exists():
        prep = ws.read_json(ws.prepare_json)
        out += [plot_montage(ws, meta, colors), plot_orientation(ws, ds, meta, prep)]
    if (ws.catalog / "landmarks.csv").exists():
        lm = pd.read_csv(ws.catalog / "landmarks.csv")
        curated = pd.read_csv(ws.catalog / "landmarks_curated.csv")
        obs = pd.read_csv(ws.catalog / "observations.csv")
        cams = pd.read_csv(ws.catalog / "cameras.csv")
        summary = ws.read_json(ws.catalog / "summary.json")
        out += [
            plot_features(ws, cams, obs, lm, colors),
            plot_covisibility(ws, cams[cams.registered], obs),
            plot_alignment(ws, cams, colors, summary),
            plot_pointcloud(ws, lm, ds.body.radii_km),
            plot_map(ws, lm, curated, summary.get("curated_spacing_km"), night),
            plot_quality(ws, lm),
            plot_radius(ws, lm),
            plot_chips(ws, curated, obs, cams),
        ]
        if interactive:
            out.append(plot_interactive(ws, lm, body=ds.body.name))
    return _all_formats(out)


# ---------------------------------------------------------------- navigation (NCC matching)

def _show_image(ax, img: np.ndarray, origin=(0, 0), alpha: float = 1.0, lo: float = 1.0,
                hi: float = 99.8):
    """Draw an image (or a crop) in COLMAP pixel coordinates with a percentile stretch.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    img : numpy.ndarray
        Image in the package's orientation; NaN pixels are drawn white.
    origin : tuple of int
        ``(column, row)`` array index of the top-left pixel, so a crop lands at its place.
    alpha : float
        Opacity; below 1 the image recedes behind the marks drawn over it.
    lo, hi : float
        Percentiles of the finite pixels mapped to black and white.
    """
    finite = img[np.isfinite(img)]
    vmin, vmax = np.percentile(finite, [lo, hi]) if finite.size else (0.0, 1.0)
    cmap = plt.get_cmap(FIG.CMAP_IMG).copy()
    cmap.set_bad("w")
    c0, r0 = origin
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha, interpolation="nearest",
              extent=(c0, c0 + img.shape[1], r0 + img.shape[0], r0))
    ax.grid(False)


def _image_axes(ax, camera, title: str | None = None):
    """Frame an axes on the full image: pixel limits, equal aspect, v down."""
    ax.set_xlim(0, camera.width)
    ax.set_ylim(camera.height, 0)
    ax.set_aspect("equal")
    ax.set_xlabel("u  [px]")
    ax.set_ylabel("v  [px]")
    if title:
        _title(ax, title)


def _thin(u, v, cell: float) -> np.ndarray:
    """Indices that keep at most one point per ``cell`` x ``cell`` pixel square."""
    key = np.floor(np.asarray(u) / cell) * 1e4 + np.floor(np.asarray(v) / cell)
    return np.unique(key, return_index=True)[1]


def _nice(x: float) -> float:
    """Round a positive number down to 1, 2 or 5 times a power of ten (for quiver keys)."""
    e = np.floor(np.log10(x))
    m = x / 10 ** e
    return float((5 if m >= 5 else 2 if m >= 2 else 1) * 10 ** e)


@_styled
def plot_nav_matches(out_dir: Path, img: np.ndarray, matches: pd.DataFrame, name: str, camera,
                     min_ncc: float = 0.8, zoom_px: int = 128) -> Path:
    """Navigation figure 01: the landmarks found in one new image.

    The left panel shows the whole image with every inlier coloured by its NCC peak and the
    rejected candidates in grey; the right panel zooms on the densest area and draws, at
    true scale, the shift from the a priori prediction to the NCC measurement.

    Parameters
    ----------
    out_dir : pathlib.Path
        Output directory.
    img : numpy.ndarray
        The image, in the package's orientation.
    matches : pandas.DataFrame
        :func:`~asteroid_colmap.ncc.match_image` rows of this image.
    name : str
        Image name (titles).
    camera : FramingCamera
        Camera model (image size).
    min_ncc : float
        Lower end of the NCC colour scale (the acceptance threshold).
    zoom_px : int
        Width of the zoom window (px).

    Returns
    -------
    pathlib.Path
        ``01_matches.pdf`` (the PNG instead, when one is written).
    """
    inl = matches[matches.inlier]
    rej = matches[~matches.inlier]
    ru = rej.u.where(np.isfinite(rej.u), rej.u_apriori)
    rv = rej.v.where(np.isfinite(rej.v), rej.v_apriori)
    shift = np.hypot(inl.u - inl.u_apriori, inl.v - inl.v_apriori)
    fig, (ax, az) = plt.subplots(1, 2, figsize=(WIDTH, 3.55), width_ratios=(1.18, 1),
                                 layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04)
    _show_image(ax, img, alpha=0.55)
    ax.scatter(ru, rv, s=3, color=ROLE["rejected"], linewidths=0.2, edgecolors="w",
               label=f"Rejected or Outlier ({len(rej):,})", rasterized=True)
    sc = ax.scatter(inl.u, inl.v, c=inl.ncc, cmap=SEQUENTIAL_MARKS, vmin=min_ncc, vmax=1.0,
                    s=3, linewidths=0.2, edgecolors="w", rasterized=True,
                    label=f"Inlier ({len(inl):,}; Colour = NCC, Median {inl.ncc.median():.3f})")
    _image_axes(ax, camera)
    _title_and_key(ax, f"(a) {Path(name).stem}: {len(matches):,} Landmarks Searched",
                   ncol=1, markerscale=1.8)
    _colorbar(fig, sc, "NCC Peak  [-]", ax=ax, pad=0.015, fraction=0.04, aspect=30)

    # zoom on the zoom_px window with the most inliers
    half = zoom_px / 2
    if len(inl):
        cu = np.clip(inl.u.to_numpy(), half, camera.width - half)
        cv = np.clip(inl.v.to_numpy(), half, camera.height - half)
        near = (np.abs(cu[:, None] - cu[None, :]) < half) & (np.abs(cv[:, None] - cv[None, :]) < half)
        k = int(np.argmax(near.sum(axis=1)))
        u0, v0 = cu[k] - half, cv[k] - half
    else:
        u0, v0 = camera.width / 2 - half, camera.height / 2 - half
    c0, r0 = int(np.floor(u0)), int(np.floor(v0))
    _show_image(az, img[r0:r0 + zoom_px, c0:c0 + zoom_px], origin=(c0, r0), alpha=0.55)
    ax.add_patch(Rectangle((c0, r0), zoom_px, zoom_px, fill=False, edgecolor="0.45", lw=0.6,
                           ls="--"))
    box = inl[(inl.u >= c0) & (inl.u <= c0 + zoom_px) & (inl.v >= r0) & (inl.v <= r0 + zoom_px)]
    for _, m in box.iterrows():
        az.annotate("", xy=(m.u, m.v), xytext=(m.u_apriori, m.v_apriori),
                    arrowprops=dict(arrowstyle="-|>", color=FIG.DARK, lw=0.6, shrinkA=2,
                                    shrinkB=2, mutation_scale=5))
    az.plot(box.u_apriori, box.v_apriori, "o", ms=3.6, zorder=3,
            label=f"A Priori Prediction (Label Pose; Median Offset {shift.median():.1f} px)",
            **FIG.marker(ROLE["predicted"]))
    az.plot(box.u, box.v, "o", ms=3.6, zorder=3, label="NCC Measurement",
            **FIG.marker(ROLE["measured"]))
    az.set_xlim(c0, c0 + zoom_px)
    az.set_ylim(r0 + zoom_px, r0)
    az.set_aspect("equal")
    az.set_xlabel("u  [px]")
    _title_and_key(az, f"(b) Zoom: {len(box)} Inliers, True Scale", ncol=1)
    return _save(fig, Path(out_dir) / "01_matches.pdf")


@_styled
def plot_nav_chips(out_dir: Path, img: np.ndarray, matches: pd.DataFrame, pose, t, camera,
                   n: int = 8, half: int = 16) -> Path:
    """Navigation figure 02: maplet, rendered template and image for a few landmarks.

    Columns are inliers spread from the lowest to the highest NCC. Rows: the stored maplet
    of the reference view (maplet grid, not image orientation), the maplet rendered into
    the image with the estimated pose, the image over the same window, and the image around
    the a priori prediction with the prediction (+) and the measurement (o) marked. Each
    landmark's reference view is the one with the closest Sun direction.

    Parameters
    ----------
    out_dir : pathlib.Path
        Output directory.
    img : numpy.ndarray
        The image, in the package's orientation.
    matches : pandas.DataFrame
        :func:`~asteroid_colmap.ncc.match_image` rows of this image.
    pose : pandas.Series
        The image's ``poses.csv`` row (estimated attitude ``qw..qz`` and position).
    t : Templates
        Maplets used for matching.
    camera : FramingCamera
        Camera model.
    n : int
        Number of landmarks (columns).
    half : int
        Window half-width (px).

    Returns
    -------
    pathlib.Path
        ``02_chips.pdf`` (the PNG instead, when one is written).
    """
    from .geometry import quat_to_matrix
    from .ncc import render_templates

    W = 2 * half + 1
    inl = matches[matches.inlier].assign(u_est=lambda d: d.u + d.residual_u_px,
                                         v_est=lambda d: d.v + d.residual_v_px)

    def inside(u, v):
        """Window centred on (u, v) lies inside the image."""
        c, r = np.round(u - 0.5), np.round(v - 0.5)
        return (c >= half) & (c < camera.width - half) & (r >= half) & (r < camera.height - half)

    inl = inl[inside(inl.u_est, inl.v_est) & inside(inl.u_apriori, inl.v_apriori)].sort_values("ncc")
    pick = inl.iloc[np.unique(np.linspace(0, len(inl) - 1, min(n, len(inl))).round().astype(int))]
    pick = pick.iloc[::-1]
    lid = pd.Series(np.arange(len(t)), index=t.landmark_id)
    idx = lid.loc[pick.landmark_id].to_numpy()
    view = np.array([np.flatnonzero(t.view_image[i] == vi)[0] for i, vi in zip(idx, pick.view_image)])
    R = quat_to_matrix([pose.qw, pose.qx, pose.qy, pose.qz])
    C = np.array([pose.x_km, pose.y_km, pose.z_km])
    col0 = (np.round(pick.u_est - 0.5) - half).astype(int).to_numpy()
    row0 = (np.round(pick.v_est - 0.5) - half).astype(int).to_numpy()
    rendered, _ = render_templates(t, idx, view, R, C, camera, col0, row0, W)

    labels = ["Maplet\n(Reference View,\nMaplet Grid)", "Rendered With\nEstimated Pose",
              "Image at\nEstimated Pose", "Image at\nA Priori Pose"]
    ncols = max(len(pick), 1)
    label_w, key_h = 0.95, 0.5
    chip = (WIDTH - label_w) / ncols
    Hf = 4 * chip * 1.06 + key_h
    fig, axes = plt.subplots(4, ncols, figsize=(WIDTH, Hf), squeeze=False)
    fig.subplots_adjust(left=label_w / WIDTH, right=1.0, bottom=0.0, top=1 - key_h / Hf,
                        wspace=0.05, hspace=0.06)
    for ax in axes.flat:
        _no_frame(ax)
    gray = plt.get_cmap(FIG.CMAP_IMG).copy()
    gray.set_bad("w")
    for k, (_, m) in enumerate(pick.iterrows()):
        maplet = t.maplet[idx[k], view[k]].astype(np.float32)
        axes[0, k].imshow(maplet, cmap=gray, vmin=np.nanpercentile(maplet, 1),
                          vmax=np.nanpercentile(maplet, 99.5), interpolation="nearest")
        rd = rendered[k]
        if np.isfinite(rd).any():
            axes[1, k].imshow(rd, cmap=gray, vmin=np.nanpercentile(rd, 1),
                              vmax=np.nanpercentile(rd, 99.5), interpolation="nearest")
        c, r = col0[k], row0[k]
        _show_image(axes[2, k], img[r:r + W, c:c + W], origin=(c, r), hi=99.5)
        ca = int(np.round(m.u_apriori - 0.5)) - half
        ra = int(np.round(m.v_apriori - 0.5)) - half
        _show_image(axes[3, k], img[ra:ra + W, ca:ca + W], origin=(ca, ra), hi=99.5)
        halo = [pe.withStroke(linewidth=2.2, foreground="w")]  # legible on dark terrain
        axes[3, k].plot(m.u_apriori, m.v_apriori, "+", color=ROLE["predicted"], ms=6, mew=1.0,
                        path_effects=halo)
        axes[3, k].plot(m.u, m.v, "o", mfc="none", mec=ROLE["measured"], ms=5, mew=1.0,
                        path_effects=halo)
        axes[0, k].set_title(f"{m.landmark_id}\nNCC {m.ncc:.3f}", fontsize=FIG.FS_SMALL,
                             color=FIG.DARK, loc="center", pad=1.5, linespacing=1.1)
    for r, text in enumerate(labels):
        axes[r, 0].text(-0.1, 0.5, text, transform=axes[r, 0].transAxes, ha="right", va="center",
                        fontsize=FIG.FS_SMALL, color="0.1", linespacing=1.15)
    fig.legend([Line2D([], [], color=ROLE["predicted"], marker="+", ls="", ms=6, mew=1.0),
                Line2D([], [], color=ROLE["measured"], marker="o", mfc="none", ls="", ms=5,
                       mew=1.0)], ["A Priori Prediction", "NCC Measurement"],
               loc="lower center", bbox_to_anchor=(0.5, 1 - key_h / Hf + 0.28 / Hf), ncol=2,
               frameon=False, fontsize=FIG.FS_NOTE, title_fontsize=FIG.FS_NOTE,
               title=f"{W} × {W} px Windows; Maplets of {t.size} × {t.size} Samples at "
                     f"{t.spacing_km * 1e3:.3g} m" if t.spacing_km < 0.1 else
                     f"{W} × {W} px Windows; Maplets of {t.size} × {t.size} Samples at "
                     f"{t.spacing_km:.3g} km")
    return _save(fig, Path(out_dir) / "02_chips.pdf")


@_styled
def plot_nav_residuals(out_dir: Path, matches: pd.DataFrame, name: str, camera,
                       cell_px: float = 36.0) -> Path:
    """Navigation figure 03: pointing error before and residuals after the pose fit.

    Arrows point from the prediction to the NCC measurement over the image frame: from the
    a priori (label) pose in the left panel, from the estimated pose in the middle one, each
    with its own exaggeration (see the keys). A common shift means a pointing error, a
    rotation about the centre a twist error. The right panel pools the post-fit residuals
    of every image.

    Parameters
    ----------
    out_dir : pathlib.Path
        Output directory.
    matches : pandas.DataFrame
        :func:`~asteroid_colmap.ncc.match_images` rows of all images.
    name : str
        Image shown in the two quiver panels.
    camera : FramingCamera
        Camera model (image size).
    cell_px : float
        At most one arrow per ``cell_px`` square, so the field stays readable.

    Returns
    -------
    pathlib.Path
        ``03_residuals.pdf`` (the PNG instead, when one is written).
    """
    allin = matches[matches.inlier]
    m = allin[allin.image == name]
    keep = m.iloc[_thin(m.u, m.v, cell_px)]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6), width_ratios=(1, 1, 1.12),
                             layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.05)
    panels = [  # (axes, du, dv, colour, title, median arrow length as a fraction of the frame)
        (axes[0], keep.u - keep.u_apriori, keep.v - keep.v_apriori, ROLE["predicted"],
         "(a) Measured − A Priori", 0.07),
        (axes[1], -keep.residual_u_px, -keep.residual_v_px, ROLE["measured"],
         "(b) Measured − Estimated Pose", 0.035),
    ]
    for ax, du, dv, color, title, frac in panels:
        mag = float(np.median(np.hypot(du, dv))) if len(du) else 1.0
        gain = frac * camera.width / max(mag, 1e-3)
        q = ax.quiver(keep.u, keep.v, du, dv, color=color, angles="xy", scale_units="xy",
                      scale=1 / gain, width=0.005, headwidth=3.5, headlength=4)
        key = _nice(2 * mag)
        _image_axes(ax, camera)
        _title(ax, title, pad=13)
        ax.quiverkey(q, 0.0, 1.035, key, f"{key:g} px, Arrows Drawn ×{gain:.0f}", labelpos="E",
                     coordinates="axes", color=color, labelcolor=FIG.DARK,
                     fontproperties={"size": FIG.FS_SMALL})
    axes[1].set_ylabel("")

    ax = axes[2]
    du, dv = -allin.residual_u_px.to_numpy(), -allin.residual_v_px.to_numpy()
    lim = max(1.0, float(np.ceil(np.percentile(np.abs(np.r_[du, dv]), 99.5) * 2) / 2)) if len(du) else 1.0
    hb = ax.hexbin(du, dv, gridsize=45, extent=(-lim, lim, -lim, lim), mincnt=1, bins="log",
                   cmap=SEQUENTIAL_MARKS, linewidths=0.1, edgecolors="w", rasterized=True)
    counts = hb.get_array()
    if counts.size:
        cb = _colorbar(fig, hb, "Inliers per Cell  [-]", ax=ax, pad=0.02, fraction=0.045,
                       aspect=25)
        _log_ticks(cb, float(counts.min()), float(counts.max()))
    ax.axhline(0, color=REF, lw=0.6, zorder=0)
    ax.axvline(0, color=REF, lw=0.6, zorder=0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(lim, -lim)
    ax.set_aspect("equal")
    ax.set_xlabel("u Residual  [px]")
    ax.set_ylabel("v Residual  [px]")
    _title(ax, f"(c) Post-Fit Residuals, {allin.image.nunique()} Images", pad=19)
    if len(du):
        ax.text(0.0, 1.02, f"RMS u {np.sqrt(np.mean(du**2)):.2f} px, v {np.sqrt(np.mean(dv**2)):.2f} px; "
                f"Median |r| {np.median(np.hypot(du, dv)):.2f} px\n{len(du):,} Inliers",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=FIG.FS_SMALL,
                color=FIG.DARK, linespacing=1.1)
    return _save(fig, Path(out_dir) / "03_residuals.pdf")


def _gap_nan(x: np.ndarray, *ys, factor: float = 5.0):
    """Insert NaN rows where ``x`` jumps by more than ``factor`` times its median step.

    Parameters
    ----------
    x : numpy.ndarray
        Sorted abscissa.
    *ys : numpy.ndarray
        Ordinates aligned with ``x``.
    factor : float
        Jump, in median steps, that breaks the line.

    Returns
    -------
    tuple of numpy.ndarray
        ``x`` and each ``y`` with NaN inserted at the gaps, so separate sequences are not
        joined by a line.
    """
    x = np.asarray(x, float)
    out = [np.asarray(y, float) for y in ys]
    if len(x) < 3:
        return (x, *out)
    step = np.diff(x)
    cut = np.flatnonzero(step > factor * np.median(step)) + 1
    return (np.insert(x, cut, np.nan), *[np.insert(y, cut, np.nan) for y in out])


@_styled
def plot_nav_timeline(out_dir: Path, poses: pd.DataFrame) -> Path:
    """Navigation figure 04: pose correction, residuals, match counts and NCC per image.

    Parameters
    ----------
    out_dir : pathlib.Path
        Output directory.
    poses : pandas.DataFrame
        ``poses.csv`` from :func:`~asteroid_colmap.ncc.match_images`.

    Returns
    -------
    pathlib.Path
        ``04_navigation.pdf`` (the PNG instead, when one is written).
    """
    p = poses.assign(time=pd.to_datetime(poses.utc)).sort_values("time")
    hours = ((p.time - p.time.min()).dt.total_seconds() / 3600).to_numpy()
    ok = p.success.astype(bool).to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.1), sharex=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.05, hspace=0.06)

    def line(ax, y, color, label, mask=None):
        """Plot one series against time, broken at gaps between sequences."""
        mask = np.ones(len(p), bool) if mask is None else mask
        x, yy = _gap_nan(hours[mask], np.asarray(y, float)[mask])
        ax.plot(x, yy, "-o", lw=0.8, ms=2.8, label=label, **FIG.marker(color))

    seqs = ", ".join(dict.fromkeys(p.sequence.astype(str)))
    ax = axes[0, 0]
    line(ax, p.du_px, FIG.BLUE, "u Offset (du)", ok)
    line(ax, p.dv_px, FIG.VERMILLION, "v Offset (dv)", ok)
    ax.axhline(0, color=REF, lw=0.6, zorder=1)
    ax.set_ylabel("Boresight Shift  [px]")
    _title_and_key(ax, "(a) Pointing Correction (Estimated − Label)")

    ax = axes[0, 1]
    line(ax, p.prefit_rms_px, ROLE["predicted"], "A Priori (Label Pose)", ok)
    line(ax, p.postfit_rms_px, ROLE["measured"], "Post-Fit (Estimated Pose)", ok)
    if "sfm_estimate_rms_px" in p and p.sfm_estimate_rms_px.notna().any():
        line(ax, p.sfm_estimate_rms_px, ROLE["colmap"], "Estimated vs Catalog Pose", ok)
    _log_axis(ax)
    ax.set_ylabel("RMS  [px]")
    _title_and_key(ax, "(b) Landmark Reprojection RMS")

    ax = axes[1, 0]
    line(ax, p.num_searched, ROLE["rejected"], "Searched")
    line(ax, p.num_accepted, FIG.GREEN, "Accepted (NCC and Margin)")
    line(ax, p.num_inliers, FIG.BLUE, "Inliers of the Pose Fit")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Landmarks per Image  [-]")
    _title_and_key(ax, f"(c) Matches: {ok.sum()} of {len(p)} Images With a Pose Fit ({seqs})")

    ax = axes[1, 1]
    line(ax, p.median_ncc, FIG.BLUE, None, ok)
    ax.set_ylabel("Median NCC of the Inliers  [-]")
    _title(ax, "(d) Match Quality")
    for ax in axes.flat:
        _value_grid(ax)
    for ax in axes[1]:
        ax.set_xlabel(f"Hours Since {p.time.min():%d %b %Y %H:%M} UTC  [h]")
    return _save(fig, Path(out_dir) / "04_navigation.pdf")


def _log_axis(ax):
    """Log y axis with plain-number ticks at 1-2-5 steps and no minor labels."""
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ax.yaxis.set_major_locator(FixedLocator([v for v in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5,
                                                         10, 20, 50, 100, 200, 500, 1000)
                                             if lo <= v <= hi]))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.yaxis.set_minor_locator(NullLocator())


@_styled
def plot_relative_pose(out_dir: Path, rel: pd.DataFrame, traj: pd.DataFrame | None = None,
                       target: str = "the body") -> Path:
    """Navigation figure 05: relative pose from the landmark matches, against the references.

    Top row: the solved position minus the label position along the range and across it
    (east, north at the sub-spacecraft point), with 1-sigma bars, the smoothed arc of
    :func:`~asteroid_colmap.pose.fit_trajectory` and, for catalog images, the COLMAP position.
    Bottom row: attitude minus the label, landmark reprojection RMS of every pose, and the
    scatter about the arc next to the formal 1-sigma (the covariance check).

    Parameters
    ----------
    out_dir : pathlib.Path
        Output directory.
    rel : pandas.DataFrame
        Output of :func:`~asteroid_colmap.pose.relative_poses`.
    traj : pandas.DataFrame, optional
        Output of :func:`~asteroid_colmap.pose.fit_trajectory`.
    target : str
        Body name for the key's title.

    Returns
    -------
    pathlib.Path
        ``05_relative_pose.pdf`` (the PNG instead, when one is written).
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    p = rel[rel.success.astype(bool)].copy().assign(time=lambda d: pd.to_datetime(d.utc))
    p = p.sort_values("time").reset_index(drop=True)
    t0 = p.time.min()
    hours = ((p.time - t0).dt.total_seconds() / 3600).to_numpy()
    has_sfm = "range_minus_sfm_km" in p and p.range_minus_sfm_km.notna().any()
    if traj is not None and len(traj):
        tr = traj.assign(time=pd.to_datetime(traj.utc)).sort_values("time")
        tr_hours = ((tr.time - t0).dt.total_seconds() / 3600).to_numpy()
    else:
        tr = None
    unit, f = _unit_for_values(np.r_[p.range_minus_label_km, p.east_minus_label_km,
                                     p.north_minus_label_km, p.sigma_range_km])
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.05, hspace=0.06)
    dot = dict(marker="o", ms=2.8, lw=0)

    def gap_line(ax, x, y, **kw):
        """Line broken at gaps between sequences."""
        xx, yy = _gap_nan(x, y)
        ax.plot(xx, yy, **kw)

    for ax, k, name in zip(axes[0], ("range", "east", "north"),
                           ("(a) Range", "(b) East", "(c) North")):  # position components
        ax.axhline(0, color=REF, lw=0.6, zorder=1)
        if tr is not None:
            mid, sig = tr[f"{k}_minus_label_km"].to_numpy() * f, tr[f"sigma_{k}_km"].to_numpy() * f
            xx, lo, hi = _gap_nan(tr_hours, mid - sig, mid + sig)
            ax.fill_between(xx, lo, hi, color="0.88", lw=0, label=r"Smoothed Arc $\pm1\sigma$",
                            zorder=1)
            gap_line(ax, tr_hours, mid, color="0.35", lw=1.0, label="Smoothed Arc", zorder=2)
        ax.errorbar(hours, p[f"{k}_minus_label_km"] * f, yerr=p[f"sigma_{k}_km"] * f,
                    elinewidth=0.6, ecolor=ROLE["measured"], capsize=0,
                    label=r"PnP, $\pm1\sigma$", zorder=3, **dot, **FIG.marker(ROLE["measured"]))
        if has_sfm:
            ax.plot(hours, (p[f"{k}_minus_label_km"] - p[f"{k}_minus_sfm_km"]) * f,
                    label="COLMAP (Catalog Image)", zorder=4, **dot, **FIG.marker(ROLE["colmap"]))
        ax.set_ylabel(f"Estimate − Label  [{unit}]")
        _title(ax, f"{name} Position")
        _value_grid(ax)
    tgt = np.hypot(p.sigma_target_u_px, p.sigma_target_v_px).median()
    axes_names = ["range", "east", "north"]
    formal = [p[f"sigma_{k}_km"].median() * f for k in axes_names]
    h, lab = axes[0, 0].get_legend_handles_labels()
    _fig_key(fig, h, lab,
             title=f"Relative Pose to {target} (PnP on the Landmark Matches): {len(p)} of "
                   f"{len(rel)} Images Solved Without the Label Pose\nMedian Range "
                   f"{p.range_km.median():.0f} km; Formal 1σ {formal[0]:.2f} {unit} Along the "
                   f"Range, {np.median(formal[1:]):.2f} {unit} Across It, {tgt:.2f} px for the "
                   "Body Centre")

    ax = axes[1, 0]
    ax.plot(hours, p.attitude_minus_label_arcsec, label="PnP", **dot, **FIG.marker(ROLE["measured"]))
    if "ncc_attitude_minus_label_arcsec" in p and p.ncc_attitude_minus_label_arcsec.notna().any():
        ax.plot(hours, p.ncc_attitude_minus_label_arcsec, marker="s", ms=2.6, lw=0,
                label="Attitude-Only Fit", **FIG.marker(ROLE["rejected"]))
    if has_sfm:
        ax.plot(hours, p.sfm_attitude_minus_label_arcsec, label="COLMAP", **dot,
                **FIG.marker(ROLE["colmap"]))
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Rotation Angle  [arcsec]")
    _value_grid(ax)
    _title_and_key(ax, "(d) Attitude: Estimate − Label")

    ax = axes[1, 1]
    series = [("label_rms_px", ROLE["predicted"], "o", "Label Pose"),
              ("ncc_rms_px", ROLE["rejected"], "s", "Attitude-Only Fit"),
              ("rms_px", ROLE["measured"], "o", "PnP"),
              ("sfm_rms_px", ROLE["colmap"], "o", "COLMAP")]
    for col, color, marker, label in series:
        if col in p and p[col].notna().any():
            ax.plot(hours, p[col], marker=marker, ms=2.8 if marker == "o" else 2.6, lw=0,
                    label=label, **FIG.marker(color))
    _log_axis(ax)
    ax.set_ylabel("RMS  [px]")
    _value_grid(ax)
    _title_and_key(ax, "(e) Reprojection RMS, Same Inliers")

    ax = axes[1, 2]
    x = np.arange(3)
    handles = [Line2D([], [], color="0.15", marker="_", ms=8, mew=1.2, lw=0,
                      label=r"Formal $1\sigma$ (Median)")]
    scatter = []
    if tr is not None:
        scatter = [np.sqrt(np.mean(tr[f"residual_{k}_km"] ** 2)) * f for k in axes_names]
        chi2 = ", ".join(f"{s} {v:.2f}" for s, v in tr.groupby("sequence").chi2_dof.first().items())
        handles.append(ax.bar(x, scatter, width=0.55, color=FIG.tint(ROLE["measured"], 0.4),
                              edgecolor=ROLE["measured"], lw=0.6,
                              label=f"Scatter About the Arc (RMS)\n$\\chi^2$/dof: {chi2}"))
    title = "(f) Uncertainty Check"
    if tr is None:
        ax.text(0.5, 0.82, "No Arc: It Needs Three or More Images per Sequence", ha="center",
                va="center", color=FIG.DARK, fontsize=FIG.FS_SMALL, transform=ax.transAxes)
    ax.plot(x, formal, color="0.15", marker="_", ms=16, mew=1.2, lw=0, zorder=3)
    ax.set_xticks(x, ["Range", "East", "North"])
    _no_minor(ax, "x")
    ax.tick_params(axis="x", which="both", length=0)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, max(formal + scatter) * (1.25 if tr is not None else 1.6))
    ax.set_ylabel(f"1σ  [{unit}]")
    _value_grid(ax)
    _title_and_key(ax, title, handles=handles, ncol=1)

    for ax in [*axes[0], axes[1, 0], axes[1, 1]]:
        ax.set_xlabel("Hours Since the First Image  [h]")
    return _save(fig, Path(out_dir) / "05_relative_pose.pdf")


@_styled
def plot_pose_errors(out_dir: Path, rel: pd.DataFrame, target: str = "the body") -> Path:
    """Navigation figure 06: relative-pose errors against the references, with the covariance.

    Top row: the solved position minus each reference (label, and COLMAP for catalog images)
    in the RTN frame of the label trajectory (:func:`~asteroid_colmap.pose.rtn_axes`). Middle
    row: the attitude error as 3-2-1 Euler angles about the camera x, y and z (boresight) axes.
    Both rows shade the formal +-3-sigma of the estimate (pixel noise only) and, lighter, the
    considered +-3-sigma, which adds the error of the landmark map
    (:func:`~asteroid_colmap.pose.map_covariance`). Bottom row: the normalised estimation error
    squared (NEES) of the position, the attitude and both, against the two-sided 95 %
    chi-square band: a consistent estimate measured against an exact reference has 95 % of its
    images inside the band and a median near the number of degrees of freedom. The label NEES
    uses the considered covariance (when there is one), the COLMAP NEES the formal one: COLMAP
    poses sit on the same map, so its error cancels.

    Parameters
    ----------
    out_dir : pathlib.Path
        Output directory.
    rel : pandas.DataFrame
        Output of :func:`~asteroid_colmap.pose.relative_poses`, with the RTN, Euler and NEES
        columns.
    target : str
        Body name for the key's title.

    Returns
    -------
    pathlib.Path
        ``06_pose_errors.pdf`` (the PNG instead, when one is written).
    """
    from .pose import CAMERA_AXES, RTN, nees_interval

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    p = rel[rel.success.astype(bool)].copy().assign(time=lambda d: pd.to_datetime(d.utc))
    p = p.sort_values("time").reset_index(drop=True)
    hours = ((p.time - p.time.min()).dt.total_seconds() / 3600).to_numpy()
    refs = [(tag, name, ROLE[role]) for tag, name, role in
            (("label", "Label", "predicted"), ("sfm", "COLMAP", "colmap"))
            if f"nees_pose_{tag}" in p and p[f"nees_pose_{tag}"].notna().any()]
    pos_cols = [f"{k}_minus_{t}_km" for k in RTN for t, _, _ in refs]
    sig_cols = [f"{pre}sigma_{k}_km" for k in RTN
                for pre in ("", "consider_") if f"{pre}sigma_{k}_km" in p]
    unit, f = _unit_for_values(np.r_[p[pos_cols].to_numpy().ravel(),
                                     3 * p[sig_cols].to_numpy().ravel()])
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 5.4), sharex=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.05, hspace=0.06)
    dot = dict(marker="o", ms=2.6, lw=0)
    band = FIG.tint(ROLE["measured"], 0.35)
    cband = FIG.tint(ROLE["measured"], 0.12)
    has_c = "consider_sigma_radial_km" in p and p["consider_sigma_radial_km"].notna().any()

    def envelope(ax, sigma, csigma=None):
        if csigma is not None:
            xx, c3 = _gap_nan(hours, 3 * csigma)
            ax.fill_between(xx, -c3, c3, color=cband, lw=0, zorder=0.5)
        xx, s3 = _gap_nan(hours, 3 * sigma)
        ax.fill_between(xx, -s3, s3, color=band, lw=0, zorder=1)
        ax.axhline(0, color=REF, lw=0.6, zorder=2)

    def median3(sig, csig):
        def fmt(v):
            return f"{v:.0f}" if v >= 10 else f"{v:.2g}"
        txt = fmt(3 * np.nanmedian(sig))
        return txt + (f" / {fmt(3 * np.nanmedian(csig))}" if csig is not None else "")

    def errors(ax, col_fmt, scale):
        for tag, name, color in refs:
            ax.plot(hours, p[col_fmt.format(tag)] * scale, zorder=3, **dot, **FIG.marker(color))

    names = {"radial": "Radial", "transverse": "Transverse", "normal": "Normal"}
    for ax, k, letter in zip(axes[0], RTN, "abc"):
        sig = p[f"sigma_{k}_km"].to_numpy() * f
        csig = p[f"consider_sigma_{k}_km"].to_numpy() * f if has_c else None
        envelope(ax, sig, csig)
        errors(ax, f"{k}_minus_{{}}_km", f)
        _title(ax, f"({letter}) {names[k]} (3σ {median3(sig, csig)} {unit})")
        _value_grid(ax)
    axes[0, 0].set_ylabel(f"Position Error  [{unit}]")
    axis_name = {"rx": r"$\phi$ About Camera x", "ry": r"$\theta$ About Camera y",
                 "rz": r"$\psi$ About the Boresight"}
    for ax, k, letter in zip(axes[1], CAMERA_AXES, "def"):
        sig = p[f"sigma_{k}_arcsec"].to_numpy()
        csig = p[f"consider_sigma_{k}_arcsec"].to_numpy() if has_c else None
        envelope(ax, sig, csig)
        errors(ax, f"{k}_minus_{{}}_arcsec", 1.0)
        _title(ax, f"({letter}) {axis_name[k]} (3σ {median3(sig, csig)}"
                   r"$^{\prime\prime}$)")
        _value_grid(ax)
    axes[1, 0].set_ylabel("Attitude Error  [arcsec]")

    inside = {}
    for ax, (k, dof), letter in zip(axes[2], (("position", 3), ("attitude", 3), ("pose", 6)), "ghi"):
        lo, hi = nees_interval(dof)
        ax.axhspan(lo, hi, color="0.9", lw=0, zorder=1)
        ax.axhline(dof, color=REF, lw=0.6, ls="--", zorder=2)
        for tag, name, color in refs:
            col = f"nees_{k}_{tag}_consider"
            v = p[col if col in p and p[col].notna().any() else f"nees_{k}_{tag}"].to_numpy()
            ax.plot(hours, v, zorder=3, **dot, **FIG.marker(color))
            inside.setdefault(tag, {})[k] = (np.mean((v >= lo) & (v <= hi)), np.nanmedian(v))
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        _title(ax, f"({letter}) {k.title()} NEES ({dof} dof)")
        _value_grid(ax)
        ax.set_xlabel("Hours Since the First Image  [h]")
    axes[2, 0].set_ylabel("NEES  [-]")

    handles = [Patch(color=band, label=r"Formal $\pm3\sigma$ (Pixel Noise)")]
    if has_c:
        handles.append(Patch(color=cband, label=r"Considered $\pm3\sigma$ (+ Map Error)"))
    for tag, name, color in refs:
        stats = " / ".join(f"{100 * inside[tag][k][0]:.0f}" for k in ("position", "attitude", "pose"))
        cov = "Considered" if tag == "label" and has_c else "Formal"
        handles.append(Line2D([], [], label=f"Estimate − {name}: {stats} % in Band ({cov})",
                              **dot, **FIG.marker(color)))
    handles += [Patch(color="0.9", label="NEES 95 % χ² Band"),
                Line2D([], [], color=REF, lw=0.6, ls="--", label="Expected NEES (dof)")]
    _fig_key(fig, handles, ncol=3,
             title=f"Relative Pose to {target} Against the References: {len(p)} Images; "
                   "Position in RTN of the Label Trajectory, Attitude as 3-2-1 Euler Angles\n"
                   "Titles: Median 3σ, Formal / Considered; NEES in Band: Position / Attitude / "
                   "Pose, Against the Covariance in Brackets")
    return _save(fig, Path(out_dir) / "06_pose_errors.pdf")


@_styled
def make_navigation_plots(out_dir: str | Path, meta: pd.DataFrame, matches: pd.DataFrame,
                          poses: pd.DataFrame, t, camera, flip: str | None = None,
                          image: str | None = None, relative: pd.DataFrame | None = None,
                          trajectory: pd.DataFrame | None = None,
                          target: str = "the body") -> list[Path]:
    """Draw the navigation figures of a matching run (05 and 06 only with ``relative``).

    Parameters
    ----------
    out_dir : str or pathlib.Path
        Output directory (created).
    meta : pandas.DataFrame
        Metadata of the matched images (needs ``image`` and ``fit_path``).
    matches, poses : pandas.DataFrame
        Output of :func:`~asteroid_colmap.ncc.match_images`.
    t : Templates
        Maplets used for matching.
    camera : FramingCamera
        Camera model.
    flip : str, optional
        Image flip; defaults to the templates'.
    image : str, optional
        Image for figures 01-03; defaults to the one with the median number of inliers.
    relative, trajectory : pandas.DataFrame, optional
        Output of :func:`~asteroid_colmap.pose.relative_poses` and
        :func:`~asteroid_colmap.pose.fit_trajectory`, for figure 05.
    target : str
        Body name for the titles.
    formats : tuple of str, optional
        Keyword only: file formats of every figure (default ``("pdf",)``; add ``"png"`` for previews).

    Returns
    -------
    list of pathlib.Path
        Files written (each figure in each format).
    """
    from .preprocess import apply_flip, load_image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = poses[poses.success.astype(bool)]
    if not len(ok):
        log.warning("no image has a pose fit - skipping the navigation figures")
        return []
    if image is None:
        image = ok.iloc[(ok.num_inliers - ok.num_inliers.median()).abs().argsort().iloc[0]].image
    pose = ok.set_index("image").loc[image]
    row = meta.set_index("image").loc[image]
    img = apply_flip(load_image(row["fit_path"]), flip or t.flip)
    mt = matches[matches.image == image]
    min_ncc = float(mt.ncc[mt.accepted].min()) if mt.accepted.any() else 0.8
    out = [plot_nav_matches(out_dir, img, mt, image, camera, min_ncc=np.floor(min_ncc * 20) / 20),
           plot_nav_chips(out_dir, img, mt, pose, t, camera),
           plot_nav_residuals(out_dir, matches, image, camera),
           plot_nav_timeline(out_dir, poses)]
    if relative is not None and relative.success.astype(bool).any():
        out.append(plot_relative_pose(out_dir, relative, trajectory, target))
        if "nees_pose_label" in relative:
            out.append(plot_pose_errors(out_dir, relative, target))
    return _all_formats(out)
