"""Smoke tests of the figure functions: files, printed width, formats and global state."""

import re

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from asteroid_colmap import plots
from asteroid_colmap.workspace import Workspace


def _pdf_width_pt(path):
    """Width of the first page of a PDF (points), from its MediaBox."""
    m = re.search(rb"/MediaBox \[\s*([-\d.]+) ([-\d.]+) ([-\d.]+)", path.read_bytes())
    return float(m.group(3)) - float(m.group(1))


def _poses(n=12):
    t = pd.date_range("2026-11-04T00:00", periods=n, freq="5min")
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "image": [f"img{i:02d}.fits" for i in range(n)], "utc": t.strftime("%Y-%m-%dT%H:%M:%S"),
        "sequence": "20261104T0000", "success": True,
        "du_px": rng.normal(-3, 0.3, n), "dv_px": rng.normal(2, 0.3, n),
        "prefit_rms_px": rng.uniform(3, 4, n), "postfit_rms_px": rng.uniform(0.25, 0.35, n),
        "num_searched": 400, "num_accepted": 320, "num_inliers": 300,
        "median_ncc": rng.uniform(0.95, 0.98, n)})


def test_figure_written_at_printed_width_without_touching_rcparams(tmp_path):
    before = dict(matplotlib.rcParams)
    pdf = plots.plot_nav_timeline(tmp_path, _poses())
    assert pdf == tmp_path / "04_navigation.pdf" and pdf.exists()
    assert not pdf.with_suffix(".png").exists()  # PDF only by default
    assert _pdf_width_pt(pdf) == pytest.approx(plots.WIDTH * 72, rel=0.005)
    assert {k for k, v in matplotlib.rcParams.items() if before.get(k) != v} == set()


def test_formats_keyword(tmp_path):
    out = plots.plot_nav_timeline(tmp_path, _poses(), formats=("png",))
    assert out.suffix == ".png" and not out.with_suffix(".pdf").exists()
    out = plots.plot_nav_timeline(tmp_path / "pdf", _poses(), formats=[".PDF"])
    assert out.suffix == ".pdf" and out.exists() and not out.with_suffix(".png").exists()
    with pytest.raises(ValueError):
        plots.plot_nav_timeline(tmp_path, _poses(), formats=())
    both = plots.plot_nav_timeline(tmp_path / "both", _poses(), formats=("pdf", "png"))
    assert both.suffix == ".png" and both.with_suffix(".pdf").exists()
    assert plots._FORMATS.get() == ("pdf",)  # the keyword does not leak


def test_geometry_figure(tmp_path):
    ws = Workspace(tmp_path)
    ws.plots.mkdir(parents=True)
    n = 20
    t = pd.Series(pd.date_range("2026-11-01T01:35", periods=n, freq="4min"))
    meta = pd.DataFrame({"image": [f"a{i}.fits" for i in range(n)], "sequence": "S1", "time": t,
                         "subsc_lat_deg": np.linspace(-10, 5, n), "subsc_lon_deg": np.linspace(350, 20, n),
                         "range_km": np.linspace(53, 52, n), "phase_deg": np.linspace(60, 58, n),
                         "subsolar_lat_deg": -5.0})
    pdf = plots.plot_geometry(ws, meta, plots._seq_colors(["S1"]), body="Didymos")
    assert pdf == ws.plots / "02_geometry.pdf" and pdf.exists()


def test_length_units():
    assert plots._unit_for_radius(0.38) == ("m", 1e3)  # Didymos
    assert plots._unit_for_radius(262.7) == ("km", 1.0)  # Vesta
    assert plots._unit_for_radius(None) == ("km", 1.0)
    assert plots._unit_for_values([0.01, -0.02, 0.03]) == ("m", 1e3)
    assert plots._unit_for_values([1.5, -2.0, 0.3]) == ("km", 1.0)


def test_sequence_colours_follow_the_shared_cycle():
    c = plots._seq_colors(["a", "b", "c"])
    assert list(c.values()) == list(plots.FIG.CYCLE[:3])
