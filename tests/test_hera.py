"""Hera support: presets, SPICE kernel handling, PDS4 reading, ingest helpers, masks."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from asteroid_colmap.camera import SPICE_FRAMES, get_camera
from asteroid_colmap.catalog import pixel_frames
from asteroid_colmap.config import DATASETS, DIDYMOS, DIMORPHOS, get_dataset
from asteroid_colmap.geometry import body_from_j2000, local_axes, matrix_to_quat, quat_to_matrix
from asteroid_colmap.ingest import _sequences, camera_hint, find_products, read_times
from asteroid_colmap.metadata import body_rotation, label_geometry
from asteroid_colmap.pds4 import read_image, read_label
from asteroid_colmap.preprocess import (ALL_FLIPS, apply_flip, body_mask, excluded_mask,
                                        stored_index)
from asteroid_colmap.spice import (file_date_range, metakernel_files, parse_text_kernel,
                                   select_kernels, write_metakernel)


# --------------------------------------------------------------------------- presets

def test_afc_cameras_are_the_ik_constants():
    for key, k1 in (("hera_afc1", -1.28449), ("hera_afc2", -0.40565)):
        cam = get_camera(key)
        assert cam.width == cam.height == 1020
        assert np.allclose(cam.colmap_params, [10600, 10600, 510, 510, k1, 0, 0, 0])
        assert key in SPICE_FRAMES
        # 5.5 deg field of view
        assert np.isclose(np.degrees(2 * np.arctan(510 / cam.fx)), 5.51, atol=0.01)


def test_hera_datasets():
    for key in ("hera-didymos", "hera-dimorphos"):
        ds = get_dataset(key)
        assert ds.source == "spice" and ds.observer == "HERA" and ds.camera == "hera_afc1"
        assert ds.body.naif_name and ds.body.spice_frame
        assert set(ds.flips) == set(ALL_FLIPS)
    assert get_dataset("hera-dimorphos").mask_component == "predicted"
    assert get_dataset("hera-didymos").exclude_bodies == ("DIMORPHOS",)
    assert DATASETS["vesta-rc3"].tuning.max_height_km == 60.0  # results in examples/


def test_didymos_rotation_period():
    assert np.isclose(360.0 / DIDYMOS.w_rate_deg_per_day * 24, 2.26, atol=1e-3)
    assert DIMORPHOS.rotation_is_approximate and not DIDYMOS.rotation_is_approximate


# --------------------------------------------------------------------------- body rotation

def _row(utc="2026-11-20T12:00:00", **extra):
    return pd.Series({"utc": utc, "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0,
                      "sc2tgt_x_km": 0.0, "sc2tgt_y_km": 0.0, "sc2tgt_z_km": 20.0,
                      "sc2sun_x_km": 1e8, "sc2sun_y_km": 0.0, "sc2sun_z_km": 0.0, **extra})


def test_body_rotation_prefers_spice_quaternion():
    R = quat_to_matrix([0.9, 0.1, -0.3, 0.2] / np.linalg.norm([0.9, 0.1, -0.3, 0.2]))
    q = matrix_to_quat(R)
    row = _row(bf_qw=q[0], bf_qx=q[1], bf_qy=q[2], bf_qz=q[3])
    assert np.allclose(body_rotation(row, DIDYMOS), R)
    model = body_from_j2000(DIDYMOS, dt.datetime(2026, 11, 20, 12))
    assert np.allclose(body_rotation(_row(), DIDYMOS), model)
    assert np.allclose(body_rotation(_row(bf_qw=np.nan, bf_qx=np.nan, bf_qy=np.nan, bf_qz=np.nan),
                                     DIDYMOS), model)
    with pytest.raises(ValueError):
        body_rotation(_row(), DIMORPHOS)
    g = label_geometry(row, DIDYMOS)
    assert np.allclose(g["sc_bf"], R @ [0.0, 0.0, -20.0])


def test_local_axes_on_the_pole():
    for C in ([0.0, 0.0, 5.0], [0.0, 0.0, -5.0]):
        E = local_axes(np.array(C))
        assert np.all(np.isfinite(E)) and np.allclose(E @ E.T, np.eye(3))
        assert np.isclose(np.linalg.det(E), 1.0)


# --------------------------------------------------------------------------- orientations

@pytest.mark.parametrize("flip", ALL_FLIPS)
def test_stored_index_inverts_apply_flip(flip):
    img = np.arange(6 * 4).reshape(6, 4)
    out = apply_flip(img, flip)
    r, c = np.mgrid[:out.shape[0], :out.shape[1]]
    sr, sc = stored_index(r, c, flip, out.shape)
    assert np.array_equal(img[sr.astype(int), sc.astype(int)], out)


def test_pixel_frames_with_a_transposed_orientation():
    cam = get_camera("hera_afc1")
    img = np.arange(cam.height * cam.width).reshape(cam.height, cam.width)
    png = apply_flip(img, "rot90")
    u, v = np.array([10.5, 700.5]), np.array([3.5, 1000.5])
    f = pixel_frames(u, v, "rot90", cam)
    assert np.array_equal(img[f["fits_row"].astype(int), f["fits_col"].astype(int)],
                          png[(v - 0.5).astype(int), (u - 0.5).astype(int)])


def test_body_mask_picks_the_predicted_component():
    img = np.zeros((64, 64))
    img[5:40, 5:40] = 1.0  # large body
    img[48:56, 48:56] = 1.0  # small target
    assert body_mask(img)[20, 20] and not body_mask(img)[50, 50]
    pred = np.zeros((16, 16), bool)
    pred[12:14, 12:14] = True  # decimated grid, step 4: pixels 50-54
    m = body_mask(img, predicted=pred, step=4)
    assert m[50, 50] and not m[20, 20]


def test_excluded_mask_masks_the_nearer_body_only():
    cam = get_camera("hera_afc1")
    # target on the boresight 20 km away; the other body 2 km closer, 100 px to the right
    off = 100 / cam.fx
    row = _row(utc="2026-11-20T12:00:00", bf_qw=1.0, bf_qx=0.0, bf_qy=0.0, bf_qz=0.0,
               excl0_x_km=18.0 * off, excl0_y_km=0.0, excl0_z_km=18.0, excl0_radius_km=0.09)
    m = excluded_mask(row, DIDYMOS, cam, margin_px=0)
    v = int(cam.cy)
    assert m[v, int(cam.cx + 100)] and not m[v, int(cam.cx)]
    # behind the target: hidden where the target covers it
    row_behind = row.copy()
    row_behind[["excl0_x_km", "excl0_z_km"]] = [22.0 * 5 / cam.fx, 22.0]
    assert not excluded_mask(row_behind, DIDYMOS, cam, margin_px=0)[v, int(cam.cx + 5)]
    assert not excluded_mask(_row(), DIDYMOS, cam).any()  # no excl columns


# --------------------------------------------------------------------------- SPICE text kernels

MK = r"""KPL/MK
\begindata
     PATH_VALUES       = ( '..' )
     PATH_SYMBOLS      = ( 'KERNELS' )
     KERNELS_TO_LOAD   = ( '$KERNELS/fk/hera_v16.tf'
                           '$KERNELS/ik/hera_afc_v06.ti'
                           '$KERNELS/ik/hera_tiri_v03.ti'
                           '$KERNELS/spk/didymos_fsp_000005_260701_270701_v01.bsp'
                           '$KERNELS/ck/hera_sc_meas_260101_260131_s260914_v01.bc'
                           '$KERNELS/ck/hera_sc_meas_261101_261105_s261102_v01.bc'
                           '$KERNELS/ck/hera_juventas_sc_cruise_v03.bc'
                           '$KERNELS/dsk/g_01165mm_spc_obj_didy_0000n00000_v003.bds' )
\begintext
\begindata
      SKD_VERSION = 'v182_20261105_002'
      BODY-658030_PM = ( 0.0  3823.0088495575224   0.0 )
      BODY-658030_RADII += ( 0.4095 0.4005 0.3035 )
      SOME_EXP = 1.5D-3
\begintext
"""


def test_parse_text_kernel():
    v = parse_text_kernel(MK)
    assert v["PATH_SYMBOLS"] == ["KERNELS"] and v["SKD_VERSION"] == ["v182_20261105_002"]
    assert v["BODY-658030_PM"] == [0.0, 3823.0088495575224, 0.0]
    assert v["BODY-658030_RADII"] == [0.4095, 0.4005, 0.3035]
    assert v["SOME_EXP"] == [1.5e-3]
    assert len(metakernel_files(MK)) == 8


def test_kernel_selection():
    assert file_date_range("didymos_fsp_000005_260630_270701_v01.bc") == (
        dt.date(2026, 6, 30), dt.date(2027, 7, 1))
    assert file_date_range("hera_step_261102_v01.tsc") is None
    sel = select_kernels(metakernel_files(MK), dt.date(2026, 11, 2), dt.date(2026, 11, 3))
    names = [Path(f).name for f in sel]
    assert names == ["hera_v16.tf", "hera_afc_v06.ti", "didymos_fsp_000005_260701_270701_v01.bsp",
                     "hera_sc_meas_261101_261105_s261102_v01.bc"]
    assert any("/dsk/" in f for f in select_kernels(metakernel_files(MK), keep_dsk=True))


def test_write_metakernel_splits_long_paths(tmp_path):
    root = tmp_path / ("x" * 90) / "kernels (9-19-26 11:30\u202fAM)"
    mk = write_metakernel(tmp_path / "local.tm", root, ["$KERNELS/lsk/naif0012.tls"])
    v = parse_text_kernel(mk.read_text())
    assert "".join(s.rstrip("+") for s in v["PATH_VALUES"]) == str(root.resolve())
    assert v["KERNELS_TO_LOAD"] == ["$KERNELS/lsk/naif0012.tls"]


# --------------------------------------------------------------------------- PDS4 and ingest

PDS4 = """<?xml version="1.0" encoding="UTF-8"?>
<Product_Observational xmlns="http://pds.nasa.gov/pds4/pds/v1">
  <Identification_Area><logical_identifier>urn:esa:psa:hera_afc:data_raw:afc1_test</logical_identifier></Identification_Area>
  <Observation_Area>
    <Time_Coordinates><start_date_time>2026-11-04T01:00:00.000Z</start_date_time>
      <stop_date_time>2026-11-04T01:00:00.100Z</stop_date_time></Time_Coordinates>
    <Observing_System><Observing_System_Component><name>Asteroid Framing Camera AFC-1</name>
      <type>Instrument</type></Observing_System_Component></Observing_System>
    <Target_Identification><name>Didymos</name><type>Asteroid</type></Target_Identification>
  </Observation_Area>
  <File_Area_Observational>
    <File><file_name>afc1_test.img</file_name></File>
    <Array_2D_Image>
      <offset unit="byte">16</offset><axes>2</axes><axis_index_order>Last Index Fastest</axis_index_order>
      <Element_Array><data_type>UnsignedMSB2</data_type><scaling_factor>0.5</scaling_factor>
        <value_offset>10</value_offset></Element_Array>
      <Axis_Array><axis_name>Line</axis_name><elements>3</elements><sequence_number>1</sequence_number></Axis_Array>
      <Axis_Array><axis_name>Sample</axis_name><elements>4</elements><sequence_number>2</sequence_number></Axis_Array>
    </Array_2D_Image>
  </File_Area_Observational>
</Product_Observational>
"""


def test_pds4_label_and_image(tmp_path):
    (tmp_path / "afc1_test.xml").write_text(PDS4)
    data = np.arange(12, dtype=">u2").reshape(3, 4)
    (tmp_path / "afc1_test.img").write_bytes(b"\0" * 16 + data.tobytes())
    lab = read_label(tmp_path / "afc1_test.xml")
    assert lab["mid"] == dt.datetime(2026, 11, 4, 1, 0, 0, 50000)
    assert np.isclose(lab["exposure_ms"], 100.0)
    assert lab["target"] == "Didymos" and lab["array"]["shape"] == (3, 4)
    img = read_image(tmp_path / "afc1_test.xml")
    assert np.allclose(img, data * 0.5 + 10)
    prods = find_products([tmp_path])
    assert len(prods) == 1 and prods[0]["hint"] == "hera_afc1"
    assert prods[0]["path"].name == "afc1_test.xml"


def test_camera_hint():
    assert camera_hint("HERA AFC-2 image") == "hera_afc2"
    assert camera_hint("afc_1_20261104.fits") == "hera_afc1"
    assert camera_hint("AFC-1 and AFC-2") is None
    assert camera_hint("FC21B0003112") is None


def test_times_csv_and_sequences(tmp_path):
    p = tmp_path / "times.csv"
    p.write_text("file,utc,camera\nimg_a.png,2026-11-04T01:00:00Z,hera_afc2\nimg_b,2026-11-04T05:00:00,\n")
    t = read_times(p)
    assert t.loc["img_a", "camera"] == "hera_afc2" and t.loc["img_a.png", "utc"].hour == 1
    times = pd.Series(pd.to_datetime(["2026-11-04T01:00", "2026-11-04T01:10", "2026-11-04T05:00"]))
    seq = _sequences(times, 2.0)
    assert seq[0] == seq[1] == "20261104T0100" and seq[2] == "20261104T0500"


# --------------------------------------------------------------------------- SPICE geometry

KERNELS = os.environ.get("ASTEROID_COLMAP_HERA_KERNELS")


@pytest.mark.skipif(not KERNELS, reason="set ASTEROID_COLMAP_HERA_KERNELS to a folder with "
                                        "naif0012.tls, hera_v16.tf and hera_didymos_v06.tpc")
def test_didymos_model_matches_spice():
    spiceypy = pytest.importorskip("spiceypy")
    spiceypy.kclear()
    for f in ("naif0012.tls", "hera_v16.tf", "hera_didymos_v06.tpc"):
        spiceypy.furnsh(str(next(Path(KERNELS).rglob(f))))
    for utc in ("2026-11-20T12:00:00", "2027-01-15T03:21:07.250"):
        M = np.array(spiceypy.pxform("J2000", "DIDYMOS_FIXED", spiceypy.str2et(utc)))
        R = body_from_j2000(DIDYMOS, dt.datetime.fromisoformat(utc))
        angle = np.degrees(np.arccos(np.clip((np.trace(M @ R.T) - 1) / 2, -1, 1))) * 3600
        assert angle < 1.0  # arcsec
        assert np.allclose(quat_to_matrix(spiceypy.m2q(M)), M)
    spiceypy.kclear()
