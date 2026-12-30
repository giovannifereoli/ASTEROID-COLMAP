"""Least-squares matching and the track refinement built on it."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from asteroid_colmap.camera import get_camera
from asteroid_colmap.lsm import LSMOptions, SplineImage, lsm, templates, window_offsets
from asteroid_colmap.refine import plane_warps, point_normals


def _texture(n=400, seed=0):
    return ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=(n, n)), 2.0)


def _warp(img, A, t, c, gain=1.0, offset=0.0):
    """Image 2 with I2(A (x - c) + c + t) = gain I1(x) + offset (COLMAP pixel coordinates)."""
    n = img.shape[0]
    yy, xx = np.mgrid[:n, :n] + 0.5
    X2 = np.stack([xx.ravel(), yy.ravel()])
    X1 = np.linalg.solve(A, X2 - (c + t)[:, None]) + c[:, None]
    out = ndimage.map_coordinates(img, [X1[1] - 0.5, X1[0] - 0.5], order=5).reshape(n, n)
    return gain * out + offset


def test_window_offsets_normalised():
    gx, gy, w = window_offsets(3)
    assert gx.shape == gy.shape == w.shape == (49,)
    assert np.isclose(w.sum(), 1.0)
    assert gx[0] == -3 and gy[0] == -3 and gx[1] == -2 and gy[1] == -3  # row-major


def test_spline_image_matches_pixels_and_is_nan_outside():
    img = _texture(64)
    S = SplineImage(img)
    assert np.allclose(S.sample(np.array([10.5, 20.5]), np.array([5.5, 30.5])),
                       [img[5, 10], img[30, 20]], atol=1e-10)
    assert np.isnan(S.sample(np.array([0.2]), np.array([10.0]))).all()


def test_lsm_recovers_affine_shift_and_radiometry():
    img = _texture()
    A = np.array([[1.04, 0.06], [-0.05, 0.98]])
    c, t = np.array([200.0, 200.0]), np.array([2.3, -1.6])
    S1, S2 = SplineImage(img), SplineImage(_warp(img, A, t, c, gain=1.7, offset=3.0))
    uv1 = np.random.default_rng(1).uniform(80, 320, size=(200, 2))
    truth = (uv1 - c) @ A.T + c + t
    start = truth + np.random.default_rng(2).uniform(-1, 1, size=truth.shape)
    r = lsm(S2, templates(S1, uv1, 10), start, opt=LSMOptions())
    assert r["ok"].mean() > 0.98
    assert np.abs(r["uv"] - truth)[r["ok"]].max() < 0.01
    assert np.allclose(r["A"][r["ok"]].mean(axis=0), A, atol=1e-3)
    assert np.isclose(np.median(r["gain"]), 1.7, atol=1e-2)


def test_lsm_shift_only_and_rejections():
    img = _texture()
    S = SplineImage(img)
    uv = np.array([[150.0, 160.0], [200.0, 210.0]])
    T = templates(S, uv, 7)
    r = lsm(S, T, uv + [[0.4, -0.3], [3.0, 0.0]],
            opt=LSMOptions(half_px=7, affine=False, max_shift_px=1.0))
    assert r["ok"][0] and np.abs(r["uv"][0] - uv[0]).max() < 1e-3
    assert not r["ok"][1]  # moved more than max_shift_px
    # a complete template whose window would leave the image
    r = lsm(S, T[:1], np.array([[4.0, 200.0]]), opt=LSMOptions(half_px=7, max_shift_px=1e3))
    assert not r["ok"][0]


def test_point_normals_of_a_plane_face_the_cameras():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(-1, 1, 300), rng.uniform(-1, 1, 300), np.zeros(300)])
    n = point_normals(X, X + [0.3, 0.0, 5.0], k=12)
    assert np.allclose(n, [0, 0, 1], atol=1e-6)


def test_plane_warps_match_finite_differences():
    cam = get_camera("dawn_fc2_f1")
    X = np.array([[0.0, 0.0, 0.0]])
    n = np.array([[0.0, 0.0, 1.0]])
    C1, C2 = np.array([[0.0, 0.0, 100.0]]), np.array([[60.0, 5.0, 80.0]])

    def look(C):  # camera at C looking at the origin
        z = -C[0] / np.linalg.norm(C[0])
        x = np.cross([0.0, 1.0, 0.0], z)
        x /= np.linalg.norm(x)
        return np.stack([x, np.cross(z, x), z])[None]

    R1, R2 = look(C1), look(C2)
    uv1 = cam.project((X - C1[0]) @ R1[0].T)
    A = plane_warps(cam, uv1, R1, C1, R2, C2, X, n)[0]
    # numeric check: map a pixel offset through the ground plane z = 0
    def through(du):
        ray = R1[0].T @ cam.pixel_rays(uv1[0, 0] + du[0], uv1[0, 1] + du[1])
        P = C1[0] + (-C1[0, 2] / ray[2]) * ray
        return cam.project((P - C2[0]) @ R2[0].T)[0]
    J = np.column_stack([(through([0.5, 0]) - through([-0.5, 0])), (through([0, 0.5]) - through([0, -0.5]))])
    assert np.allclose(A, J, atol=1e-3)
    assert not np.allclose(A, np.eye(2), atol=0.05)  # oblique view: a real warp


def _synthetic_model(noise_px=0.7, seed=1):
    """Three Dawn FC views of a textured plane z = 0 at 1,000 km, and 36 surface points.

    Camera 0 looks straight down (it holds every anchor); cameras 1 and 2 are tilted by
    +-12 degrees about y. Their measurements are the true projections plus up to
    ``noise_px`` of uniform random error per axis, as from SIFT.
    """
    import pandas as pd

    from asteroid_colmap.model_io import SparseModel

    cam = get_camera("dawn_fc2_f1")
    rng = np.random.default_rng(seed)
    tex = ndimage.gaussian_filter(rng.normal(size=(800, 800)), 2.5)  # 0.1 km cells, +-40 km

    def surface(x, y):
        return ndimage.map_coordinates(tex, [y / 0.1 + 400, x / 0.1 + 400], order=3)

    R0 = np.diag([1.0, -1.0, -1.0])
    C0 = np.array([0.0, 0.0, 1000.0])
    images, frames = [], {}
    for k, a in enumerate(np.radians([0.0, 12.0, -12.0])):
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        R, C = R0 @ Ry.T, Ry @ C0
        vv, uu = np.mgrid[:cam.height, :cam.width] + 0.5
        d = cam.pixel_rays(uu.ravel(), vv.ravel()) @ R  # world directions (rows of R^T x)
        X = C + (-C[2] / d[:, 2])[:, None] * d
        frames[f"img{k}"] = surface(X[:, 0], X[:, 1]).reshape(cam.height, cam.width)
        images.append({"image_id": k + 1, "name": f"img{k}", "camera_id": 1, "R": R, "center": C})
    images = pd.DataFrame(images)
    g = np.linspace(-15, 15, 6)
    P = np.array([[x, y, 0.0] for x in g for y in g])
    points = pd.DataFrame({"point3d_id": np.arange(1, len(P) + 1), "x": P[:, 0], "y": P[:, 1],
                           "z": P[:, 2]})
    rows = []
    for _, im in images.iterrows():
        uv = cam.project((P - im.center) @ im.R.T)
        if im.image_id > 1:
            uv = uv + rng.uniform(-noise_px, noise_px, size=uv.shape)
        for j, (u, v) in enumerate(uv):
            rows.append({"point3d_id": j + 1, "image_id": im.image_id, "point2d_idx": j,
                         "u": u, "v": v})
    true = {(r["image_id"], r["point3d_id"]): cam.project((P[r["point3d_id"] - 1] - images.center[r["image_id"] - 1])
                                                       @ images.R[r["image_id"] - 1].T)[0] for r in rows}
    model = SparseModel(cameras=pd.DataFrame(), images=images, points=points,
                        observations=pd.DataFrame(rows))
    return model, frames, cam, true


def test_refine_model_recovers_noisy_keypoints():
    from asteroid_colmap.refine import RefineOptions, refine_model

    model, frames, cam, true = _synthetic_model()
    # one measurement in image 3 is a wrong match: its window shows unrelated terrain
    bad = model.observations.index[(model.observations.image_id == 3)
                                   & (model.observations.point3d_id == 8)][0]
    model.observations.loc[bad, ["u", "v"]] += 60.0
    obs, stats = refine_model(model, frames.__getitem__, cam, progress=False)
    assert obs.anchor.groupby(obs.point3d_id).sum().eq(1).all()
    assert (obs.loc[obs.anchor, "image_id"] == 1).all()  # the view straight down
    meas = obs[~obs.anchor].drop(index=bad)
    err_sift = np.hypot(*(meas[["u_sift", "v_sift"]].to_numpy()
                          - np.array([true[k] for k in zip(meas.image_id, meas.point3d_id)])).T)
    err = np.hypot(*(meas[["u", "v"]].to_numpy()
                     - np.array([true[k] for k in zip(meas.image_id, meas.point3d_id)])).T)
    assert meas.refined.all() and meas.keep.all()
    assert np.median(err_sift) > 0.3 and np.median(err) < 0.03 and err.max() < 0.1
    assert not obs.loc[bad, "refined"] and not obs.loc[bad, "keep"]
    assert stats["num_accepted"] == len(meas) and stats["num_kept_unrefined"] == 0
    # keep_unrefined keeps the failed measurement where SIFT put it
    obs2, stats2 = refine_model(model, frames.__getitem__, cam, RefineOptions(keep_unrefined=True),
                                progress=False)
    assert obs2.loc[bad, "keep"] and not obs2.loc[bad, "refined"]
    assert obs2.loc[bad, "u"] == obs2.loc[bad, "u_sift"] and stats2["num_kept_unrefined"] == 1
