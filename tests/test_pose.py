import datetime as dt

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from asteroid_colmap.geometry import body_from_j2000, rotation_angle_deg
from asteroid_colmap.geometry import matrix_to_quat
from asteroid_colmap.ncc import estimate_pose
from asteroid_colmap.pose import (PoseOptions, _covariance_columns, dedup_matches, fit_trajectory,
                                  local_axes, map_covariance, map_scatter, match_sigma,
                                  nees_interval, noise_table, pose_covariances, pose_error,
                                  posit_pose, relative_poses, rtn_axes, solve_pnp, solve_pose)

rng = np.random.default_rng(0)


def look_at(C):
    z = -C / np.linalg.norm(C)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return np.vstack([x, np.cross(z, x), z])


def scene(camera, n=400, range_km=5500.0):
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    C = range_km * d
    u = rng.normal(size=(4 * n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    u = u[u @ d > 0.3][:n]
    X = 250.0 * u * rng.uniform(0.95, 1.05, size=(len(u), 1))
    R = look_at(C)
    return X, camera.project((X - C) @ R.T), R, C


def with_outliers(uv, fraction=0.15):
    uv = uv + rng.normal(scale=0.3, size=uv.shape)
    out = rng.random(len(uv)) < fraction
    uv[out] += rng.uniform(10.0, 50.0, size=(out.sum(), 2)) * rng.choice([-1, 1], size=(out.sum(), 2))
    return uv, out


def test_posit_pose_is_exact_without_noise(camera):
    for _ in range(5):
        X, uv, R, C = scene(camera, n=50)
        R2, C2 = posit_pose(X, camera.pixel_rays(uv[:, 0], uv[:, 1]))
        assert rotation_angle_deg(R2, R) * 3600 < 0.01
        np.testing.assert_allclose(C2, C, atol=1e-4)


def test_solve_pnp_rejects_outliers(camera):
    X, uv, R, C = scene(camera)
    uv, out = with_outliers(uv)
    R2, C2, inl = solve_pnp(X, uv, camera)
    assert not inl[out].any()
    assert inl[~out].mean() > 0.95
    assert rotation_angle_deg(R2, R) * 3600 < 150  # 1-sigma is ~35" per axis here
    assert np.linalg.norm(C2 - C) < 5.0


def test_solve_pnp_needs_four_points(camera):
    X, uv, _, _ = scene(camera, n=3)
    R, C, inl = solve_pnp(X, uv, camera)
    assert R is None and C is None
    assert inl.tolist() == [False] * 3


def test_solve_pose_with_outliers(camera):
    X, uv, R, C = scene(camera)
    uv, out = with_outliers(uv)
    uv[0] = np.nan
    rp = solve_pose(X, uv, camera)
    assert rp.success
    assert not rp.inliers[out].any() and not rp.inliers[0]
    assert rp.inliers[~out].mean() > 0.95
    assert rp.rms_px == pytest.approx(0.3 * np.sqrt(2), rel=0.15)
    assert rp.range_km == pytest.approx(np.linalg.norm(C), abs=1.0)
    uv_c, sigma_c = rp.target_px(camera)
    assert np.all(np.abs(uv_c - camera.project(R @ -C)[0]) < 4 * sigma_c)
    assert np.all(sigma_c < 0.2)


def test_solve_pose_covariance_matches_scatter(camera):
    X, uv, R, C = scene(camera)
    E = local_axes(C)
    z = []
    for _ in range(30):
        rp = solve_pose(X, uv + rng.normal(scale=0.3, size=uv.shape), camera)
        rot = Rotation.from_matrix(rp.R @ R.T).as_rotvec() * 206264.806
        z.append(np.r_[rot / rp.attitude_sigma_arcsec(), E @ (rp.C - C) / rp.position_sigma_km()])
    z = np.array(z)
    assert 0.7 < np.sqrt(np.mean(z**2)) < 1.4
    sig = rp.position_sigma_km()
    assert sig[0] < sig[1] and sig[0] < sig[2]  # the range is better determined than the side


def test_nees_of_monte_carlo_errors_is_chi_square(camera):
    """Against the true pose, the NEES of position, attitude and both average 3, 3 and 6."""
    X, uv, R, C = scene(camera)
    n = 40
    nees = {"position": [], "attitude": [], "pose": []}
    for _ in range(n):
        rp = solve_pose(X, uv + rng.normal(scale=0.3, size=uv.shape), camera)
        err = pose_error(rp, R, C, local_axes(C))
        for k in nees:
            nees[k].append(err[k])
        rotvec = Rotation.from_matrix(rp.R @ R.T).as_rotvec() * 206264.806
        np.testing.assert_allclose(err["euler_arcsec"], rotvec, atol=0.02)  # second order only
        np.testing.assert_allclose(err["rtn_km"], local_axes(C) @ (rp.C - C))
    for k, dof in (("position", 3), ("attitude", 3), ("pose", 6)):
        lo, hi = nees_interval(dof, n, level=0.99)
        assert lo < np.mean(nees[k]) < hi, (k, np.mean(nees[k]), lo, hi)
    biased = pose_error(rp, R, C + 3 * np.sqrt(np.diag(rp.covariance[3:, 3:])))
    assert biased["position"] > nees_interval(3)[1]  # a 3-sigma offset of the reference shows


def test_nees_interval():
    assert nees_interval(3) == pytest.approx((0.2158, 9.3484), abs=1e-3)
    lo, hi = nees_interval(3, n=100)
    assert lo < 3 < hi and hi - lo < 1.0


def test_pose_covariance_columns_round_trip():
    A = rng.normal(size=(6, 6))
    S = A @ A.T * 1e-6
    P = S[3:, 3:]
    row = {**_covariance_columns(S), "cov_xx_km2": P[0, 0], "cov_xy_km2": P[0, 1],
           "cov_xz_km2": P[0, 2], "cov_yy_km2": P[1, 1], "cov_yz_km2": P[1, 2],
           "cov_zz_km2": P[2, 2]}
    np.testing.assert_allclose(pose_covariances(pd.DataFrame([row]))[0], S, rtol=1e-12)


def test_rtn_axes_on_a_circular_orbit(body):
    t0 = dt.datetime(2011, 7, 24, 6, 0, 0)
    w = 2 * np.pi / 24.0  # rad/h
    rows = []
    for k in range(6):
        h = 0.5 * k
        r = 5000.0 * np.array([np.cos(w * h), np.sin(w * h), 0.0])
        rows.append({"image": f"im{k}.png", "sequence": "S", "utc": (t0 + dt.timedelta(hours=h)).isoformat(),
                     "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0,
                     "sc2tgt_x_km": -r[0], "sc2tgt_y_km": -r[1], "sc2tgt_z_km": -r[2],
                     "sc2sun_x_km": 1e8, "sc2sun_y_km": 0.0, "sc2sun_z_km": 0.0,
                     "bf_qw": 1.0, "bf_qx": 0.0, "bf_qy": 0.0, "bf_qz": 0.0})  # body frame = J2000
    rows.append({**rows[0], "image": "lone.png", "sequence": "L"})
    axes = rtn_axes(pd.DataFrame(rows), body)
    assert "lone.png" not in axes  # one image: no velocity
    for k in range(6):
        a = w * 0.5 * k
        np.testing.assert_allclose(axes[f"im{k}.png"], [[np.cos(a), np.sin(a), 0],
                                                        [-np.sin(a), np.cos(a), 0],
                                                        [0, 0, 1]], atol=1e-6)


def test_solve_pose_fails_with_too_few_points(camera):
    X, uv, _, _ = scene(camera, n=8)
    rp = solve_pose(X, uv, camera)
    assert not rp.success
    assert np.isnan(rp.R).all() and np.isnan(rp.C).all()


def test_local_axes_are_orthonormal():
    C = np.array([1102.5, -2285.0, -4857.1])
    E = local_axes(C)
    np.testing.assert_allclose(E @ E.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(E[0], C / np.linalg.norm(C))
    assert E[1, 2] == pytest.approx(0.0)
    assert E[2, 2] > 0


def trajectory_rows(body, sequence, n, sigma_km=(0.1, 0.4, 0.4)):
    t0 = dt.datetime(2011, 7, 24, 6, 0, 0)
    rows = []
    for k in range(n):
        h = 5.0 * k / max(n - 1, 1)
        t = t0 + dt.timedelta(hours=h)
        y = np.array([3000.0, -2000.0, 4000.0]) + np.array([10.0, 5.0, -3.0]) * h \
            + 0.5 * np.array([0.5, -0.2, 0.1]) * h**2
        Rb = body_from_j2000(body, t)
        C = Rb @ y
        E = local_axes(C)
        P = E.T @ np.diag(np.square(sigma_km)) @ E  # body-fixed
        noisy = y + Rb.T @ E.T @ (np.asarray(sigma_km) * rng.normal(size=3))
        rows.append({
            "image": f"{sequence}_{k:03d}.png", "sequence": sequence, "success": True,
            "utc": t.isoformat(timespec="milliseconds"),
            "j2000_x_km": noisy[0], "j2000_y_km": noisy[1], "j2000_z_km": noisy[2],
            "cov_xx_km2": P[0, 0], "cov_xy_km2": P[0, 1], "cov_xz_km2": P[0, 2],
            "cov_yy_km2": P[1, 1], "cov_yz_km2": P[1, 2], "cov_zz_km2": P[2, 2],
            "label_x_km": C[0], "label_y_km": C[1], "label_z_km": C[2]})
    return rows


def test_fit_trajectory_chi2_and_smoothing(body):
    rel = pd.DataFrame(trajectory_rows(body, "A", 200) + trajectory_rows(body, "B", 2))
    traj = fit_trajectory(rel, body, degree=2)
    assert set(traj.sequence) == {"A"} and len(traj) == 200
    assert (traj.degree == 2).all()
    assert traj.chi2_dof.iloc[0] == pytest.approx(1.0, abs=0.25)
    err = traj[["range_minus_label_km", "east_minus_label_km", "north_minus_label_km"]].to_numpy()
    sig = traj[["sigma_range_km", "sigma_east_km", "sigma_north_km"]].to_numpy()
    assert np.sqrt(np.mean((err / sig) ** 2)) < 2.0
    assert np.sqrt(np.mean(err[:, 1] ** 2)) < 0.4 / 3  # smoothing beats a single image
    resid = traj[["residual_range_km", "residual_east_km", "residual_north_km"]].to_numpy()
    assert np.std(resid, axis=0) == pytest.approx([0.1, 0.4, 0.4], rel=0.2)


def test_fit_trajectory_skips_short_sequences(body):
    rel = pd.DataFrame(trajectory_rows(body, "B", 2))
    assert fit_trajectory(rel, body).empty
    short = fit_trajectory(pd.DataFrame(trajectory_rows(body, "C", 3)), body, degree=2)
    assert (short.degree == 1).all()


def test_summarize_relative_mean_and_median():
    import pandas as pd

    from asteroid_colmap.pose import summarize_relative

    rel = pd.DataFrame({"success": [True] * 3, "num_inliers": [10, 12, 14], "rms_px": [0.2] * 3,
                        "range_km": [100.0] * 3, "range_minus_label_km": [0.0, 1.0, 5.0]})
    s = summarize_relative(rel)
    assert s["mean_range_minus_label_km"] == 2.0 and s["median_range_minus_label_km"] == 1.0


def test_dedup_matches_keeps_the_best_of_each_cluster():
    uv = np.array([[10.0, 10.0], [12.0, 11.0], [13.0, 13.0], [100.0, 100.0], [np.nan, 5.0],
                   [104.5, 100.0]])
    score = np.array([0.90, 0.95, 0.80, 0.99, 1.0, 0.5])
    keep = dedup_matches(uv, score, 4.0)
    # 1 beats 0 (2.2 px) and 2 (2.2 px); 3 and 5 are 4.5 px apart; NaN is never kept
    np.testing.assert_array_equal(keep, [False, True, False, True, False, True])
    np.testing.assert_array_equal(dedup_matches(uv, score, 0.0), np.isfinite(uv).all(axis=1))


def test_noise_table_recovers_the_noise_against_the_peak():
    n = 40000
    ncc = rng.uniform(0.8, 1.0, n)
    true = 0.05 + 2.0 * (1.0 - ncc)  # px, 0.45 at 0.8 down to 0.05 at 1
    res = rng.normal(size=(n, 2)) * true[:, None]
    res[:200] += 30.0  # outliers beyond max_px are ignored
    c, s = noise_table(ncc, res)
    assert len(c) >= 10 and np.all(np.diff(s) <= 0)
    np.testing.assert_allclose(s, 0.05 + 2.0 * (1.0 - c), rtol=0.12)
    sig = match_sigma(np.array([0.5, c[3], 1.0, np.nan]), (c, s), 0.3)
    np.testing.assert_allclose(sig[:3], [s[0], s[3], s[-1]])
    assert sig[3] == 0.3
    np.testing.assert_array_equal(match_sigma(np.array([0.9]), (np.array([]), np.array([])), 0.3),
                                  [0.3])


def test_estimate_pose_weights_per_match(camera):
    X, uv, R, C = scene(camera, n=600)
    sig = np.where(rng.random(len(X)) < 0.5, 0.05, 1.0)
    noisy = uv + rng.normal(size=uv.shape) * sig[:, None]
    R0 = Rotation.from_rotvec([2e-4, -1e-4, 5e-5]).as_matrix() @ R
    one = estimate_pose(X, noisy, R0, C, camera, sigma_px=0.3, k_sigma=10.0)
    same = estimate_pose(X, noisy, R0, C, camera, sigma_px=np.full(len(X), 0.3), k_sigma=10.0)
    np.testing.assert_allclose(one.R, same.R, atol=1e-12)
    w = estimate_pose(X, noisy, R0, C, camera, sigma_px=sig, k_sigma=10.0)
    # the weighted fit trusts the good half: a smaller covariance and a smaller error
    assert np.all(w.sigma_rot_arcsec < 0.5 * one.sigma_rot_arcsec)
    assert rotation_angle_deg(w.R, R) < rotation_angle_deg(one.R, R) + 1e-9


def test_attitude_prior_pulls_the_weak_mode(camera):
    X, uv, R, C = scene(camera, n=300)
    noisy = uv + rng.normal(scale=0.3, size=uv.shape)
    tilt = Rotation.from_rotvec([0.0, 3e-4, 0.0]).as_matrix() @ R  # 62 arcsec off the truth
    free = solve_pose(X, noisy, camera)
    tight = solve_pose(X, noisy, camera, PoseOptions(attitude_prior_arcsec=0.1), R_prior=tilt)
    assert rotation_angle_deg(tight.R, tilt) * 3600 < 1.0
    assert rotation_angle_deg(free.R, tilt) > 10 * rotation_angle_deg(tight.R, tilt)


def test_map_covariance_rotates_the_position_block():
    S = np.diag([1e-8, 4e-8, 9e-8, 0.5, 0.6, 0.9]) ** 1.0
    S[0, 4] = S[4, 0] = 1e-5  # rotation about x with the y offset
    R = Rotation.from_rotvec([0.3, -1.0, 0.4]).as_matrix()
    P = map_covariance(R, S)
    np.testing.assert_allclose(P[:3, :3], S[:3, :3])
    np.testing.assert_allclose(R @ P[3:, 3:] @ R.T, S[3:, 3:], atol=1e-12)
    np.testing.assert_allclose(P[:3, 3:] @ R.T, S[:3, 3:], atol=1e-15)


def _catalog(body, offsets):
    """Metadata and cameras.csv rows whose COLMAP poses differ from the label by ``offsets``
    (camera-frame rotation vector, camera-frame position), body frame = J2000."""
    t0 = dt.datetime(2011, 7, 24, 6, 0, 0)
    meta, cams = [], []
    for k, (rot, dpos) in enumerate(offsets):
        C = 5000.0 * np.array([np.cos(0.1 * k), np.sin(0.1 * k), 0.2])
        R = look_at(C)
        name = f"im{k}.png"
        meta.append({"image": name, "sequence": "S", "utc": (t0 + dt.timedelta(hours=k)).isoformat(),
                     **dict(zip(("qw", "qx", "qy", "qz"), matrix_to_quat(R))),
                     "sc2tgt_x_km": -C[0], "sc2tgt_y_km": -C[1], "sc2tgt_z_km": -C[2],
                     "sc2sun_x_km": 1e8, "sc2sun_y_km": 0.0, "sc2sun_z_km": 0.0,
                     "bf_qw": 1.0, "bf_qx": 0.0, "bf_qy": 0.0, "bf_qz": 0.0})
        Rs = Rotation.from_rotvec(rot).as_matrix() @ R
        Cs = C + R.T @ np.asarray(dpos, float)
        cams.append({"image": name, "registered": True,
                     **dict(zip(("sfm_qw", "sfm_qx", "sfm_qy", "sfm_qz"), matrix_to_quat(Rs))),
                     "sfm_x_km": Cs[0], "sfm_y_km": Cs[1], "sfm_z_km": Cs[2]})
    return pd.DataFrame(meta), pd.DataFrame(cams)


def test_map_scatter_is_the_second_moment_of_colmap_minus_label(body):
    offsets = [((1e-4, 0, 0), (0.0, 0.5, 0.0)), ((-1e-4, 0, 0), (0.0, -0.5, 0.0)),
               ((0, 0, 2e-4), (0.0, 0.0, 1.0)), ((0, 0, -2e-4), (0.0, 0.0, -1.0))]
    meta, cams = _catalog(body, offsets)
    S = map_scatter(cams, meta, body)
    d = np.array([np.r_[r, p] for r, p in offsets])
    full = d.T @ d / len(d)
    assert abs(full[0, 4]) > 1e-6  # the offsets pair rotations with shifts...
    np.testing.assert_allclose(S[:3, :3], full[:3, :3], atol=1e-12)
    np.testing.assert_allclose(S[3:, 3:], full[3:, 3:], atol=1e-9)
    assert not S[:3, 3:].any() and not S[3:, :3].any()  # ...but the cross terms are dropped
    assert map_scatter(cams.iloc[:2], meta, body) is None  # too few cameras


def test_relative_poses_dedup_noise_model_and_consider(camera, body):
    meta, _ = _catalog(body, [((0, 0, 0), (0, 0, 0))])
    g = meta.iloc[0]
    C = -np.array([g.sc2tgt_x_km, g.sc2tgt_y_km, g.sc2tgt_z_km])
    R = look_at(C)
    d = C / np.linalg.norm(C)
    u = rng.normal(size=(4000, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    X = 250.0 * u[u @ d > 0.3][:900]
    uv = camera.project((X - C) @ R.T)
    ncc = rng.uniform(0.85, 1.0, len(X))
    noisy = uv + rng.normal(size=uv.shape) * (0.03 + 1.5 * (1 - ncc))[:, None]
    m = pd.DataFrame({"image": g.image, "landmark_id": [f"L{i}" for i in range(len(X))],
                      "x_km": X[:, 0], "y_km": X[:, 1], "z_km": X[:, 2], "u": noisy[:, 0],
                      "v": noisy[:, 1], "ncc": ncc, "accepted": True})
    dup = m.iloc[:20].assign(u=m.u.iloc[:20] + 1.0, ncc=m.ncc.iloc[:20] - 0.05,
                             landmark_id=[f"D{i}" for i in range(20)])
    m = pd.concat([m, dup], ignore_index=True)
    S = np.diag([(20 / 206265) ** 2] * 3 + [0.5**2] * 3)
    rel = relative_poses(m, meta, body, camera, map_scatter=S, progress=False)
    r = rel.iloc[0]
    assert r.success and r.num_duplicates >= 20
    tab = rel.attrs["noise_table"]
    assert len(tab["ncc"]) >= 3 and tab["sigma_px"][0] > 2 * tab["sigma_px"][-1]
    assert r.consider_sigma_rx_arcsec > max(19.0, 2 * r.sigma_rx_arcsec)
    assert r.consider_sigma_rz_arcsec > 19.0  # one image: no RTN frame, so no RTN sigmas
    assert np.isfinite(r.nees_position_label_consider) and r.nees_position_label_consider < r.nees_position_label
    fixed = relative_poses(m, meta, body, camera, PoseOptions(noise_model="fixed", dedup_px=0.0),
                           progress=False).iloc[0]
    assert fixed.num_duplicates == 0 and fixed.sigma_rx_arcsec > r.sigma_rx_arcsec
    with pytest.raises(ValueError):
        relative_poses(m, meta, body, camera, PoseOptions(noise_model="nope"), progress=False)
