"""
Fit arm-to-world transform from detected calibration points.

Reads detected_points.npz (from detect.py) and fits a rigid or affine
transform from kinematics space (grid_user_cm) to world space.
Saves arm_transform.npz.

Optionally visualises the result with a point cloud from the first sample.

Usage:
    python -m lcgp.calibration.fit [--type rigid|affine]
    python -m lcgp.calibration.fit --visualize --server https://localhost:8443
"""

import argparse
import asyncio
import os

import numpy as np

CALIBRATION_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "calibration")

INLIER_THRESH_CM = 2.0
MIN_INLIER_RATIO = 0.7


# ── Transform fitting ──────────────────────────────────────────────

def fit_rigid(src, dst):
    """Fit rigid transform dst = R @ src + t using SVD (Procrustes)."""
    src_c = src.mean(axis=0)
    dst_c = dst.mean(axis=0)
    H = (src - src_c).T @ (dst - dst_c)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = dst_c - R @ src_c
    return R, t


def fit_affine(src, dst):
    """Fit affine transform dst = A @ src + t via least squares."""
    n = len(src)
    ones = np.ones((n, 1))
    X = np.hstack([src, ones])
    P, _, _, _ = np.linalg.lstsq(X, dst, rcond=None)
    A = P[:3, :].T
    t = P[3, :]
    return A, t


def _fit_fn(transform_type):
    if transform_type == "rigid":
        return fit_rigid
    elif transform_type == "affine":
        return fit_affine
    else:
        raise ValueError(f"Unknown transform type: {transform_type}")


def _min_samples(transform_type):
    return 3 if transform_type == "rigid" else 4


def fit_ransac(src, dst, transform_type="rigid",
               thresh=INLIER_THRESH_CM, min_ratio=MIN_INLIER_RATIO,
               max_iters=2000, rng_seed=42):
    """RANSAC transform fit. Returns (A, t, inlier_mask)."""
    n = len(src)
    fit = _fit_fn(transform_type)
    k = _min_samples(transform_type)
    rng = np.random.default_rng(rng_seed)
    best_inliers = None
    best_count = 0

    for _ in range(max_iters):
        idx = rng.choice(n, size=k, replace=False)
        A, t_vec = fit(src[idx], dst[idx])
        errors = np.linalg.norm((A @ src.T).T + t_vec - dst, axis=1)
        inliers = errors < thresh
        count = inliers.sum()
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_count < min_ratio * n:
        raise ValueError(
            f"RANSAC failed: only {best_count}/{n} inliers "
            f"({best_count/n*100:.0f}%), need {min_ratio*100:.0f}%"
        )

    A, t_vec = fit(src[best_inliers], dst[best_inliers])
    return A, t_vec, best_inliers


# ── Joint zero optimization ───────────────────────────────────────

TOOL_OFFSET_M = 0.0223  # must match collect.py

JOINT_NAMES_OPT = ["shoulder_pan", "shoulder_lift", "elbow_flex",
                   "wrist_flex"]


def _compute_kin_pts(samples, offsets):
    """Compute FK tip positions in user-cm for each sample with joint offsets.

    Args:
        samples: list of (joints_commanded_deg dict, world_pt)
        offsets: array of 4 joint zero corrections (degrees):
                 [pan, lift, elbow, wrist_flex]

    Returns:
        (N, 3) array of tip positions in user cm
    """
    from ..so101.analytical_kinematics import (
        _SHOULDER, _UA, _L1, _L2, _L3, _A1_0, _A2_0, _A3_0,
    )

    sx, sy, _ = _SHOULDER
    kin = []
    for joints_cmd, _ in samples:
        pan_rad = np.radians(joints_cmd['shoulder_pan'] + offsets[0])
        phi1 = _A1_0 - np.radians(joints_cmd['shoulder_lift'] + offsets[1])
        phi2 = phi1 - np.radians(joints_cmd['elbow_flex'] + offsets[2]) + (_A2_0 - _A1_0)
        phi3 = phi2 - np.radians(joints_cmd['wrist_flex'] + offsets[3]) + (_A3_0 - _A2_0)

        la_rz = _UA + _L1 * np.array([np.cos(phi1), np.sin(phi1)])
        w_rz  = la_rz + _L2 * np.array([np.cos(phi2), np.sin(phi2)])
        t_rz  = w_rz  + _L3 * np.array([np.cos(phi3), np.sin(phi3)])

        if TOOL_OFFSET_M != 0:
            t_rz = t_rz + TOOL_OFFSET_M * np.array([np.cos(phi3), np.sin(phi3)])

        cos_pan = np.cos(pan_rad)
        sin_pan = np.sin(pan_rad)
        mj_x = sx + t_rz[0] * cos_pan
        mj_y = sy - t_rz[0] * sin_pan
        mj_z = t_rz[1]
        kin.append(np.array([mj_y * 100.0, -mj_x * 100.0, mj_z * 100.0]))
    return np.array(kin)


def optimize_joint_zeros(calibration_data, valid_indices, world_pts, inlier_mask):
    """Search for joint zero offsets (±10°) that minimize the affine fit error.

    Returns:
        (best_offsets, best_A, best_t, best_kin, best_mean_error, baseline_mean_error)
    """
    from scipy.optimize import differential_evolution

    idx_to_sample = {s['index']: s for s in calibration_data}
    samples = []
    wld = []
    for i, idx in enumerate(valid_indices):
        if not inlier_mask[i]:
            continue
        s = idx_to_sample.get(int(idx))
        if s is None or 'joints_commanded_deg' not in s:
            continue
        samples.append((s['joints_commanded_deg'], world_pts[i]))
        wld.append(world_pts[i])
    wld = np.array(wld)

    if len(samples) < 4:
        print("ERROR: Not enough inlier samples for optimization.")
        return None

    baseline_kin = _compute_kin_pts(samples, np.zeros(4))
    baseline_A, baseline_t = fit_affine(baseline_kin, wld)
    baseline_errors = np.linalg.norm(
        (baseline_A @ baseline_kin.T).T + baseline_t - wld, axis=1)
    baseline_mean = baseline_errors.mean()

    print(f"\n  Baseline (no offsets): mean={baseline_mean:.3f} cm, "
          f"max={baseline_errors.max():.3f} cm  ({len(samples)} points)")

    def objective(offsets):
        kin = _compute_kin_pts(samples, offsets)
        A, t = fit_affine(kin, wld)
        errors = np.linalg.norm((A @ kin.T).T + t - wld, axis=1)
        return errors.mean()

    print("  Searching over joint zero offsets (±10°)...")
    bounds = [(-10, 10)] * 4
    result = differential_evolution(
        objective, bounds, seed=42, maxiter=200,
        tol=1e-5, polish=True, workers=1,
    )

    best_offsets = result.x
    best_kin = _compute_kin_pts(samples, best_offsets)
    best_A, best_t = fit_affine(best_kin, wld)
    best_errors = np.linalg.norm(
        (best_A @ best_kin.T).T + best_t - wld, axis=1)

    print(f"\n  Optimized offsets (degrees):")
    for name, val in zip(JOINT_NAMES_OPT, best_offsets):
        print(f"    {name:18s}: {val:+.2f}°")
    print(f"\n  Optimized fit: mean={best_errors.mean():.3f} cm, "
          f"max={best_errors.max():.3f} cm")
    print(f"  Improvement:   {baseline_mean - best_errors.mean():.3f} cm "
          f"({(1 - best_errors.mean() / baseline_mean) * 100:.1f}%)")

    print(f"\n  Per-point errors (baseline → optimized):")
    for i in range(len(samples)):
        print(f"    {baseline_errors[i]:.3f} → {best_errors[i]:.3f} cm")

    return best_offsets, best_A, best_t, best_kin, best_errors.mean(), baseline_mean


async def visualize(client, kin_pts, world_pts, A, t, inlier_mask, valid_indices, calibration_json_path, headless=False):
    """Show point cloud with detected and fitted points, colored by approach angle."""
    import json
    import math
    import cv2
    import open3d as o3d
    from ..llm.point_utils import get_world_point_cloud

    with open(calibration_json_path) as f:
        calibration_data = json.load(f)

    # Build index → approach_angle lookup
    angle_by_idx = {}
    for s in calibration_data:
        angle_by_idx[s['index']] = s.get('approach_angle_rad', -math.pi / 2)

    # Distinct colors per approach angle
    angle_colors = {}
    palette = [
        [1, 0, 0],      # red
        [0, 0.8, 0],    # green
        [0, 0.4, 1],    # blue
        [1, 0.6, 0],    # orange
        [0.8, 0, 0.8],  # purple
    ]

    # Find first valid sample for background cloud
    first_idx = int(valid_indices[0])
    raw_image = None
    for s in calibration_data:
        if s['index'] == first_idx:
            raw_image = s.get('raw_image')
            break
    if raw_image is None:
        print("WARNING: could not find raw image for visualization")
        return

    raw_frame = cv2.imread(os.path.join(CALIBRATION_DIR, raw_image))
    cloud, colors = await get_world_point_cloud(client, raw_frame)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(cloud)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    geometries = [pcd]

    # Detected points — colored by approach angle, inliers only
    for i, pt in enumerate(world_pts):
        if not inlier_mask[i]:
            continue
        idx = int(valid_indices[i])
        angle = angle_by_idx.get(idx, 0)
        if angle not in angle_colors:
            angle_colors[angle] = palette[len(angle_colors) % len(palette)]
        color = angle_colors[angle]

        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.5)
        sphere.translate(pt)
        sphere.paint_uniform_color(color)
        geometries.append(sphere)

    # Fitted points (white, smaller) — transformed kin_pts, inliers only
    for i, kp in enumerate(kin_pts):
        if not inlier_mask[i]:
            continue
        fitted = A @ kp + t
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.3)
        sphere.translate(fitted)
        sphere.paint_uniform_color([1, 1, 1])
        geometries.append(sphere)

    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10.0)
    geometries.append(coord_frame)

    # Print legend
    print("Approach angle colors:")
    for angle, color in sorted(angle_colors.items()):
        name = {-math.pi/2: "down (-π/2)", -math.pi/4: "tilted (-π/4)",
                0.0: "forward (0)"}.get(angle, f"{math.degrees(angle):.0f}°")
        print(f"  {name}: RGB={color}")
    print("White = fitted (transformed kin_pts)")

    if headless:
        cloud_path = os.path.join(CALIBRATION_DIR, "fit_cloud.ply")
        o3d.io.write_point_cloud(cloud_path, pcd)
        print(f"Point cloud saved: {cloud_path}")
        print(f"<{cloud_path}>")
    else:
        print("Close window to exit")
        o3d.visualization.draw_geometries(
            geometries, window_name="Arm Calibration Fit",
            width=1280, height=720,
        )


async def main():
    parser = argparse.ArgumentParser(description="Fit arm-to-world transform")
    parser.add_argument('--type', default='affine', choices=['rigid', 'affine'],
                        help='Transform type (default: affine)')
    parser.add_argument('--optimize_zeros', action='store_true',
                        help='Search for joint zero offsets that improve the fit')
    parser.add_argument('--visualize', action='store_true',
                        help='Show point cloud visualization')
    parser.add_argument('--server', default='https://localhost:8443',
                        help='Stereo server URL (only needed with --visualize)')
    parser.add_argument('--headless', action='store_true',
                        help='Run without GUI windows')
    parser.add_argument('--source', default='grid',
                        choices=['grid', 'fk_commanded', 'fk_actual'],
                        help="Source of kinematic positions: 'grid' (target grid coords, default), "
                             "'fk_commanded' (FK applied to commanded joints), "
                             "'fk_actual' (FK applied to actual joint readings)")
    args = parser.parse_args()
    headless = args.headless
    transform_type = args.type

    # ── Load detected points ──────────────────────────────────────
    det_path = os.path.join(CALIBRATION_DIR, "detected_points.npz")
    if not os.path.exists(det_path):
        print(f"ERROR: {det_path} not found. Run detect.py first.")
        return

    data = np.load(det_path)
    valid_indices = data['indices']
    kin_pts = data['kin_pts_cm']
    world_pts = data['world_pts_cm']

    # Optionally replace kin_pts with FK-derived positions from calibration.json
    if args.source != 'grid':
        import json as _json
        json_path = os.path.join(CALIBRATION_DIR, "calibration.json")
        with open(json_path) as f:
            calib_data = _json.load(f)
        idx_to_sample = {s['index']: s for s in calib_data}

        fk_key = "fk_tip_m" if args.source == 'fk_commanded' else "fk_tip_actual_m"
        replaced = []
        missing = 0
        for idx in valid_indices:
            s = idx_to_sample.get(int(idx))
            if s is None or fk_key not in s:
                missing += 1
                replaced.append(None)
                continue
            mj = s[fk_key]
            # mujoco m -> user cm: x_user = mj_y*100, y_user = -mj_x*100, z_user = mj_z*100
            replaced.append([mj[1] * 100.0, -mj[0] * 100.0, mj[2] * 100.0])

        if missing > 0:
            print(f"WARNING: {missing} samples missing '{fk_key}'. "
                  f"Re-run collect.py if you want full coverage. "
                  f"Falling back to grid coords for those samples.")

        new_kin = []
        for i, r in enumerate(replaced):
            new_kin.append(r if r is not None else kin_pts[i].tolist())
        kin_pts = np.array(new_kin, dtype=float)
        print(f"Using kin_pts from source: {args.source} ({fk_key})")

    print(f"Loaded {len(kin_pts)} detected points.")

    if len(kin_pts) < _min_samples(transform_type):
        print(f"ERROR: Need at least {_min_samples(transform_type)} points.")
        return

    # ── Fit transform (RANSAC) ────────────────────────────────────
    print(f"\nFitting {transform_type} transform...")
    try:
        A, t, inlier_mask = fit_ransac(kin_pts, world_pts,
                                       transform_type=transform_type)
    except ValueError as e:
        print(f"\nERROR: {e}")
        return

    n_inliers = inlier_mask.sum()
    n_total = len(kin_pts)
    print(f"\nRANSAC ({transform_type}): {n_inliers}/{n_total} inliers "
          f"({n_inliers/n_total*100:.0f}%), "
          f"{n_total - n_inliers} outliers rejected")
    print(f"\n{transform_type.title()} transform (kinematics_cm -> world_cm):")
    print(f"A =\n{A}")
    print(f"t = {t}")

    inlier_errors = []
    for i, idx in enumerate(valid_indices):
        transformed = A @ kin_pts[i] + t
        error = np.linalg.norm(transformed - world_pts[i])
        tag = "" if inlier_mask[i] else " OUTLIER"
        print(f"  [{idx}] kin={kin_pts[i].tolist()}  "
              f"fit=[{transformed[0]:.1f}, {transformed[1]:.1f}, {transformed[2]:.1f}]  "
              f"detected=[{world_pts[i][0]:.1f}, {world_pts[i][1]:.1f}, {world_pts[i][2]:.1f}]  "
              f"error={error:.2f} cm{tag}")
        if inlier_mask[i]:
            inlier_errors.append(error)

    print(f"\nInlier statistics ({n_inliers} points):")
    print(f"  Mean error: {np.mean(inlier_errors):.2f} cm")
    print(f"  Max error:  {np.max(inlier_errors):.2f} cm")
    print(f"  Std error:  {np.std(inlier_errors):.2f} cm")

    # ── Optional joint zero optimization ─────────────────────────
    zero_offsets = None
    if args.optimize_zeros:
        import json
        json_path = os.path.join(CALIBRATION_DIR, "calibration.json")
        with open(json_path) as f:
            calibration_data = json.load(f)

        print("\n" + "=" * 70)
        print("Joint zero offset optimization")
        print("=" * 70)
        result = optimize_joint_zeros(
            calibration_data, valid_indices, world_pts, inlier_mask)
        if result is not None:
            zero_offsets, A, t, corrected_kin, _, _ = result
            zero_offsets = zero_offsets  # 8-element: 5 offsets + 3 scales
            # The optimized transform maps corrected FK positions → world.
            # Replace kin_pts with the corrected ones so visualization
            # and save are consistent.
            # corrected_kin only has inlier entries; rebuild full array
            corrected_full = kin_pts.copy()
            j = 0
            for i in range(len(valid_indices)):
                if inlier_mask[i]:
                    corrected_full[i] = corrected_kin[j]
                    j += 1
            kin_pts = corrected_full

    # ── Save transform ────────────────────────────────────────────
    transform_path = os.path.join(CALIBRATION_DIR, "arm_transform.npz")
    save_dict = dict(
        R=A, t=t,
        transform_type=np.array(transform_type),
        kin_pts_cm=kin_pts,
        world_pts_cm=world_pts,
        valid_indices=valid_indices,
        inlier_mask=inlier_mask,
    )
    if zero_offsets is not None:
        save_dict['zero_offsets_deg'] = zero_offsets
        save_dict['zero_offset_names'] = np.array(JOINT_NAMES_OPT)
    np.savez(transform_path, **save_dict)
    print(f"\nTransform saved to {transform_path}")

    # ── Optional visualization ────────────────────────────────────
    if args.visualize:
        from ..stereo.client import StereoClient
        client = StereoClient(args.server)
        client.get_rectify_maps()
        json_path = os.path.join(CALIBRATION_DIR, "calibration.json")
        await visualize(client, kin_pts, world_pts, A, t, inlier_mask,
                        valid_indices, json_path, headless=headless)


if __name__ == "__main__":
    asyncio.run(main())
