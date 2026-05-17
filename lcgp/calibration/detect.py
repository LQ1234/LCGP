"""
Detect calibration ball positions from stereo images.

For each calibration sample:
  1. LLM finds the white calibration ball in the image → pixel → 3D surface point
  2. Nearby depth pixels (within 1.5 cm) are masked, contour extracted
  3. RANSAC fits a 2 cm diameter circle to the 3D contour points
  4. Circle center is pushed inward by the ball radius along the camera depth
     direction so the LLM surface point sits on the sphere

Saves detected_points.npz (for fit.py) and detection_vis.npz (for
--visualize_index without re-running detection).

Usage:
    python -m lcgp.calibration.detect [--server https://localhost:8443]
    python -m lcgp.calibration.detect --debug_index 5       # re-runs detection
    python -m lcgp.calibration.detect --visualize_index 5   # uses saved data
"""

import argparse
import asyncio
import json
import os
import tempfile

import aiohttp
import cv2
import numpy as np

from ..stereo.client import StereoClient
from ..llm.point_utils import load_camera_transform
from ..llm.image_point import find_point_tool

CALIBRATION_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "calibration")
BALL_PROMPT = "Find the center of the small white and green striped ball attached to the end of the robot gripper. Ensure that the point is in the CENTER (i.e. equidistant to the parimeter of the ball)."
TIP_REFERENCE = os.path.join(CALIBRATION_DIR, "tip_reference.png")

BALL_RADIUS_CM = 1.0   # 2 cm diameter
SEARCH_RADIUS_CM = 1.5
_headless = False


# ── Circle fitting (image space) ─────────────────────────────────

def fit_circle_2d(pts_uv, radius_px, max_iters=2000,
                  inlier_inward_px=None, inlier_outward_px=None,
                  rng_seed=42):
    """RANSAC-fit a circle of known radius in 2D pixel space.

    Uses 3-point circumcircle proposals, rejects if fitted radius is far
    from the expected radius, scores by inlier count.  Final center is the
    mean of inlier pixel positions.

    Args:
        pts_uv: (N, 2) array of pixel coordinates.
        radius_px: expected circle radius in pixels.
        inlier_inward_px: max inward deviation from circle (pixels).
        inlier_outward_px: max outward deviation from circle (pixels).

    Returns: (center_uv, inlier_mask) or (None, None).
    """
    if inlier_inward_px is None:
        inlier_inward_px = radius_px * 0.25
    if inlier_outward_px is None:
        inlier_outward_px = radius_px * 0.05

    n = len(pts_uv)
    if n < 3:
        return None, None

    rng = np.random.default_rng(rng_seed)
    best_inlier_mask = None
    best_count = 0
    tol = inlier_inward_px + inlier_outward_px

    for _ in range(max_iters):
        idx = rng.choice(n, size=3, replace=False)
        p1, p2, p3 = pts_uv[idx]

        ax = 2 * (p2[0] - p1[0])
        ay = 2 * (p2[1] - p1[1])
        bx = 2 * (p3[0] - p1[0])
        by = 2 * (p3[1] - p1[1])
        det = ax * by - ay * bx
        if abs(det) < 1e-6:
            continue

        d1 = (p2[0]**2 + p2[1]**2) - (p1[0]**2 + p1[1]**2)
        d2 = (p3[0]**2 + p3[1]**2) - (p1[0]**2 + p1[1]**2)
        cx = (d1 * by - d2 * ay) / det
        cy = (ax * d2 - bx * d1) / det

        fit_r = np.sqrt((p1[0] - cx)**2 + (p1[1] - cy)**2)
        if abs(fit_r - radius_px) > tol:
            continue

        c = np.array([cx, cy])
        signed = np.linalg.norm(pts_uv - c, axis=1) - radius_px
        mask = (-inlier_inward_px <= signed) & (signed <= inlier_outward_px)
        count = mask.sum()
        if count > best_count:
            best_count = count
            best_inlier_mask = mask

    if best_inlier_mask is None or best_count < 3:
        return None, None

    # Final center = mean of inlier pixel positions
    center_uv = pts_uv[best_inlier_mask].mean(axis=0)
    return center_uv, best_inlier_mask


# ── Core detection ───────────────────────────────────────────────

def _build_world_cloud(depth, H, W, params, R, t, rect_left_hi):
    """Build full world-space point cloud from depth map. Returns (cloud, colors)."""
    fx, fy = params['fx'], params['fy']
    cx, cy = params['cx'], params['cy']
    preview_scale = params['preview_scale']
    cap_w, cap_h = params['cap_width'], params['cap_height']

    z_flat = depth.reshape(-1)
    valid = z_flat > 0
    z_vals = z_flat[valid]

    u_grid, v_grid = np.meshgrid(np.arange(W), np.arange(H))
    u_flat = u_grid.reshape(-1).astype(np.float32)[valid]
    v_flat = v_grid.reshape(-1).astype(np.float32)[valid]

    cam = np.stack([
        -(u_flat - cx) * z_vals / fx * 100,
        -(v_flat - cy) * z_vals / fy * 100,
        z_vals * 100,
    ], axis=-1)
    cloud = (R @ cam.T).T + t

    u_hi = (u_flat * preview_scale).astype(int).clip(0, cap_w - 1)
    v_hi = (v_flat * preview_scale).astype(int).clip(0, cap_h - 1)
    colors = rect_left_hi[v_hi, u_hi, ::-1].astype(np.float64) / 255.0

    return cloud.astype(np.float64), colors


def _depth_pixel_to_world(u, v, depth, params, R, t):
    """Convert depth-map pixel (u,v) to world-space 3D point (cm). Returns None if no depth."""
    fx, fy = params['fx'], params['fy']
    cx, cy = params['cx'], params['cy']
    z = depth[int(v), int(u)]
    if z <= 0:
        return None
    cam = np.array([-(u - cx) * z / fx * 100,
                    -(v - cy) * z / fy * 100,
                    z * 100])
    return R @ cam + t


async def detect_one(client, sample, debug=False):
    """Detect the ball center for one calibration sample.

    Returns dict with keys: index, grid_user_cm, center, llm_pt, cam_depth_dir.
    center/llm_pt are None on failure.
    """
    idx = sample['index']
    raw_path = os.path.join(CALIBRATION_DIR, sample['raw_image'])
    raw_frame = cv2.imread(raw_path)
    if raw_frame is None:
        return {"index": idx, "grid_user_cm": sample['grid_user_cm'],
                "center": None, "llm_pt": None, "cam_depth_dir": None}

    R, t_cam = load_camera_transform()

    params = client.params
    CAP_WIDTH = params['cap_width']
    CAP_HEIGHT = params['cap_height']
    fx, fy = params['fx'], params['fy']
    cx, cy = params['cx'], params['cy']
    preview_scale = params['preview_scale']

    # Rectify and prepare rotated image for LLM
    rect_left, _ = client.rectify(raw_frame)
    rotated = cv2.rotate(rect_left, cv2.ROTATE_180)

    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        rotated_path = tmp.name
        cv2.imwrite(rotated_path, rotated)

    fail = {"index": idx, "grid_user_cm": sample['grid_user_cm'],
            "center": None, "llm_pt": None,
            "_debug": None}

    try:
        # Run depth inference and LLM detection concurrently
        depth_task = client.infer(raw_frame)
        ref_path = TIP_REFERENCE if os.path.exists(TIP_REFERENCE) else None
        async with aiohttp.ClientSession() as session:
            llm_task = find_point_tool(
                rotated_path, BALL_PROMPT, debug=debug, session=session,
                reference_image_path=ref_path,
            )
            (rect_left_hi, depth, H, W), (rot_x, rot_y) = await asyncio.gather(
                depth_task, llm_task
            )

        # Save debug image
        if debug:
            debug_img = rotated.copy()
            cv2.drawMarker(debug_img, (rot_x, rot_y), (0, 0, 255),
                           cv2.MARKER_CROSS, 30, 2)
            cv2.imwrite(os.path.join(CALIBRATION_DIR, f"debug_{idx:03d}.png"), debug_img)

        # Un-rotate LLM pixel to original hires coords
        orig_x = CAP_WIDTH - 1 - rot_x
        orig_y = CAP_HEIGHT - 1 - rot_y

        # LLM pixel → depth-map coords
        u_center = orig_x / preview_scale
        v_center = orig_y / preview_scale

        # Get LLM 3D point (median of 5×5 neighbourhood)
        from ..llm.point_utils import _pixel_to_3d_cm
        llm_cam = _pixel_to_3d_cm(orig_x, orig_y, depth, H, W, params)
        if llm_cam is None:
            return fail
        llm_pt = R @ llm_cam + t_cam

        # ── Find nearby depth pixels and build mask ──────────────
        # Approximate pixel size at this depth (cm/pixel in depth map)
        z_at_center = depth[int(round(v_center)), int(round(u_center))]
        if z_at_center <= 0:
            z_at_center = np.median(depth[depth > 0])
        px_size_cm = z_at_center / fx * 100  # cm per depth-map pixel (approx)
        search_px = int(SEARCH_RADIUS_CM / px_size_cm) + 2

        # Build binary mask of depth pixels whose world point is within search radius
        mask = np.zeros((H, W), dtype=np.uint8)
        u_lo = max(0, int(u_center) - search_px)
        u_hi_bound = min(W, int(u_center) + search_px + 1)
        v_lo = max(0, int(v_center) - search_px)
        v_hi_bound = min(H, int(v_center) + search_px + 1)

        for vv in range(v_lo, v_hi_bound):
            for uu in range(u_lo, u_hi_bound):
                z = depth[vv, uu]
                if z <= 0:
                    continue
                cam_pt = np.array([-(uu - cx) * z / fx * 100,
                                   -(vv - cy) * z / fy * 100,
                                   z * 100])
                world_pt = R @ cam_pt + t_cam
                if np.linalg.norm(world_pt - llm_pt) < SEARCH_RADIUS_CM:
                    mask[vv, uu] = 255

        # Find contour
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            return fail

        # Take the largest contour
        contour = max(contours, key=cv2.contourArea)
        contour_pixels = contour.reshape(-1, 2)  # (N, 2) each is (u, v)

        # LLM detects the front surface of the ball. Push inward along
        # the camera ray through this pixel by the ball radius.
        ray_cam = np.array([
            -(u_center - cx) / fx,
            -(v_center - cy) / fy,
            1.0,
        ])
        ray_world = R @ ray_cam
        ray_world /= np.linalg.norm(ray_world)
        center = llm_pt + BALL_RADIUS_CM * ray_world

        # Circle fit is kept for debug visualization only
        radius_px = BALL_RADIUS_CM / px_size_cm
        pts_uv = contour_pixels.astype(np.float64)
        center_uv, circle_inlier_mask = fit_circle_2d(pts_uv, radius_px)
        cu_c = float(center_uv[0]) if center_uv is not None else u_center
        cv_c = float(center_uv[1]) if center_uv is not None else v_center

        contour_inlier_px = set()
        if circle_inlier_mask is not None:
            for k, is_in in enumerate(circle_inlier_mask):
                if is_in:
                    contour_inlier_px.add(k)

        debug_data = {
            "mask": mask,
            "contour": contour,
            "contour_pixels": contour_pixels,
            "contour_inlier_px": contour_inlier_px,
            "circle_inlier_mask": circle_inlier_mask,
            "center_3d": center,
            "llm_pt_3d": llm_pt,
            "circle_center_uv": (float(cu_c), float(cv_c)),
            "circle_radius_px": radius_px,
            "llm_uv": (u_center, v_center),
            "preview_scale": preview_scale,
            "rect_left": rect_left,
        }

        return {"index": idx, "grid_user_cm": sample['grid_user_cm'],
                "center": center, "llm_pt": llm_pt,
                "_debug": debug_data}

    finally:
        os.unlink(rotated_path)


async def detect_all(client, calibration_data, debug=False):
    """Detect ball positions for all calibration samples concurrently."""
    valid = [s for s in calibration_data
             if os.path.exists(os.path.join(CALIBRATION_DIR, s.get('raw_image', '')))]
    return await asyncio.gather(*[detect_one(client, s, debug=debug) for s in valid])


# ── Visualization ────────────────────────────────────────────────

async def _show_visualization(client, sample, llm_pt, center):
    """Build point cloud and show with LLM point + fitted sphere."""
    import open3d as o3d

    raw_frame = cv2.imread(os.path.join(CALIBRATION_DIR, sample['raw_image']))
    R, t_cam = load_camera_transform()
    rect_left_hi, depth, H, W = await client.infer(raw_frame)
    cloud, colors = _build_world_cloud(depth, H, W, client.params, R, t_cam, rect_left_hi)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(cloud)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    geometries = [pcd]

    # LLM point (red)
    s = o3d.geometry.TriangleMesh.create_sphere(radius=0.3)
    s.translate(llm_pt)
    s.paint_uniform_color([1, 0, 0])
    geometries.append(s)

    if center is not None:
        # Fitted center (green)
        s2 = o3d.geometry.TriangleMesh.create_sphere(radius=0.3)
        s2.translate(center)
        s2.paint_uniform_color([0, 1, 0])
        geometries.append(s2)

        # Wireframe sphere (blue)
        ws = o3d.geometry.TriangleMesh.create_sphere(radius=BALL_RADIUS_CM)
        ws.translate(center)
        wf = o3d.geometry.LineSet.create_from_triangle_mesh(ws)
        wf.paint_uniform_color([0, 0.5, 1])
        geometries.append(wf)

    geometries.append(
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=10.0))

    idx = sample['index']
    if _headless:
        cloud_path = os.path.join(CALIBRATION_DIR, f"debug_cloud_{idx:03d}.ply")
        o3d.io.write_point_cloud(cloud_path, pcd)
        print(f"Point cloud saved: {cloud_path}")
        print(f"<{cloud_path}>")
    else:
        print("Showing (red=LLM, green=center, blue wireframe=fitted sphere)")
        o3d.visualization.draw_geometries(
            geometries, window_name=f"Index {idx}", width=1280, height=720)


async def debug_one(client, calibration_data, debug_index):
    """Re-run detection for a single index and visualize."""
    sample = next((s for s in calibration_data if s['index'] == debug_index), None)
    if sample is None:
        print(f"ERROR: index {debug_index} not found.")
        return

    print(f"Detecting index {debug_index}...")
    res = await detect_one(client, sample, debug=True)
    llm_pt, center = res['llm_pt'], res['center']

    if llm_pt is None:
        print("Detection failed.")
        return
    print(f"  LLM:    [{llm_pt[0]:.2f}, {llm_pt[1]:.2f}, {llm_pt[2]:.2f}] cm")
    if center is not None:
        print(f"  Center: [{center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}] cm")

    # ── Image-space debug overlay ────────────────────────────────
    dbg = res.get('_debug')
    if dbg is not None:
        scale = dbg['preview_scale']
        rect = dbg['rect_left'].copy()

        # Upscale mask to hires for overlay
        mask_hi = cv2.resize(dbg['mask'], (rect.shape[1], rect.shape[0]),
                             interpolation=cv2.INTER_NEAREST)
        green_overlay = np.zeros_like(rect)
        green_overlay[:, :, 1] = mask_hi
        cv2.addWeighted(rect, 1.0, green_overlay, 0.35, 0, rect)

        # Draw contour: inliers green, outliers red
        inlier_set = dbg['contour_inlier_px']
        cpx = dbg['contour_pixels']
        for j, (pu, pv) in enumerate(cpx):
            hi_x, hi_y = int(pu * scale), int(pv * scale)
            if j in inlier_set:
                cv2.circle(rect, (hi_x, hi_y), 2, (0, 255, 0), -1)
            else:
                cv2.circle(rect, (hi_x, hi_y), 1, (0, 0, 255), -1)

        # Draw fitted circle (cyan) in hires coords
        cu, cv_ = dbg['circle_center_uv']
        cu_hi = int(round(float(cu * scale)))
        cv_hi = int(round(float(cv_ * scale)))
        r_hi = max(1, int(round(float(dbg['circle_radius_px'] * scale))))
        h_img, w_img = rect.shape[:2]
        if abs(cu_hi) < w_img * 10 and abs(cv_hi) < h_img * 10:
            cv2.circle(rect, (cu_hi, cv_hi), r_hi, (255, 255, 0), 2)
            cv2.drawMarker(rect, (cu_hi, cv_hi), (255, 255, 0),
                           cv2.MARKER_CROSS, 15, 2)

        # Draw LLM point (red)
        lu, lv = dbg['llm_uv']
        lu_hi, lv_hi = int(lu * scale), int(lv * scale)
        cv2.drawMarker(rect, (lu_hi, lv_hi), (0, 0, 255),
                       cv2.MARKER_CROSS, 20, 2)

        if _headless:
            overlay_path = os.path.join(CALIBRATION_DIR, f"debug_overlay_{debug_index:03d}.png")
            cv2.imwrite(overlay_path, rect)
            print(f"Debug overlay saved: {overlay_path}")
            print(f"<{overlay_path}>")
        else:
            preview = cv2.resize(rect, (0, 0), fx=0.5, fy=0.5)
            cv2.imshow(f"Debug index {debug_index} — contour + circle fit", preview)
            print("Image overlay shown. Press any key to continue to scatter plot...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        # ── Matplotlib scatter: contour in depth-map pixel space ──
        inlier_mask = dbg['circle_inlier_mask']
        cpx_arr = dbg['contour_pixels'].astype(np.float64)
        center_uv = dbg['circle_center_uv']
        r_px = dbg['circle_radius_px']
        llm_uv = dbg['llm_uv']

        if len(cpx_arr) > 0:
            import matplotlib
            matplotlib.use("Agg" if _headless else "macosx")
            import matplotlib.pyplot as plt

            pu = cpx_arr[:, 0]
            pv = cpx_arr[:, 1]

            fig, ax = plt.subplots(1, 1, figsize=(7, 7))
            ax.set_aspect('equal')
            ax.set_title(f"Index {debug_index} — contour in depth-map pixel space")
            ax.set_xlabel("u (px)")
            ax.set_ylabel("v (px)")
            ax.invert_yaxis()

            # Individual points: inliers green, outliers red
            if inlier_mask is not None and len(inlier_mask) == len(pu):
                ax.scatter(pu[~inlier_mask], pv[~inlier_mask],
                           c='red', s=15, label='outlier', zorder=3)
                ax.scatter(pu[inlier_mask], pv[inlier_mask],
                           c='green', s=15, label='inlier', zorder=3)
            else:
                ax.scatter(pu, pv, c='yellow', s=15, label='contour', zorder=3)

            # Fitted circle
            cu, cv_ = center_uv
            ax.plot(cu, cv_, 'x', color='blue', markersize=12,
                    markeredgewidth=2, label='fitted center', zorder=5)
            circle_patch = plt.Circle((cu, cv_), r_px,
                                      fill=False, color='blue', linewidth=1.5,
                                      linestyle='--', label='fitted circle')
            ax.add_patch(circle_patch)

            # LLM point
            lu, lv = llm_uv
            ax.plot(lu, lv, '+', color='red', markersize=14,
                    markeredgewidth=2, label='LLM point', zorder=5)

            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()

            if _headless:
                scatter_path = os.path.join(CALIBRATION_DIR, f"debug_scatter_{debug_index:03d}.png")
                plt.savefig(scatter_path, dpi=100)
                plt.close()
                print(f"Scatter plot saved: {scatter_path}")
                print(f"<{scatter_path}>")
            else:
                print("Scatter plot shown. Close to continue to 3D view...")
                plt.show()

    await _show_visualization(client, sample, llm_pt, center)


async def visualize_saved(client, calibration_data, vis_index):
    """Visualize a previously detected index using saved data (no LLM re-run)."""
    vis_path = os.path.join(CALIBRATION_DIR, "detection_vis.npz")
    if not os.path.exists(vis_path):
        print(f"ERROR: {vis_path} not found. Run detection first.")
        return

    data = np.load(vis_path, allow_pickle=True)
    saved_indices = data['indices']
    llm_pts = data['llm_pts_cm']
    centers = data['centers_cm']

    match = np.where(saved_indices == vis_index)[0]
    if len(match) == 0:
        print(f"ERROR: index {vis_index} not in saved detection data.")
        return

    i = match[0]
    llm_pt = llm_pts[i]
    center = centers[i]

    sample = next((s for s in calibration_data if s['index'] == vis_index), None)
    if sample is None:
        print(f"ERROR: index {vis_index} not in calibration.json.")
        return

    print(f"Visualizing saved detection for index {vis_index}...")
    print(f"  LLM:    [{llm_pt[0]:.2f}, {llm_pt[1]:.2f}, {llm_pt[2]:.2f}] cm")
    print(f"  Center: [{center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}] cm")

    await _show_visualization(client, sample, llm_pt, center)


# ── Main ─────────────────────────────────────────────────────────

async def main():
    parser = argparse.ArgumentParser(description="Detect calibration ball positions")
    parser.add_argument('--server', default='https://localhost:8443',
                        help='Stereo server URL')
    parser.add_argument('--debug_index', type=int, default=None,
                        help='Re-run detection for one index and visualize')
    parser.add_argument('--visualize_index', type=int, default=None,
                        help='Visualize saved detection (no LLM re-run)')
    parser.add_argument('--headless', action='store_true',
                        help='Run without GUI windows')
    args = parser.parse_args()
    global _headless
    _headless = args.headless

    json_path = os.path.join(CALIBRATION_DIR, "calibration.json")
    with open(json_path) as f:
        calibration_data = json.load(f)
    print(f"Loaded {len(calibration_data)} calibration samples.")

    client = StereoClient(args.server)
    client.get_rectify_maps()

    if args.visualize_index is not None:
        await visualize_saved(client, calibration_data, args.visualize_index)
        return

    if args.debug_index is not None:
        await debug_one(client, calibration_data, args.debug_index)
        return

    # ── Full detection run ────────────────────────────────────────
    print("\nDetecting ball positions in all images...")
    all_results = await detect_all(client, calibration_data, debug=True)

    indices = []
    kin_pts = []
    world_pts = []
    llm_pts_save = []
    for res in all_results:
        idx = res['index']
        if res['center'] is None:
            print(f"  [{idx}] FAILED, skipping")
            continue
        c = res['center']
        print(f"  [{idx}] grid={res['grid_user_cm']}  "
              f"center=[{c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}]")
        indices.append(idx)
        kin_pts.append(res['grid_user_cm'])
        world_pts.append(c)
        llm_pts_save.append(res['llm_pt'])

    print(f"\n{len(world_pts)}/{len(calibration_data)} points detected.")

    if len(world_pts) == 0:
        print("ERROR: No points detected.")
        return

    # Save for fit.py
    out_path = os.path.join(CALIBRATION_DIR, "detected_points.npz")
    np.savez(out_path,
             indices=np.array(indices),
             kin_pts_cm=np.array(kin_pts, dtype=float),
             world_pts_cm=np.array(world_pts))
    print(f"Saved {out_path}")

    # Save for --visualize_index
    vis_path = os.path.join(CALIBRATION_DIR, "detection_vis.npz")
    np.savez(vis_path,
             indices=np.array(indices),
             llm_pts_cm=np.array(llm_pts_save),
             centers_cm=np.array(world_pts))
    print(f"Saved {vis_path}")


if __name__ == "__main__":
    asyncio.run(main())
