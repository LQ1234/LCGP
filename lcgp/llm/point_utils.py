"""
Utilities for finding 3D world-space points from stereo image pairs.

Requires camera_transform.npz (from calibration_camera.py) and a running
stereo server for depth inference.

Usage:
    from point_utils import find_world_points, get_world_point_cloud

    # Find world-space 3D positions and normals for a list of prompts
    results = await find_world_points(client, raw_frame, ["find the red dot", ...])
    # results is a list of {"position": np.array, "normal": np.array} or None values

    # Get the full transformed point cloud
    world_cloud, colors = await get_world_point_cloud(client, raw_frame)
"""

import os
import asyncio
import tempfile

import aiohttp
import cv2
import numpy as np

from ..stereo.client import StereoClient
from ..llm_mode import is_llm_mode, get_workspace, llm_save_image, llm_save_cloud
from .image_point import find_point, find_point_tool

CALIBRATION_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "calibration")


def load_camera_transform():
    """Load camera_transform.npz and return (R, t)."""
    path = os.path.join(CALIBRATION_DIR, "camera_transform.npz")
    data = np.load(path)
    return data['R'], data['t']


def _get_neighbor_3d(ox, oy, depth, H, W, params, radius=2):
    """Get 3D camera-space points (cm) from the neighbourhood around a hires pixel.

    Returns an (N, 3) array of valid 3D points.
    """
    preview_scale = params['preview_scale']
    fx, fy = params['fx'], params['fy']
    cx, cy = params['cx'], params['cy']

    u_center = ox / preview_scale
    v_center = oy / preview_scale

    pts = []
    for du in range(-radius, radius + 1):
        for dv in range(-radius, radius + 1):
            u = int(round(u_center + du))
            v = int(round(v_center + dv))
            if 0 <= u < W and 0 <= v < H:
                z = depth[v, u]
                if z > 0:
                    x3d = -(u - cx) * z / fx * 100
                    y3d = -(v - cy) * z / fy * 100
                    z3d = z * 100
                    pts.append([x3d, y3d, z3d])
    return np.array(pts) if pts else np.zeros((0, 3))


def _pixel_to_3d_cm(ox, oy, depth, H, W, params):
    """Convert an original hires pixel to a 3D camera position in cm.

    Uses the median of the 5x5 neighbourhood in the depth map.
    Returns None if fewer than 3 valid depth pixels are found.
    """
    pts = _get_neighbor_3d(ox, oy, depth, H, W, params)
    if len(pts) < 3:
        return None
    return np.median(pts, axis=0)


def _estimate_normal_camera(ox, oy, depth, H, W, params, radius=5,
                            ransac_iters=100, ransac_thresh=0.3):
    """Estimate surface normal in camera space via RANSAC plane fitting.

    Uses a larger neighbourhood (default radius=5) for robust plane fitting.
    Returns a unit normal pointing towards the camera (positive z direction
    in camera space means towards the camera since z = depth > 0).
    Returns None if not enough valid depth pixels.
    """
    pts = _get_neighbor_3d(ox, oy, depth, H, W, params, radius=radius)
    if len(pts) < 3:
        return None

    rng = np.random.default_rng(42)
    best_inliers = 0
    best_normal = None
    n = len(pts)

    for _ in range(ransac_iters):
        idx = rng.choice(n, size=3, replace=False)
        p0, p1, p2 = pts[idx]
        v1 = p1 - p0
        v2 = p2 - p0
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-10:
            continue
        normal /= norm

        # Ensure normal points towards camera (camera looks along +z,
        # so "towards camera" means negative z in camera space)
        if normal[2] > 0:
            normal = -normal

        dists = np.abs((pts - p0) @ normal)
        inliers = (dists < ransac_thresh).sum()
        if inliers > best_inliers:
            best_inliers = inliers
            best_normal = normal

    return best_normal


def _save_cloud_with_detections(cloud, colors, results, prompts):
    """Save a PLY point cloud with detected points shown as colored spheres
    and normals shown as lines. Prints the path for the media viewer."""
    import open3d as o3d

    workspace = get_workspace()

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(cloud.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    # Add detected points as spheres and normals as line segments
    # We bake these into extra points in the cloud so they show in PLY
    extra_pts = []
    extra_colors = []

    # Color palette for multiple detections
    palette = [
        [1.0, 0.0, 0.0],   # red
        [0.0, 0.8, 0.0],   # green
        [0.0, 0.4, 1.0],   # blue
        [1.0, 0.6, 0.0],   # orange
        [0.8, 0.0, 0.8],   # purple
    ]

    for i, r in enumerate(results):
        pos = r.get("position")
        normal = r.get("normal")
        if pos is None:
            continue

        color = palette[i % len(palette)]

        # Create a sphere of points around the detected position (radius 0.5 cm)
        for _ in range(500):
            offset = np.random.randn(3) * 0.3
            if np.linalg.norm(offset) <= 0.5:
                extra_pts.append(pos + offset)
                extra_colors.append(color)

        # Draw normal as a line of points (5 cm long)
        if normal is not None:
            for t in np.linspace(0, 5.0, 50):
                extra_pts.append(pos + normal * t)
                # Fade from bright to dim along the normal
                fade = 1.0 - t / 7.0
                extra_colors.append([c * max(fade, 0.3) for c in color])

    if extra_pts:
        all_pts = np.vstack([cloud.astype(np.float64), np.array(extra_pts)])
        all_colors = np.vstack([colors.astype(np.float64), np.array(extra_colors)])
        pcd.points = o3d.utility.Vector3dVector(all_pts)
        pcd.colors = o3d.utility.Vector3dVector(all_colors)

    path = os.path.join(workspace, "detection_cloud.ply")
    o3d.io.write_point_cloud(path, pcd)
    print(f"[VISION] Point cloud with detections saved")
    print(f"<{path}>")


async def find_world_points(client, raw_frame, prompts, debug=False,
                            method="tool", debug_image_path=None,
                            reference_image_path=None,
                            return_cloud=False):
    """Find 3D world-space points for a list of prompts.

    Args:
        client: StereoClient (with rectify maps already fetched).
        raw_frame: Raw side-by-side stereo frame (BGR, CAP_HEIGHT x CAP_WIDTH*2).
        prompts: List of text prompts describing points to find.
        debug: If True, print debug info.
        method: "correction" to use find_point (default), "tool" to use find_point_tool.
        debug_image_path: If set, save the rotated image with detected points marked.
        reference_image_path: If set, provide this image as a reference to the model.
        return_cloud: If True, also return the full world-space point cloud.

    Returns:
        If return_cloud is False (default):
          List of dicts with keys:
            - "position": np.array([x, y, z]) in world cm, or None
            - "normal": np.array([nx, ny, nz]) unit normal in world space, or None
        If return_cloud is True:
          (results_list, cloud, colors) where cloud is (N,3) and colors is (N,3).
    """
    if is_llm_mode():
        print(f"[VISION] find_world_points: {len(prompts)} prompt(s), method={method}")
        for i, p in enumerate(prompts):
            print(f"[VISION]   prompt[{i}]: {p[:80]}")

    R, t = load_camera_transform()

    params = client.params
    CAP_WIDTH = params['cap_width']
    CAP_HEIGHT = params['cap_height']

    # Rectify and save rotated image for LLM
    rect_left, _ = client.rectify(raw_frame)
    rotated = cv2.rotate(rect_left, cv2.ROTATE_180)

    if is_llm_mode():
        rotated_path = llm_save_image(rotated, "rotated_capture.png")
        _delete_rotated = False
    else:
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            rotated_path = tmp.name
            cv2.imwrite(rotated_path, rotated)
        _delete_rotated = True

    try:
        # Run depth inference and point detection concurrently
        depth_task = client.infer(raw_frame)

        detect_fn = find_point_tool if method == "tool" else find_point
        async with aiohttp.ClientSession() as session:
            point_tasks = [
                detect_fn(rotated_path, prompt, debug=debug, session=session,
                          reference_image_path=reference_image_path)
                for prompt in prompts
            ]
            all_results = await asyncio.gather(depth_task, *point_tasks)

        rect_left_hi, depth, H, W = all_results[0]
        point_results = all_results[1:]

        # Draw debug image with detected points on the rotated image
        if debug_image_path is not None:
            debug_img = rotated.copy()
            for i, (rot_x, rot_y) in enumerate(point_results):
                color = (0, 0, 255)  # red in BGR
                cv2.drawMarker(debug_img, (rot_x, rot_y), color,
                               cv2.MARKER_CROSS, 30, 2)
                cv2.circle(debug_img, (rot_x, rot_y), 8, color, 2)
                label = prompts[i][:40]
                cv2.putText(debug_img, f"{i}: ({rot_x},{rot_y})",
                            (rot_x + 15, rot_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imwrite(debug_image_path, debug_img)

        results = []
        for i, (rot_x, rot_y) in enumerate(point_results):
            # Un-rotate 180 degrees
            orig_x = CAP_WIDTH - 1 - rot_x
            orig_y = CAP_HEIGHT - 1 - rot_y

            cam_pt = _pixel_to_3d_cm(orig_x, orig_y, depth, H, W, params)
            if cam_pt is None:
                results.append({"position": None, "normal": None})
                continue

            world_pt = R @ cam_pt + t

            cam_normal = _estimate_normal_camera(
                orig_x, orig_y, depth, H, W, params)
            world_normal = None
            if cam_normal is not None:
                world_normal = R @ cam_normal
                world_normal /= np.linalg.norm(world_normal)

            results.append({"position": world_pt, "normal": world_normal})

        if is_llm_mode():
            for i, r in enumerate(results):
                p = r["position"]
                if p is not None:
                    n = r["normal"]
                    n_str = f"  normal=[{n[0]:+.3f}, {n[1]:+.3f}, {n[2]:+.3f}]" if n is not None else ""
                    print(f"[VISION] result[{i}]: pos=[{p[0]:+.1f}, {p[1]:+.1f}, {p[2]:+.1f}] cm{n_str}")
                else:
                    print(f"[VISION] result[{i}]: no depth data")

        # Build point cloud (always in LLM mode, or when return_cloud is True)
        build_cloud = return_cloud or is_llm_mode()
        world_cloud = None
        cloud_colors = None

        if build_cloud:
            fx, fy = params['fx'], params['fy']
            cx, cy = params['cx'], params['cy']
            preview_scale = params['preview_scale']

            z_flat = depth.reshape(-1)
            valid_mask = z_flat > 0
            z_vals = z_flat[valid_mask]

            u_grid, v_grid = np.meshgrid(np.arange(W), np.arange(H))
            u_flat = u_grid.reshape(-1).astype(np.float32)[valid_mask]
            v_flat = v_grid.reshape(-1).astype(np.float32)[valid_mask]

            x3d = -(u_flat - cx) * z_vals / fx * 100
            y3d = -(v_flat - cy) * z_vals / fy * 100
            z3d = z_vals * 100
            cam_cloud = np.stack([x3d, y3d, z3d], axis=-1)
            world_cloud = (R @ cam_cloud.T).T + t

            u_hi = (u_flat * preview_scale).astype(int).clip(0, CAP_WIDTH - 1)
            v_hi = (v_flat * preview_scale).astype(int).clip(0, CAP_HEIGHT - 1)
            cloud_colors = rect_left_hi[v_hi, u_hi, ::-1].astype(np.float64) / 255.0

        # In LLM mode, save debug image and point cloud with detected points
        if is_llm_mode():
            if debug_image_path is None and debug:
                debug_img = rotated.copy()
                for i, (rot_x, rot_y) in enumerate(point_results):
                    color = (0, 0, 255)
                    cv2.drawMarker(debug_img, (rot_x, rot_y), color,
                                   cv2.MARKER_CROSS, 30, 2)
                    cv2.circle(debug_img, (rot_x, rot_y), 8, color, 2)
                llm_save_image(debug_img, "debug_points.png")

            if world_cloud is not None:
                _save_cloud_with_detections(
                    world_cloud, cloud_colors, results, prompts)

        if not return_cloud:
            return results

        return results, world_cloud.astype(np.float64), cloud_colors

    finally:
        if _delete_rotated:
            os.unlink(rotated_path)


async def get_world_point_cloud(client, raw_frame):
    """Get the full transformed point cloud from a raw stereo frame.

    Args:
        client: StereoClient (with rectify maps already fetched).
        raw_frame: Raw side-by-side stereo frame (BGR, CAP_HEIGHT x CAP_WIDTH*2).

    Returns:
        (points, colors) where:
          - points: (N, 3) float64 array of world-space positions in cm
          - colors: (N, 3) float64 array of RGB colours in [0, 1]
    """
    R, t = load_camera_transform()
    params = client.params
    CAP_WIDTH = params['cap_width']
    CAP_HEIGHT = params['cap_height']
    fx, fy = params['fx'], params['fy']
    cx, cy = params['cx'], params['cy']
    preview_scale = params['preview_scale']

    rect_left_hi, depth, H, W = await client.infer(raw_frame)

    z_flat = depth.reshape(-1)
    valid_mask = z_flat > 0
    z_vals = z_flat[valid_mask]

    u_grid, v_grid = np.meshgrid(np.arange(W), np.arange(H))
    u_flat = u_grid.reshape(-1).astype(np.float32)[valid_mask]
    v_flat = v_grid.reshape(-1).astype(np.float32)[valid_mask]

    # Camera-space 3D in cm
    x3d = -(u_flat - cx) * z_vals / fx * 100
    y3d = -(v_flat - cy) * z_vals / fy * 100
    z3d = z_vals * 100
    cam_cloud = np.stack([x3d, y3d, z3d], axis=-1)

    # Transform to world coordinates
    world_cloud = (R @ cam_cloud.T).T + t

    # Colours from hires image
    u_hi = (u_flat * preview_scale).astype(int).clip(0, CAP_WIDTH - 1)
    v_hi = (v_flat * preview_scale).astype(int).clip(0, CAP_HEIGHT - 1)
    colors = rect_left_hi[v_hi, u_hi, ::-1].astype(np.float64) / 255.0

    return world_cloud.astype(np.float64), colors
