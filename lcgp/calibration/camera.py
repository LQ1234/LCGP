"""
Camera coordinate calibration using stereo depth and LLM point detection.

Moves the arm to vertical position, captures a stereo pair, then concurrently:
  - infers a depth map from the stereo server
  - uses LLM (find_point_tool) to locate 5 calibration points on coordinate
    axes drawn on the table

The user verifies / redoes any misdetected points, then the script:
  - reconstructs each point's 3D camera-space position from the depth map
  - fits a rigid transform from camera coordinates to world coordinates
  - visualises the transformed point cloud with spheres at the calibration points

Usage:
    python calibration_camera.py [--server https://localhost:8443]
"""

import argparse
import asyncio
import os
import time

import aiohttp
import cv2
import numpy as np
import open3d as o3d

from ..so101.arm import SO101Arm, JOINT_NAMES
from ..stereo.client import StereoClient
from ..llm.image_point import find_point_tool

CALIBRATION_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "calibration")

# (name, LLM prompt, world position in cm)
POINT_DEFS = [
    ("origin",
     "Find the center of the intersection of the red and blue coordinate axes drawn on the table",
     [0, 0, 0]),
    ("+10x",
     "Find the center of the tick mark with the +10 label (right of the origin) on the red x-coordinate axis drawn on the table",
     [10, 0, 0]),
    ("-10x",
     "Find the center of the tick mark with the -10 label (left of the origin) on the red x-coordinate axis drawn on the table",
     [-10, 0, 0]),
    ("+10y",
     "Find the center of the tick mark with the +10 label (above the origin) on the blue y-coordinate axis drawn on the table",
     [0, 10, 0]),
    ("-10y",
     "Find the center of the tick mark with the -10 label (below the origin) on the blue y-coordinate axis drawn on the table",
     [0, -10, 0]),
]


def unrotate(rx, ry, w, h):
    """Convert 180°-rotated image coords back to original image coords."""
    return w - 1 - rx, h - 1 - ry


def pixel_to_3d_cm(ox, oy, depth, H, W, params):
    """Convert an original hires pixel to a 3D camera position in cm.

    Uses the median of the 5×5 neighbourhood in the depth map.
    Returns None if fewer than 3 valid depth pixels are found.
    """
    preview_scale = params['preview_scale']
    fx, fy = params['fx'], params['fy']
    cx, cy = params['cx'], params['cy']

    u_center = ox / preview_scale
    v_center = oy / preview_scale

    xs, ys, zs = [], [], []
    for du in range(-2, 3):
        for dv in range(-2, 3):
            u = int(round(u_center + du))
            v = int(round(v_center + dv))
            if 0 <= u < W and 0 <= v < H:
                z = depth[v, u]
                if z > 0:
                    xs.append(-(u - cx) * z / fx * 100)
                    ys.append(-(v - cy) * z / fy * 100)
                    zs.append(z * 100)

    if len(xs) < 3:
        return None
    return np.array([np.median(xs), np.median(ys), np.median(zs)])


def fit_rigid_transform(src, dst):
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


async def run_point_detection(rotated_path, indices_to_run, no_cache=False):
    """Run find_point_tool concurrently for the given POINT_DEFS indices."""
    async with aiohttp.ClientSession() as session:
        tasks = [
            find_point_tool(rotated_path, POINT_DEFS[i][1],
                            debug=True, session=session, no_cache=no_cache)
            for i in indices_to_run
        ]
        return await asyncio.gather(*tasks)


async def main():
    parser = argparse.ArgumentParser(description="Camera coordinate calibration")
    parser.add_argument('--server', default='https://localhost:8443',
                        help='Stereo server URL')
    parser.add_argument('--headless', action='store_true',
                        help='Run without GUI windows (save to files instead)')
    args = parser.parse_args()
    headless = args.headless

    os.makedirs(CALIBRATION_DIR, exist_ok=True)

    # ── Setup stereo camera ───────────────────────────────────────
    client = StereoClient(args.server)
    _, params = client.get_rectify_maps()
    CAP_WIDTH = params['cap_width']
    CAP_HEIGHT = params['cap_height']

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH * 2)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
    assert cap.isOpened(), "Failed to open stereo camera"

    # ── Move arm to vertical position ─────────────────────────────
    print("Moving arm to vertical position...")
    arm = SO101Arm()
    arm.connect()
    try:
        vertical = {name: 0.0 for name in JOINT_NAMES}
        vertical["elbow_flex"] = -90.0
        arm.move_to_raw(vertical, duration=3.0)
        time.sleep(2.0)

        # Capture stereo frame
        print("Capturing stereo pair...")
        for _ in range(5):
            cap.grab()
        ret, frame = cap.read()
        assert ret, "Failed to capture frame"
    finally:
        arm.disconnect()
        cap.release()

    # ── Rectify and save ──────────────────────────────────────────
    rect_left, rect_right = client.rectify(frame)
    cv2.imwrite(os.path.join(CALIBRATION_DIR, "camera_calib_left.png"), rect_left)
    cv2.imwrite(os.path.join(CALIBRATION_DIR, "camera_calib_right.png"), rect_right)
    print("Saved camera_calib_left.png and camera_calib_right.png")

    rotated = cv2.rotate(rect_left, cv2.ROTATE_180)
    rotated_path = os.path.join(CALIBRATION_DIR, "camera_calib_rotated.png")
    cv2.imwrite(rotated_path, rotated)

    # ── Run depth inference + point detection concurrently ────────
    print("\nRunning depth inference and point detection concurrently...")

    all_indices = list(range(len(POINT_DEFS)))
    depth_task = client.infer(frame)
    point_task = run_point_detection(rotated_path, all_indices)

    depth_result, point_results_raw = await asyncio.gather(depth_task, point_task)
    rect_left_hi, depth, H, W = depth_result

    # Build points dict
    points = {}
    for i, (name, _, world_cm) in enumerate(POINT_DEFS):
        rot_x, rot_y = point_results_raw[i]
        orig_x, orig_y = unrotate(rot_x, rot_y, CAP_WIDTH, CAP_HEIGHT)
        points[name] = {
            "rotated": (rot_x, rot_y),
            "original": (orig_x, orig_y),
            "world_cm": world_cm,
        }
        print(f"  {name}: rotated=({rot_x},{rot_y})  original=({orig_x},{orig_y})")

    # ── Interactive verification loop ─────────────────────────────
    while True:
        display = rotated.copy()
        for name, info in points.items():
            rx, ry = info["rotated"]
            cv2.circle(display, (rx, ry), 10, (0, 0, 255), 2)
            cv2.putText(display, name, (rx + 12, ry - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        preview_path = os.path.join(CALIBRATION_DIR, "camera_calib_preview.png")
        cv2.imwrite(preview_path, display)

        if not headless:
            cv2.imshow("Calibration Points",
                       cv2.resize(display, (0, 0), fx=0.5, fy=0.5))
            cv2.waitKey(500)
        else:
            print(f"Preview saved: {preview_path}")
            print(f"<{preview_path}>")

        print("\nCalibration points plotted. Check the image.")
        print("Names:", ", ".join(points.keys()))
        redo = input("Enter names to redo (comma-separated), or press Enter if all good: ").strip()

        if redo == "":
            if not headless:
                cv2.destroyAllWindows()
            break

        redo_names = [n.strip() for n in redo.split(",")]
        redo_indices = [i for i, (n, _, _) in enumerate(POINT_DEFS)
                        if n in redo_names]

        if redo_indices:
            print(f"Redoing: {[POINT_DEFS[i][0] for i in redo_indices]}")
            redo_results = await run_point_detection(rotated_path, redo_indices, no_cache=True)
            for j, idx in enumerate(redo_indices):
                name = POINT_DEFS[idx][0]
                rot_x, rot_y = redo_results[j]
                orig_x, orig_y = unrotate(rot_x, rot_y, CAP_WIDTH, CAP_HEIGHT)
                points[name] = {
                    "rotated": (rot_x, rot_y),
                    "original": (orig_x, orig_y),
                    "world_cm": POINT_DEFS[idx][2],
                }
                print(f"  {name}: rotated=({rot_x},{rot_y})  original=({orig_x},{orig_y})")

    if not headless:
        cv2.destroyAllWindows()

    # ── Compute 3D positions from depth ───────────────────────────
    print("\nComputing 3D positions from depth...")
    camera_pts = []
    world_pts = []
    valid_names = []

    for name, info in points.items():
        pt3d = pixel_to_3d_cm(info["original"][0], info["original"][1],
                              depth, H, W, params)
        if pt3d is None:
            print(f"  WARNING: {name} has insufficient depth data, skipping")
            continue
        camera_pts.append(pt3d)
        world_pts.append(info["world_cm"])
        valid_names.append(name)
        print(f"  {name}: camera_cm = [{pt3d[0]:.2f}, {pt3d[1]:.2f}, {pt3d[2]:.2f}]")

    camera_pts = np.array(camera_pts)
    world_pts = np.array(world_pts, dtype=float)

    # ── Fit rigid transform ───────────────────────────────────────
    R, t = fit_rigid_transform(camera_pts, world_pts)
    print(f"\nRigid transform (camera_cm -> world_cm):")
    print(f"R =\n{R}")
    print(f"t = {t}")

    for i, name in enumerate(valid_names):
        transformed = R @ camera_pts[i] + t
        error = np.linalg.norm(transformed - world_pts[i])
        print(f"  {name}: transformed=[{transformed[0]:.1f}, {transformed[1]:.1f}, {transformed[2]:.1f}]"
              f"  world=[{world_pts[i][0]:.1f}, {world_pts[i][1]:.1f}, {world_pts[i][2]:.1f}]"
              f"  error={error:.2f} cm")

    # ── Build and visualise transformed point cloud ───────────────
    print("\nBuilding point cloud...")
    fx, fy = params['fx'], params['fy']
    cx_p, cy_p = params['cx'], params['cy']
    preview_scale = params['preview_scale']

    z_flat = depth.reshape(-1)
    valid_mask = z_flat > 0
    z_vals = z_flat[valid_mask]

    u_grid, v_grid = np.meshgrid(np.arange(W), np.arange(H))
    u_flat = u_grid.reshape(-1).astype(np.float32)[valid_mask]
    v_flat = v_grid.reshape(-1).astype(np.float32)[valid_mask]

    # Camera-space 3D in cm
    x3d = -(u_flat - cx_p) * z_vals / fx * 100
    y3d = -(v_flat - cy_p) * z_vals / fy * 100
    z3d = z_vals * 100
    cam_cloud = np.stack([x3d, y3d, z3d], axis=-1)

    # Transform to world coordinates
    world_cloud = (R @ cam_cloud.T).T + t

    # Colours from hires image
    u_hi = (u_flat * preview_scale).astype(int).clip(0, CAP_WIDTH - 1)
    v_hi = (v_flat * preview_scale).astype(int).clip(0, CAP_HEIGHT - 1)
    colors = rect_left_hi[v_hi, u_hi, ::-1].astype(np.float64) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(world_cloud.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Add spheres at calibration world positions
    geometries = [pcd]
    sphere_colors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]]
    for i, (name, info) in enumerate(points.items()):
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0)  # 1 cm
        sphere.translate(np.array(info["world_cm"], dtype=float))
        sphere.paint_uniform_color(sphere_colors[i % len(sphere_colors)])
        geometries.append(sphere)

    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10.0)
    geometries.append(coord_frame)

    if headless:
        # Save point cloud to PLY file
        cloud_path = os.path.join(CALIBRATION_DIR, "camera_calib_cloud.ply")
        o3d.io.write_point_cloud(cloud_path, pcd)
        print(f"Point cloud saved: {cloud_path}")
        print(f"<{cloud_path}>")
    else:
        print("Showing point cloud — close window to exit")
        o3d.visualization.draw_geometries(
            geometries,
            window_name="Camera Calibration",
            width=1280, height=720,
        )

    # ── Save transform ────────────────────────────────────────────
    transform_path = os.path.join(CALIBRATION_DIR, "camera_transform.npz")
    np.savez(transform_path,
             R=R, t=t,
             camera_pts_cm=camera_pts,
             world_pts_cm=world_pts,
             valid_names=np.array(valid_names))
    print(f"\nTransform saved to {transform_path}")


if __name__ == "__main__":
    asyncio.run(main())
