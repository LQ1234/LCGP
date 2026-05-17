"""Stereo test: capture an image and generate a point cloud.

Usage:
    python -m lcgp.calibration.stereo_test [--server https://localhost:8443] [--headless]
"""

import argparse
import asyncio
import os
import time

import cv2
import numpy as np

from ..stereo.client import StereoClient
from ..llm.point_utils import load_camera_transform

CALIBRATION_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "calibration")


async def main():
    parser = argparse.ArgumentParser(description="Stereo test — capture and build point cloud")
    parser.add_argument('--server', default='https://localhost:8443',
                        help='Stereo server URL')
    parser.add_argument('--headless', action='store_true',
                        help='Run without GUI windows')
    args = parser.parse_args()

    os.makedirs(CALIBRATION_DIR, exist_ok=True)

    # Setup stereo
    print("Connecting to stereo server...")
    client = StereoClient(args.server)
    _, params = client.get_rectify_maps()
    CAP_WIDTH = params['cap_width']
    CAP_HEIGHT = params['cap_height']

    # Open camera
    print("Opening camera...")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH * 2)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
    assert cap.isOpened(), "Failed to open stereo camera"

    # Flush buffer and capture
    for _ in range(5):
        cap.grab()
    ret, frame = cap.read()
    cap.release()
    assert ret, "Failed to capture frame"

    print(f"Captured frame: {frame.shape}")

    # Rectify and save image
    rect_left, _ = client.rectify(frame)
    rotated = cv2.rotate(rect_left, cv2.ROTATE_180)

    img_path = os.path.join(CALIBRATION_DIR, "stereo_test.png")
    cv2.imwrite(img_path, rotated)
    print(f"Saved rectified image: {img_path}")
    print(f"<{img_path}>")

    # Run depth inference
    print("Running depth inference...")
    t0 = time.time()
    rect_left_hi, depth, H, W = await client.infer(frame)
    dt = time.time() - t0
    print(f"Inference took {dt:.2f}s ({H}x{W} depth map)")

    valid_count = (depth > 0).sum()
    total_count = H * W
    print(f"Valid depth pixels: {valid_count}/{total_count} ({valid_count/total_count*100:.1f}%)")

    if valid_count > 0:
        valid_depths = depth[depth > 0]
        print(f"Depth range: {valid_depths.min():.3f}m — {valid_depths.max():.3f}m")

    # Build point cloud
    print("Building point cloud...")
    try:
        R, t_cam = load_camera_transform()
    except FileNotFoundError:
        print("WARNING: No camera transform found. Using identity (uncalibrated).")
        R = np.eye(3)
        t_cam = np.zeros(3)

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
    world_cloud = (R @ cam_cloud.T).T + t_cam

    u_hi = (u_flat * preview_scale).astype(int).clip(0, CAP_WIDTH - 1)
    v_hi = (v_flat * preview_scale).astype(int).clip(0, CAP_HEIGHT - 1)
    colors = rect_left_hi[v_hi, u_hi, ::-1].astype(np.float64) / 255.0

    print(f"Point cloud: {len(world_cloud)} points")

    # Save PLY
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(world_cloud.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors)

    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10.0)

    ply_path = os.path.join(CALIBRATION_DIR, "stereo_test.ply")
    o3d.io.write_point_cloud(ply_path, pcd)
    print(f"Saved point cloud: {ply_path}")
    print(f"<{ply_path}>")

    if not args.headless:
        print("Showing point cloud — close window to exit")
        o3d.visualization.draw_geometries(
            [pcd, coord_frame],
            window_name="Stereo Test",
            width=1280, height=720,
        )

    print("Done!")


if __name__ == "__main__":
    asyncio.run(main())
