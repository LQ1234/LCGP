"""
Stereo depth estimation client — replicates stereo_ffs_once.py behavior
using the remote stereo server for inference and local rectification for preview.

Usage:
  python main.py [--server https://localhost:8443]
"""

import argparse, asyncio, logging, time
import numpy as np
import cv2
import open3d as o3d
from .client import StereoClient

logging.basicConfig(level=logging.INFO, format='%(message)s')


def show_point_cloud(rect_left, depth, H, W, params):
    fx, fy = params['fx'], params['fy']
    cx, cy = params['cx'], params['cy']
    preview_scale = params['preview_scale']
    cap_width = params['cap_width']
    cap_height = params['cap_height']

    z_flat = depth.reshape(-1)
    valid_mask = z_flat > 0
    z = z_flat[valid_mask]

    u_grid, v_grid = np.meshgrid(np.arange(W), np.arange(H))
    u = u_grid.reshape(-1).astype(np.float32)[valid_mask]
    v = v_grid.reshape(-1).astype(np.float32)[valid_mask]

    x3d = -(u - cx) * z / fx
    y3d = -(v - cy) * z / fy
    points = np.stack([x3d, y3d, z], axis=-1)

    u_hi = (u * preview_scale).astype(int).clip(0, cap_width - 1)
    v_hi = (v * preview_scale).astype(int).clip(0, cap_height - 1)
    colors = rect_left[v_hi, u_hi, ::-1].astype(np.float64) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors)
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)

    logging.info("Showing point cloud — close the window to continue")
    o3d.visualization.draw_geometries(
        [pcd, coord_frame],
        window_name="FFS Point Cloud",
        width=1280, height=720,
        zoom=0.5,
        front=[0, 0, -1],
        lookat=[0, 0, 1],
        up=[0, -1, 0],
    )


def draw_depth_zone(left_rect, depth_mask, cap_width, cap_height):
    """Overlay valid-depth region on the hi-res rectified left image (in-place)."""
    if depth_mask is None:
        return
    mask_hires = cv2.resize(depth_mask, (cap_width, cap_height), interpolation=cv2.INTER_NEAREST)
    green = np.zeros_like(left_rect)
    green[:, :, 1] = mask_hires
    cv2.addWeighted(left_rect, 1.0, green, 0.35, 0, left_rect)
    contours, _ = cv2.findContours(mask_hires, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(left_rect, contours, -1, (0, 220, 0), 2)
    cv2.putText(left_rect, "valid depth (last shot)", (6, cap_height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)


def main():
    parser = argparse.ArgumentParser(description="FFS Stereo Client")
    parser.add_argument('--server', default='https://localhost:8443',
                        help='Stereo server URL')
    args = parser.parse_args()

    client = StereoClient(args.server)
    logging.info("Fetching rectification maps from server...")
    _, params = client.get_rectify_maps()
    logging.info("Rectification maps received")

    CAP_WIDTH = params['cap_width']
    CAP_HEIGHT = params['cap_height']

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH * 2)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
    assert cap.isOpened(), "Failed to open camera"

    logging.info("Camera ready — SPACE to capture, Q to quit")
    depth_mask = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            rect_left, rect_right = client.rectify(frame)

            draw_depth_zone(rect_left, depth_mask, CAP_WIDTH, CAP_HEIGHT)

            preview = np.hstack([rect_left, rect_right])
            cv2.putText(preview, "LEFT (rectified)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(preview, "RIGHT (rectified)", (CAP_WIDTH + 10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(preview, "SPACE: capture  Q: quit", (CAP_WIDTH + 10, CAP_HEIGHT - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("Stereo Camera", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                cv2.destroyAllWindows()
                logging.info("Sending frame to server for inference...")
                t0 = time.perf_counter()
                rect_left_hi, depth, H, W = asyncio.run(client.infer(frame))
                elapsed = time.perf_counter() - t0
                logging.info(f"Server inference round-trip: {elapsed*1000:.1f} ms")
                logging.info(f"Valid points: {(depth > 0).sum()} / {H*W}")
                cv2.imwrite("image.png", cv2.rotate(rect_left_hi, cv2.ROTATE_180))
                logging.info("Saved rotated rectified left image to image.png")
                depth_mask = (depth > 0).astype(np.uint8) * 255
                show_point_cloud(rect_left_hi, depth, H, W, params)
                logging.info("SPACE to capture again, Q to quit")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        logging.info("Exited")


if __name__ == '__main__':
    main()
