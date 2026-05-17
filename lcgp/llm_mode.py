"""LLM mode utilities for saving debug output to the workspace."""

from __future__ import annotations

import os
import time

import cv2
import numpy as np


def is_llm_mode() -> bool:
    return os.environ.get("LCGP_LLM_MODE") == "1"


def get_workspace() -> str:
    return os.environ.get("LCGP_WORKSPACE", ".")


def llm_print_path(path: str):
    """Print a path link that the frontend can detect and make clickable."""
    if is_llm_mode():
        print(f"<{path}>")


def llm_save_image(img: np.ndarray, name: str | None = None) -> str | None:
    """Save an image to the workspace and print its path. Returns the path."""
    if not is_llm_mode():
        return None

    workspace = get_workspace()
    if name is None:
        name = f"debug_{int(time.time() * 1000)}.png"

    path = os.path.join(workspace, name)
    cv2.imwrite(path, img)
    llm_print_path(path)
    return path


def llm_save_cloud(cloud: np.ndarray, colors: np.ndarray | None = None,
                    name: str | None = None) -> str | None:
    """Save a point cloud as PLY to the workspace and print its path."""
    if not is_llm_mode():
        return None

    try:
        import open3d as o3d
    except ImportError:
        return None

    workspace = get_workspace()
    if name is None:
        name = f"cloud_{int(time.time() * 1000)}.ply"

    path = os.path.join(workspace, name)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(cloud.astype(np.float64))
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    o3d.io.write_point_cloud(path, pcd)
    llm_print_path(path)
    return path
