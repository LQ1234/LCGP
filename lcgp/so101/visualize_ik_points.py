"""
Visualize the intermediate IK geometry in MuJoCo.

Shows the key points from the planar kinematic model:
  - Shoulder pivot (cyan)
  - Upper arm joint (green)
  - Lower arm / elbow (yellow)
  - Wrist (orange)
  - Tool tip from FK (magenta) — actual position including off-axis offset
  - Target position (red)

Usage:
    python -m lcgp.so101.visualize_ik_points
"""

import os
import time
import numpy as np
import mujoco
import mujoco.viewer

from .analytical_kinematics import (
    solve_inverse_kinematics, solve_forward_kinematics, dir_from_angle,
    _pan_rad_for_target,
)
from .mujoco_utils import convert_to_list

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'model', 'scene.xml')

SPHERE_RADIUS = 0.003


def _add_sphere(viewer, idx, pos, rgba, radius=SPHERE_RADIUS):
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[idx],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[radius, 0, 0],
        pos=np.array(pos, dtype=np.float64),
        mat=np.eye(3).flatten().astype(np.float64),
        rgba=rgba,
    )


def _add_line(viewer, idx, p1, p2, rgba, width=0.001):
    p1, p2 = np.asarray(p1, dtype=np.float64), np.asarray(p2, dtype=np.float64)
    mid = (p1 + p2) / 2
    diff = p2 - p1
    length = np.linalg.norm(diff)
    if length < 1e-10:
        return
    z = diff / length
    if abs(z[0]) < 0.9:
        x = np.cross(z, [1, 0, 0])
    else:
        x = np.cross(z, [0, 1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.column_stack([x, y, z])
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[idx],
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[width, length / 2, 0],
        pos=mid,
        mat=mat.flatten().astype(np.float64),
        rgba=rgba,
    )


def visualize(target_pos, target_dir=None, target_angle=None, elbow_up=True):
    """Open MuJoCo viewer showing IK solution with intermediate geometry points.

    Specify direction either as:
      target_dir:   [dx, dy, dz] unit vector
      target_angle: angle in the z-rotational plane (radians).
                    -pi/2 = down, 0 = forward, pi/2 = up
    """
    target_pos = np.asarray(target_pos, dtype=np.float64)

    # Solve IK (Pass 1 only — ignore off-axis so we can see the error)
    ik = solve_inverse_kinematics(
        target_pos, target_dir=target_dir, target_angle=target_angle,
        elbow_up=elbow_up, ignore_gripper_off_axis=True,
    )
    if ik is None:
        print("Target is unreachable.")
        return

    # Planar FK (simplified — shows the idealized chain)
    planar = solve_forward_kinematics(ik, ignore_gripper_off_axis=True)
    # Matrix FK tool tip (actual position with off-axis offset)
    corrected = solve_forward_kinematics(ik, ignore_gripper_off_axis=False)

    # Resolve the target_dir for the arrow
    if target_angle is not None and target_dir is None:
        pan_rad = _pan_rad_for_target(target_pos)
        resolved_dir = dir_from_angle(target_angle, pan_rad)
    elif target_dir is not None:
        resolved_dir = np.asarray(target_dir, dtype=np.float64)
        resolved_dir /= np.linalg.norm(resolved_dir)
    else:
        resolved_dir = np.array([0.0, 0.0, -1.0])

    # Pose the MuJoCo arm with Pass 1 joints (uncompensated)
    m = mujoco.MjModel.from_xml_path(MODEL_PATH)
    d = mujoco.MjData(m)
    d.qpos[:] = convert_to_list(ik)
    mujoco.mj_forward(m, d)

    # Colors
    colors = {
        "shoulder":  [0, 1, 1, 1],
        "upper_arm": [0, 1, 0, 1],
        "lower_arm": [1, 1, 0, 1],
        "wrist":     [1, 0.5, 0, 1],
        "tool_fk":   [1, 0, 1, 1],
        "target":    [1, 0, 0, 1],
    }
    chain = ["shoulder", "upper_arm", "lower_arm", "wrist"]

    print("Planar FK points (MuJoCo world frame, metres):")
    for name in chain:
        p = planar[name]
        print(f"  {name:12s}: [{p[0]:+.5f}, {p[1]:+.5f}, {p[2]:+.5f}]")

    p_tool_planar = planar['tool']
    p_tool_fk = corrected['tool']
    print(f"  {'tool_planar':12s}: [{p_tool_planar[0]:+.5f}, {p_tool_planar[1]:+.5f}, {p_tool_planar[2]:+.5f}]")
    print(f"  {'tool_fk':12s}: [{p_tool_fk[0]:+.5f}, {p_tool_fk[1]:+.5f}, {p_tool_fk[2]:+.5f}]")
    print(f"  {'target':12s}: [{target_pos[0]:+.5f}, {target_pos[1]:+.5f}, {target_pos[2]:+.5f}]")
    print(f"  off-axis err: {np.linalg.norm(p_tool_fk - target_pos) * 100:.2f} cm")

    with mujoco.viewer.launch_passive(m, d) as viewer:
        geom_idx = 0

        # Chain spheres
        for name in chain:
            _add_sphere(viewer, geom_idx, planar[name], colors[name])
            geom_idx += 1

        # Tool FK sphere (magenta)
        _add_sphere(viewer, geom_idx, p_tool_fk, colors["tool_fk"])
        geom_idx += 1

        # Target sphere (red)
        _add_sphere(viewer, geom_idx, target_pos, colors["target"])
        geom_idx += 1

        # Chain lines
        pts = [planar[n] for n in chain] + [p_tool_fk]
        for i in range(len(pts) - 1):
            _add_line(viewer, geom_idx, pts[i], pts[i + 1], [0.5, 0.5, 0.5, 0.4])
            geom_idx += 1

        # Off-axis error line (tool_fk → target)
        _add_line(viewer, geom_idx, p_tool_fk, target_pos, [1, 0, 0, 0.6], width=0.0008)
        geom_idx += 1

        # Direction arrow at target
        arrow_end = target_pos + resolved_dir * 0.03
        _add_line(viewer, geom_idx, target_pos, arrow_end, [1, 0, 0, 0.8], width=0.0015)
        geom_idx += 1

        viewer.user_scn.ngeom = geom_idx
        viewer.sync()

        print("\nViewer open. Close window to exit.")
        while viewer.is_running():
            time.sleep(0.05)


if __name__ == "__main__":
    visualize(
        target_pos=[0.25, 0.0, 0.05],
        target_angle=-np.pi / 2,
    )
