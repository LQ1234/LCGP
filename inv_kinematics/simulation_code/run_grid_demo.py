"""
Move the SO-101 arm through a 3D grid of positions with a fixed
downward-angled orientation, visualised in MuJoCo.

Coordinate convention (viewer facing the arm from the front):
  User +x  =  MuJoCo +y   (to the viewer's right)
  User +y  =  MuJoCo -x   (toward the robot base)
  User -y  =  MuJoCo +x   (direction the arm faces in neutral)
  User +z  =  MuJoCo +z   (up)

Grid (values in cm, origin at robot base):
  x:  -30, -15, 0, 15, 30   (lateral)
  y:  -15, -30               (forward from robot)
  z:   0,  15                (height)

Orientation: direction = -z tilted 45° toward +y user (-x MuJoCo),
rotation (jaw normal) = -x user (-y MuJoCo).
Only visits grid points where the IK solve is exact.
"""

import time
import mujoco
import mujoco.viewer
import numpy as np
from so101_mujoco_utils import (
    set_initial_pose, send_position_command,
    move_to_pose, hold_position, show_target, get_ee_pose
)
from so101_analytical_ik import solve_ik

# ── Config ──────────────────────────────────────────────────────
TILT_FROM_VERTICAL_DEG = 45  # approach tilt from -z toward +y user
MOVE_DURATION = 0.8          # seconds per move
HOLD_DURATION = 0.5          # seconds to pause at each point

# Grid values in cm
X_USER_CM = [-20, -10, 0, 10, 20]
Y_USER_CM = [-15, -20, -25]
Z_USER_CM = [0, 5]

# ── Coordinate transform ───────────────────────────────────────
def user_to_mujoco(x_cm, y_cm, z_cm):
    """Convert user-frame cm to MuJoCo metres."""
    return np.array([
        -y_cm / 100.0,   # user -y = mujoco +x (forward)
         x_cm / 100.0,   # user +x = mujoco +y (right)
         z_cm / 100.0,   # same axis
    ])


# ── Target orientation ─────────────────────────────────────────
#   Direction (approach): tilted from -z toward -x MuJoCo (+y user)
#     z-col = [-sin(t), 0, -cos(t)]
#   Jaw tilts downward in the same plane
#     x-col = [cos(t), 0, -sin(t)]
#   y-col = [0, -1, 0]
t = np.deg2rad(TILT_FROM_VERTICAL_DEG)
R_target = np.array([[ np.cos(t),  0, -np.sin(t)],
                     [ 0,         -1,  0         ],
                     [-np.sin(t),  0, -np.cos(t)]], dtype=np.float64)


POS_TOL = 0.01    # 10 mm position accuracy

# ── MuJoCo setup ───────────────────────────────────────────────
m = mujoco.MjModel.from_xml_path('../model/scene.xml')
d = mujoco.MjData(m)

initial_config = {
    'shoulder_pan': 0.0, 'shoulder_lift': 0.0, 'elbow_flex': 0.0,
    'wrist_flex': 0.0, 'wrist_roll': 0.0, 'gripper': 50
}
set_initial_pose(d, initial_config)
send_position_command(d, initial_config)
mujoco.mj_forward(m, d)


# ── Visualisation helpers ──────────────────────────────────────
def show_grid_markers(viewer, positions, R, max_geoms=100):
    """Draw small translucent spheres at every grid position."""
    n = min(len(positions), max_geoms)
    for i, (_, _, _, pos) in enumerate(positions[:n]):
        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[i],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.008, 0, 0],
            pos=pos.astype(np.float64),
            mat=np.eye(3).flatten().astype(np.float64),
            rgba=[0.3, 0.3, 1.0, 0.4])
    viewer.user_scn.ngeom = n
    viewer.sync()


def show_current_target(viewer, pos, R, geom_offset):
    """Highlight the current target with an oriented marker."""
    show_target(viewer, pos, R, geom_offset=geom_offset)
    viewer.sync()


# ── Main loop ──────────────────────────────────────────────────
with mujoco.viewer.launch_passive(m, d) as viewer:
    # Let the viewer settle
    for _ in range(50):
        mujoco.mj_step(m, d)
        viewer.sync()
        time.sleep(0.01)

    # Pre-solve IK for all grid points and filter to reachable ones
    site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    DIRECTION = np.array([0.0, 0.0, -1.0])
    ROTATION = np.array([0.0, -1.0, 0.0])  # -y MuJoCo = -x user (jaw normal)
    TOOL_OFFSET = 0.004  # 0.4 cm to target physical gripper tip

    print("Pre-solving IK for grid points...")
    print(f"Tolerance: pos < {POS_TOL*100:.1f} cm")
    print(f"{'#':>3}  {'user (x,y,z) cm':>20}  {'pos_err':>8}  result")
    print("-" * 60)

    reachable = []
    for x_cm in X_USER_CM:
        for y_cm in Y_USER_CM:
            for z_cm in Z_USER_CM:
                pos_mj = user_to_mujoco(x_cm, y_cm, z_cm)
                ik = solve_ik(pos_mj, DIRECTION, ROTATION, tool_offset=TOOL_OFFSET)
                if ik is None:
                    print(f"     ({x_cm:+4.0f},{y_cm:+4.0f},{z_cm:+4.0f})  UNREACHABLE")
                    continue

                # Verify against MuJoCo
                d.qpos[0] = np.radians(ik['shoulder_pan'])
                d.qpos[1] = np.radians(ik['shoulder_lift'])
                d.qpos[2] = np.radians(ik['elbow_flex'])
                d.qpos[3] = np.radians(ik['wrist_flex'])
                d.qpos[4] = np.radians(ik['wrist_roll'])
                d.qpos[5] = ik['gripper'] * np.pi / 100.0
                mujoco.mj_forward(m, d)
                mj_pos = d.site_xpos[site_id].copy()
                pe = np.linalg.norm(mj_pos - pos_mj)

                ok = pe < POS_TOL
                tag = "OK" if ok else "SKIP"
                print(f"     ({x_cm:+4.0f},{y_cm:+4.0f},{z_cm:+4.0f})  "
                      f"{pe:8.4f}m  {tag}")
                if ok:
                    reachable.append((x_cm, y_cm, z_cm, pos_mj, ik))

    print(f"\n{len(reachable)} / {len(X_USER_CM)*len(Y_USER_CM)*len(Z_USER_CM)} "
          f"points reachable — moving to those now.\n")

    # Draw reachable grid points as spheres
    show_grid_markers(viewer, [(x, y, z, p) for x, y, z, p, _ in reachable],
                      R_target)
    time.sleep(2)

    for idx, (x_cm, y_cm, z_cm, pos_mj, ik) in enumerate(reachable):
        if not viewer.is_running():
            break

        marker_offset = len(reachable)
        show_current_target(viewer, pos_mj, R_target, geom_offset=marker_offset)

        print(f"{idx+1:3d}  ({x_cm:+4.0f},{y_cm:+4.0f},{z_cm:+4.0f})  "
              f"pan={ik['shoulder_pan']:+6.1f}° sl={ik['shoulder_lift']:+6.1f}° "
              f"ef={ik['elbow_flex']:+6.1f}° wf={ik['wrist_flex']:+6.1f}°")

        move_to_pose(m, d, viewer, ik, MOVE_DURATION)
        hold_position(m, d, viewer, ik, HOLD_DURATION)

    print("\nGrid demo complete.")

    # Keep viewer open
    while viewer.is_running():
        mujoco.mj_step(m, d)
        viewer.sync()
        time.sleep(0.02)
