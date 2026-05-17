"""
Test and visualize the analytical IK solver against MuJoCo.

For each grid point:
  - Solve IK analytically
  - Set joints in MuJoCo
  - Show target marker and actual gripper position
  - Print errors
"""

import time
import mujoco
import mujoco.viewer
import numpy as np
from so101_mujoco_utils import set_initial_pose, send_position_command, show_target
from so101_analytical_ik import solve_ik, _print_calibration

m = mujoco.MjModel.from_xml_path('../model/scene.xml')
d = mujoco.MjData(m)
site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

_print_calibration()

# ── Grid (user coords in cm → MuJoCo metres) ──
X_USER = [-20, -10, 0, 10, 20]
Y_USER = [-15, -25]
Z_USER = [0, 5]

def user_to_mujoco(x_cm, y_cm, z_cm):
    return np.array([-y_cm / 100.0, x_cm / 100.0, z_cm / 100.0])

# Direction: straight down
DIRECTION = np.array([0.0, 0.0, -1.0])

initial_config = {k: 0.0 for k in
    ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']}
initial_config['gripper'] = 50
set_initial_pose(d, initial_config)
mujoco.mj_forward(m, d)

# ── Pre-solve all grid points ──
print(f"\n{'#':>3}  {'user (x,y,z)':>18}  {'pos_err':>10}  {'approach_tilt':>14}  {'joints':>35}  status")
print("-" * 100)

results = []
for z_cm in Z_USER:
    for y_cm in Y_USER:
        for x_cm in X_USER:
            pos = user_to_mujoco(x_cm, y_cm, z_cm)
            ik = solve_ik(pos, DIRECTION)

            if ik is None:
                print(f"     ({x_cm:+4d},{y_cm:+4d},{z_cm:+2d})  {'UNREACHABLE':>10}")
                continue

            # Check against MuJoCo
            d.qpos[0] = np.radians(ik['shoulder_pan'])
            d.qpos[1] = np.radians(ik['shoulder_lift'])
            d.qpos[2] = np.radians(ik['elbow_flex'])
            d.qpos[3] = np.radians(ik['wrist_flex'])
            d.qpos[4] = np.radians(ik['wrist_roll'])
            d.qpos[5] = ik['gripper'] * np.pi / 100.0
            mujoco.mj_forward(m, d)

            mj_pos = d.site_xpos[site_id].copy()
            mj_rot = d.site_xmat[site_id].reshape(3, 3)
            approach = mj_rot[:, 2]

            pos_err = np.linalg.norm(mj_pos - pos)
            tilt_from_down = np.degrees(np.arccos(np.clip(-approach[2], -1, 1)))

            jstr = (f"pan={ik['shoulder_pan']:+5.0f} sl={ik['shoulder_lift']:+5.0f} "
                    f"ef={ik['elbow_flex']:+5.0f} wf={ik['wrist_flex']:+5.0f}")

            # Check joint limits
            limits_ok = True
            for j, name in enumerate(['shoulder_pan', 'shoulder_lift', 'elbow_flex',
                                       'wrist_flex', 'wrist_roll']):
                lo = np.degrees(m.jnt_range[j, 0])
                hi = np.degrees(m.jnt_range[j, 1])
                if ik[name] < lo - 0.1 or ik[name] > hi + 0.1:
                    limits_ok = False

            status = "OK" if pos_err < 0.015 and limits_ok else "MISS"
            if not limits_ok:
                status += " (LIMITS)"

            print(f"     ({x_cm:+4d},{y_cm:+4d},{z_cm:+2d})  "
                  f"{pos_err:10.4f}m  tilt={tilt_from_down:6.1f}°  {jstr}  {status}")

            results.append((x_cm, y_cm, z_cm, pos, ik, pos_err, tilt_from_down))

# Reset
set_initial_pose(d, initial_config)
mujoco.mj_forward(m, d)

# ── Visualize ──
print(f"\n{len(results)} points solved. Visualizing...")

with mujoco.viewer.launch_passive(m, d) as viewer:
    for _ in range(50):
        mujoco.mj_step(m, d)
        viewer.sync()
        time.sleep(0.01)

    # Show all target positions as spheres
    for i, (_, _, _, pos, _, _, _) in enumerate(results):
        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[i],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.008, 0, 0],
            pos=pos.astype(np.float64),
            mat=np.eye(3).flatten().astype(np.float64),
            rgba=[0.3, 0.3, 1.0, 0.4])
    viewer.user_scn.ngeom = len(results)
    viewer.sync()
    time.sleep(2)

    for idx, (x_cm, y_cm, z_cm, pos, ik, pe, tilt) in enumerate(results):
        if not viewer.is_running():
            break

        # Move arm
        d.qpos[0] = np.radians(ik['shoulder_pan'])
        d.qpos[1] = np.radians(ik['shoulder_lift'])
        d.qpos[2] = np.radians(ik['elbow_flex'])
        d.qpos[3] = np.radians(ik['wrist_flex'])
        d.qpos[4] = np.radians(ik['wrist_roll'])
        d.qpos[5] = ik['gripper'] * np.pi / 100.0
        mujoco.mj_forward(m, d)

        # Highlight current target
        n = len(results)
        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[n],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.015, 0, 0],
            pos=pos.astype(np.float64),
            mat=np.eye(3).flatten().astype(np.float64),
            rgba=[1.0, 0.3, 0.3, 0.8])
        viewer.user_scn.ngeom = n + 1

        viewer.sync()
        print(f"  [{idx+1}/{len(results)}] ({x_cm:+4d},{y_cm:+4d},{z_cm:+2d})  "
              f"err={pe:.4f}m  tilt={tilt:.1f}°")
        time.sleep(1.5)

    print("\nDone. Viewer open.")
    while viewer.is_running():
        mujoco.mj_step(m, d)
        viewer.sync()
        time.sleep(0.02)
