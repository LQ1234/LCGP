import time
import mujoco
import numpy as np


def convert_to_dictionary(qpos):
    return {
        'shoulder_pan': qpos[0] * 180.0 / np.pi,
        'shoulder_lift': qpos[1] * 180.0 / np.pi,
        'elbow_flex': qpos[2] * 180.0 / np.pi,
        'wrist_flex': qpos[3] * 180.0 / np.pi,
        'wrist_roll': qpos[4] * 180.0 / np.pi,
        'gripper': qpos[5] * 100 / np.pi
    }


def convert_to_list(dictionary):
    return [
        dictionary['shoulder_pan'] * np.pi / 180.0,
        dictionary['shoulder_lift'] * np.pi / 180.0,
        dictionary['elbow_flex'] * np.pi / 180.0,
        dictionary['wrist_flex'] * np.pi / 180.0,
        dictionary['wrist_roll'] * np.pi / 180.0,
        dictionary['gripper'] * np.pi / 100.0
    ]


def set_initial_pose(d, position_dict):
    pos = convert_to_list(position_dict)
    d.qpos[:] = pos


def send_position_command(d, position_dict):
    pos = convert_to_list(position_dict)
    d.ctrl[:] = pos


def move_to_pose(m, d, viewer, desired_position, duration):
    start_time = time.time()
    starting_pose = convert_to_dictionary(d.qpos.copy())

    while True:
        t = time.time() - start_time
        if t > duration:
            break

        alpha = min(t / duration, 1.0)

        position_dict = {}
        for joint in desired_position:
            p0 = starting_pose[joint]
            pf = desired_position[joint]
            position_dict[joint] = (1 - alpha) * p0 + alpha * pf

        send_position_command(d, position_dict)
        mujoco.mj_step(m, d)
        viewer.sync()

        time_until_next_step = m.opt.timestep - (time.time() - start_time - t)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)


def hold_position(m, d, viewer, position_dict, duration):
    start_time = time.time()
    while True:
        t = time.time() - start_time
        if t > duration:
            break
        send_position_command(d, position_dict)
        mujoco.mj_step(m, d)
        viewer.sync()

        time_until_next_step = m.opt.timestep - (time.time() - start_time - t)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)


def get_ee_pose(m, d):
    """Get current end-effector position and orientation from MuJoCo FK."""
    site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    pos = d.site_xpos[site_id].copy()
    rot = d.site_xmat[site_id].copy().reshape(3, 3)
    return pos, rot


def show_target(viewer, position, orientation, geom_offset=0):
    """
    Show an oriented target marker: a flat box with a direction arrow.

    Renders 3 geoms starting at geom_offset:
      [0] translucent red box at the target position & orientation
      [1] green arrow showing the gripper x-axis (jaw direction)
      [2] blue arrow showing the gripper z-axis (approach direction)
    """
    pos = np.array(position, dtype=np.float64)
    mat = np.array(orientation, dtype=np.float64).flatten()

    R = orientation
    arrow_len = 0.04
    arrow_r = 0.003

    # Flat box (wider in x/y, thin in z to show orientation)
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[geom_offset],
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.018, 0.012, 0.005],
        pos=pos, mat=mat,
        rgba=[1, 0, 0, 0.25])

    # Green arrow along x-axis (jaw open/close direction)
    x_axis = R[:, 0]
    arrow_pos = pos + x_axis * (arrow_len / 2)
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[geom_offset + 1],
        type=mujoco.mjtGeom.mjGEOM_ARROW,
        size=[arrow_r, arrow_r, arrow_len],
        pos=arrow_pos.astype(np.float64),
        mat=mat,
        rgba=[0, 0.8, 0, 0.8])

    # Blue arrow along z-axis (approach direction)
    z_axis = R[:, 2]
    arrow_pos_z = pos + z_axis * (arrow_len / 2)
    # Build rotation matrix with z-axis as the arrow direction
    z_mat = _axis_to_arrow_mat(z_axis)
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[geom_offset + 2],
        type=mujoco.mjtGeom.mjGEOM_ARROW,
        size=[arrow_r, arrow_r, arrow_len],
        pos=arrow_pos_z.astype(np.float64),
        mat=z_mat.flatten().astype(np.float64),
        rgba=[0, 0.3, 1, 0.8])

    viewer.user_scn.ngeom = max(viewer.user_scn.ngeom, geom_offset + 3)


def _axis_to_arrow_mat(direction):
    """Build a rotation matrix whose z-column points along `direction`."""
    z = direction / np.linalg.norm(direction)
    # Pick an arbitrary perpendicular vector for x
    if abs(z[0]) < 0.9:
        x = np.cross(z, [1, 0, 0])
    else:
        x = np.cross(z, [0, 1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def show_cylinder(viewer, position, rotation, radius=0.0245,
                  halfheight=0.05, rgba=None):
    if rgba is None:
        rgba = [1, 0, 0, 1]
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[0],
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[radius, halfheight, 0],
        pos=np.array(position, dtype=np.float64),
        mat=np.array(rotation, dtype=np.float64).flatten(),
        rgba=rgba)
    viewer.user_scn.ngeom = 1


def show_cube(viewer, position, orientation, geom_num=0, halfwidth=0.013):
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[geom_num],
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[halfwidth, halfwidth, halfwidth],
        pos=np.array(position, dtype=np.float64),
        mat=np.array(orientation, dtype=np.float64).flatten(),
        rgba=[1, 0, 0, 0.2])
    viewer.user_scn.ngeom = geom_num + 1
    viewer.sync()
