"""
Inverse kinematics for the SO-101 robot arm using mink (QP-based IK).

Wraps the mink library to provide the same interface as the old solver.
"""

import numpy as np
import mujoco
import mink
from so101_mujoco_utils import convert_to_list, convert_to_dictionary

_SITE_NAME = "gripperframe"


def _orientation_error(R_desired, R_current):
    """Angle-axis orientation error between two rotation matrices."""
    R_err = R_desired @ R_current.T
    return 0.5 * np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ])


def get_inverse_kinematics(target_position, target_orientation, m, d,
                           gripper=50.0, max_iter=300, pos_tol=1e-4,
                           rot_tol=5e-3, orientation_weight=1.0,
                           position_weight=1.0):
    """
    Solve IK using mink's QP-based solver.

    Args:
        target_position:    (3,) target xyz in world frame (metres)
        target_orientation: (3,3) target rotation matrix
        m, d:               MuJoCo model and data
        gripper:            gripper opening (0-100)
        orientation_weight: weight for orientation cost
        position_weight:    weight for position cost

    Returns:
        dict with joint angles in degrees + gripper
    """
    target_pos = np.asarray(target_position, dtype=np.float64)
    target_rot = np.asarray(target_orientation, dtype=np.float64)
    gripper_rad = gripper * np.pi / 100.0

    # Build SE3 target
    T = np.eye(4)
    T[:3, :3] = target_rot
    T[:3, 3] = target_pos
    target_se3 = mink.lie.SE3.from_matrix(T)

    # Create frame task
    task = mink.FrameTask(
        frame_name=_SITE_NAME,
        frame_type="site",
        position_cost=position_weight,
        orientation_cost=orientation_weight,
    )
    task.set_target(target_se3)

    # Save and restore state
    qpos_orig = d.qpos.copy()
    ctrl_orig = d.ctrl.copy()

    # Multi-start: try several initial configs, keep best
    seeds = _build_seeds(target_pos, target_rot, m, d)

    best_q = None
    best_cost = np.inf

    for seed in seeds:
        q_result, pe, re = _solve_from_seed(
            seed, task, target_pos, target_rot, gripper_rad,
            m, d, max_iter, pos_tol, rot_tol)
        cost = pe * 1000.0 + re
        if pe < pos_tol and re < rot_tol:
            best_q = q_result
            best_cost = cost
            break
        if cost < best_cost:
            best_cost = cost
            best_q = q_result

    # Restore
    d.qpos[:] = qpos_orig
    d.ctrl[:] = ctrl_orig
    mujoco.mj_forward(m, d)

    result = convert_to_dictionary(np.append(best_q, gripper_rad))

    # Evaluate
    d.qpos[:5] = best_q
    d.qpos[5] = gripper_rad
    mujoco.mj_forward(m, d)
    site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, _SITE_NAME)
    ee_pos = d.site_xpos[site_id].copy()
    ee_rot = d.site_xmat[site_id].reshape(3, 3)
    final_pe = np.linalg.norm(target_pos - ee_pos)
    final_re = np.linalg.norm(_orientation_error(target_rot, ee_rot))

    d.qpos[:] = qpos_orig
    d.ctrl[:] = ctrl_orig
    mujoco.mj_forward(m, d)

    if final_pe > pos_tol or final_re > rot_tol:
        print(f"IK warning: pos_err={final_pe:.4f} m, "
              f"rot_err={final_re:.4f} rad")

    return result


def _solve_from_seed(seed, task, target_pos, target_rot, gripper_rad,
                     m, d, max_iter, pos_tol, rot_tol):
    """Run mink IK from a single seed configuration."""
    site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, _SITE_NAME)
    dt = 0.02

    # Set initial config
    d.qpos[:5] = seed
    d.qpos[5] = gripper_rad
    mujoco.mj_forward(m, d)

    config = mink.Configuration(m, d.qpos.copy())

    for _ in range(max_iter):
        vel = mink.solve_ik(config, [task], dt, solver="daqp", damping=1e-5)
        q_new = config.integrate(vel, dt)
        config = mink.Configuration(m, q_new)

        # Update MuJoCo to read site pose
        d.qpos[:] = q_new
        mujoco.mj_forward(m, d)

        ee_pos = d.site_xpos[site_id]
        ee_rot = d.site_xmat[site_id].reshape(3, 3)
        pe = np.linalg.norm(target_pos - ee_pos)
        re = np.linalg.norm(_orientation_error(target_rot, ee_rot))

        if pe < pos_tol and re < rot_tol:
            break

    q_result = config.q[:5].copy()
    return q_result, pe, re


def _build_seeds(target_pos, target_rot, m, d):
    """Generate diverse seed configurations."""
    target_x = target_rot[:, 0]
    est_pan_jaw = np.arctan2(-target_x[1], -target_x[0])
    est_pan_pos = np.arctan2(target_pos[1], target_pos[0])

    base_seeds = [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, np.deg2rad(40), np.deg2rad(-20), np.deg2rad(70), 0.0],
        [0.0, np.deg2rad(85), 0.0, np.deg2rad(95), 0.0],
        [0.0, np.deg2rad(60), np.deg2rad(-30), np.deg2rad(60), 0.0],
        [0.0, np.deg2rad(20), np.deg2rad(-40), np.deg2rad(90), 0.0],
        [0.0, np.deg2rad(50), np.deg2rad(-50), np.deg2rad(90), 0.0],
        # Folded-back configs
        [0.0, np.deg2rad(50), np.deg2rad(70), np.deg2rad(-95), np.deg2rad(163)],
        [0.0, np.deg2rad(40), np.deg2rad(50), np.deg2rad(-80), np.deg2rad(163)],
        [0.0, np.deg2rad(60), np.deg2rad(80), np.deg2rad(-95), np.deg2rad(90)],
        [0.0, np.deg2rad(30), np.deg2rad(60), np.deg2rad(-90), np.deg2rad(-157)],
    ]

    seeds = [d.qpos[:5].copy()]
    pan_values = [0.0, est_pan_jaw, est_pan_pos, -est_pan_pos]
    for s in base_seeds:
        for pan in pan_values:
            s_pan = np.array(s, dtype=np.float64)
            s_pan[0] = pan
            seeds.append(s_pan)

    return seeds


def verify_ik(joint_config, target_position, target_orientation, m, d):
    """
    Verify an IK solution against desired position and orientation.

    Returns:
        ee_pos, ee_rot, pos_err, rot_err, jaw_yaw_err, tilt_err
    """
    qpos_orig = d.qpos.copy()

    d.qpos[:] = convert_to_list(joint_config)
    mujoco.mj_forward(m, d)

    site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, _SITE_NAME)
    ee_pos = d.site_xpos[site_id].copy()
    ee_rot = d.site_xmat[site_id].reshape(3, 3).copy()

    pos_err = np.linalg.norm(np.asarray(target_position) - ee_pos)
    rot_err = np.linalg.norm(_orientation_error(
        np.asarray(target_orientation), ee_rot))

    tgt_rot = np.asarray(target_orientation)
    jaw_yaw_tgt = np.degrees(np.arctan2(-tgt_rot[1, 0], -tgt_rot[0, 0]))
    jaw_yaw_act = np.degrees(np.arctan2(-ee_rot[1, 0], -ee_rot[0, 0]))
    jaw_yaw_err = abs((jaw_yaw_tgt - jaw_yaw_act + 180) % 360 - 180)

    tgt_z = tgt_rot[:, 2]
    act_z = ee_rot[:, 2]
    tilt_tgt = np.degrees(np.arccos(np.clip(-tgt_z[2], -1, 1)))
    tilt_act = np.degrees(np.arccos(np.clip(-act_z[2], -1, 1)))
    tilt_err = abs(tilt_tgt - tilt_act)

    d.qpos[:] = qpos_orig
    mujoco.mj_forward(m, d)

    return ee_pos, ee_rot, pos_err, rot_err, jaw_yaw_err, tilt_err
