"""
Forward kinematics for the SO-101 robot arm.

Transformations derived from the MJCF model (so101_new_calib.xml).
Each g_{i,i+1}(theta) = T_static_i @ Rz(theta_i)
where T_static_i is the body-to-body transform from the MJCF and
Rz(theta_i) is the joint rotation (all joints rotate about local z).
"""

import numpy as np


def Rx(thetadeg):
    thetarad = np.deg2rad(thetadeg)
    c, s = np.cos(thetarad), np.sin(thetarad)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s, c]])


def Ry(thetadeg):
    thetarad = np.deg2rad(thetadeg)
    c, s = np.cos(thetarad), np.sin(thetarad)
    return np.array([[c, 0, s],
                     [0, 1, 0],
                     [-s, 0, c]])


def Rz(thetadeg):
    thetarad = np.deg2rad(thetadeg)
    c, s = np.cos(thetarad), np.sin(thetarad)
    return np.array([[c, -s, 0],
                     [s, c, 0],
                     [0, 0, 1]])


def _quat_to_rotmat(q):
    """Convert MuJoCo quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)]
    ])


def _make_transform(pos, rot):
    """Create 4x4 homogeneous transform from position and 3x3 rotation."""
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = pos
    return T


# ── Static transforms from MJCF body positions & quaternions ──

# base → shoulder: pos=(0.0388353, ~0, 0.0624), quat≈(0, 0, -1, 0)
# This is Rz(180) @ Rx(180) as noted in the tutorial
_R_base_shoulder = Rz(180) @ Rx(180)  # = [[-1,0,0],[0,1,0],[0,0,-1]]
_p_base_shoulder = np.array([0.0388353, 0.0, 0.0624])

# shoulder → upper_arm: pos=(-0.0303992, -0.0182778, -0.0542), quat=(0.5, -0.5, -0.5, -0.5)
_R_shoulder_upper = _quat_to_rotmat([0.5, -0.5, -0.5, -0.5])
_p_shoulder_upper = np.array([-0.0303992, -0.0182778, -0.0542])

# upper_arm → lower_arm: pos=(-0.11257, -0.028, ~0), quat≈(0.707, 0, 0, 0.707) = Rz(90°)
_R_upper_lower = _quat_to_rotmat([0.707107, 0.0, 0.0, 0.707107])
_p_upper_lower = np.array([-0.11257, -0.028, 0.0])

# lower_arm → wrist: pos=(-0.1349, 0.0052, ~0), quat≈(0.707, 0, 0, -0.707) = Rz(-90°)
_R_lower_wrist = _quat_to_rotmat([0.707107, 0.0, 0.0, -0.707107])
_p_lower_wrist = np.array([-0.1349, 0.0052, 0.0])

# wrist → gripper: pos=(~0, -0.0611, 0.0181), quat=(0.0172091, -0.0172091, 0.706897, 0.706897)
_R_wrist_gripper = _quat_to_rotmat([0.0172091, -0.0172091, 0.706897, 0.706897])
_p_wrist_gripper = np.array([0.0, -0.0611, 0.0181])

# gripper → tool (gripperframe site): pos=(-0.0079, -0.000218121, -0.0981274),
# quat=(0.707107, 0, 0.707107, 0)
_R_gripper_tool = _quat_to_rotmat([0.707107, 0.0, 0.707107, 0.0])
_p_gripper_tool = np.array([-0.0079, -0.000218121, -0.0981274])


def get_gw1(theta1_deg):
    """Transform from world to shoulder frame (joint 1: shoulder_pan)."""
    rotation = _R_base_shoulder @ Rz(theta1_deg)
    return _make_transform(_p_base_shoulder, rotation)


def get_g12(theta2_deg):
    """Transform from shoulder to upper_arm frame (joint 2: shoulder_lift)."""
    rotation = _R_shoulder_upper @ Rz(theta2_deg)
    return _make_transform(_p_shoulder_upper, rotation)


def get_g23(theta3_deg):
    """Transform from upper_arm to lower_arm frame (joint 3: elbow_flex)."""
    rotation = _R_upper_lower @ Rz(theta3_deg)
    return _make_transform(_p_upper_lower, rotation)


def get_g34(theta4_deg):
    """Transform from lower_arm to wrist frame (joint 4: wrist_flex)."""
    rotation = _R_lower_wrist @ Rz(theta4_deg)
    return _make_transform(_p_lower_wrist, rotation)


def get_g45(theta5_deg):
    """Transform from wrist to gripper frame (joint 5: wrist_roll)."""
    rotation = _R_wrist_gripper @ Rz(theta5_deg)
    return _make_transform(_p_wrist_gripper, rotation)


def get_g5t():
    """Transform from gripper frame to tool frame (static)."""
    return _make_transform(_p_gripper_tool, _R_gripper_tool)


def get_forward_kinematics(position_dict):
    """
    Compute end-effector position and orientation from joint angles (degrees).

    Returns:
        position: (3,) array of end-effector position in world frame
        rotation: (3,3) rotation matrix of end-effector in world frame
    """
    gw1 = get_gw1(position_dict['shoulder_pan'])
    g12 = get_g12(position_dict['shoulder_lift'])
    g23 = get_g23(position_dict['elbow_flex'])
    g34 = get_g34(position_dict['wrist_flex'])
    g45 = get_g45(position_dict['wrist_roll'])
    g5t = get_g5t()

    gwt = gw1 @ g12 @ g23 @ g34 @ g45 @ g5t

    position = gwt[:3, 3]
    rotation = gwt[:3, :3]
    return position, rotation


if __name__ == "__main__":
    # Test with zero configuration
    zero_config = {
        'shoulder_pan': 0.0,
        'shoulder_lift': 0.0,
        'elbow_flex': 0.0,
        'wrist_flex': 0.0,
        'wrist_roll': 0.0,
        'gripper': 0.0
    }
    pos, rot = get_forward_kinematics(zero_config)
    print("Zero config FK:")
    print(f"  Position: {pos}")
    print(f"  Rotation:\n{rot}")

    # Test with tutorial starting configuration
    start_config = {
        'shoulder_pan': -45.0,
        'shoulder_lift': 45.0,
        'elbow_flex': -45.0,
        'wrist_flex': 90.0,
        'wrist_roll': 0.0,
        'gripper': 50
    }
    pos, rot = get_forward_kinematics(start_config)
    print("\nStarting config FK:")
    print(f"  Position: {pos}")
    print(f"  Rotation:\n{rot}")
