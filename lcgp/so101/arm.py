"""
Helper for controlling the real SO-101 arm via lerobot.

Provides both raw joint-level control and high-level world-space control
using calibration transforms and analytical IK/FK.

Usage:
    from so101_arm import SO101Arm

    arm = SO101Arm()
    arm.connect()
    arm.move_to_zero()

    # High-level: move to world-space pose
    arm.move_to(target_pos=[10, -20, 5], target_dir=[0, 0, -1],
                target_rot=[1, 0, 0], gripper=100, duration=2.0)

    # Read world-space pose
    pos, dir, rot = arm.get_position()

    arm.disconnect()
"""

import os
import time
import numpy as np
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SO101Follower
from .analytical_kinematics import solve_inverse_kinematics, solve_forward_kinematics
from .matrix_fk import get_forward_kinematics
from ..llm_mode import is_llm_mode

PORT = "/dev/tty.usbmodem5A7A0158161"
ROBOT_ID = "main_follower"

# Calibration offsets: these values make the physical arm match the
# simulation zero position.
ZERO_OFFSETS = {
    "shoulder_pan": -5.0,
    "shoulder_lift": 0.0,
    "elbow_flex": 3.0,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}

# Joint limits in degrees (from MuJoCo model)
JOINT_LIMITS = {
    "shoulder_pan":  (-110.0,  110.0),
    "shoulder_lift": (-100.0,  100.0),
    "elbow_flex":    ( -96.8,   96.8),
    "wrist_flex":    ( -95.0,   95.0),
    "wrist_roll":    (-157.2,  162.8),
    "gripper":       (   0.0,  100.0),
}

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]

CONTROL_HZ = 30  # position command rate
TOOL_OFFSET = 0.004  # 0.4 cm — distance from gripperframe site to physical tip

CALIBRATION_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "calibration")


def _load_arm_transform():
    """Load arm_transform.npz (kinematics_cm -> world_cm).

    Returns (A, A_inv, t, calib_offsets) where world_cm = A @ kin_cm + t.
    A may be orthogonal (rigid) or general 3x3 (affine).
    calib_offsets is a dict with optional key:
      'zero_offsets_deg': 5-element array of joint zero corrections
    """
    path = os.path.join(CALIBRATION_DIR, "arm_transform.npz")
    data = np.load(path, allow_pickle=True)
    A = data['R']          # key kept as 'R' for backward compat
    t = data['t']
    A_inv = np.linalg.inv(A)
    calib_offsets = {}
    if 'zero_offsets_deg' in data:
        calib_offsets['zero_offsets_deg'] = data['zero_offsets_deg']
    return A, A_inv, t, calib_offsets


def _world_to_mujoco_pos(world_cm, A_inv, t_arm):
    """Convert world-space position (cm) to MuJoCo position (m).

    arm_transform: world_cm = A @ kin_cm + t_arm
    So:            kin_cm = A_inv @ (world_cm - t_arm)
    Then kin_cm -> mujoco_m: mj_x = -kin_y/100, mj_y = kin_x/100, mj_z = kin_z/100
    """
    kin_cm = A_inv @ (np.asarray(world_cm, dtype=float) - t_arm)
    return np.array([-kin_cm[1] / 100.0, kin_cm[0] / 100.0, kin_cm[2] / 100.0])


def _world_to_mujoco_dir(world_dir, A_inv):
    """Convert world-space direction vector to MuJoCo direction.

    Directions don't get translated: kin_dir = A_inv @ world_dir,
    then coordinate swap.
    """
    kin_dir = A_inv @ np.asarray(world_dir, dtype=float)
    mj_dir = np.array([-kin_dir[1], kin_dir[0], kin_dir[2]])
    norm = np.linalg.norm(mj_dir)
    return mj_dir / norm if norm > 1e-10 else mj_dir


def _mujoco_to_world_pos(mj_pos_m, A, t_arm):
    """Convert MuJoCo position (m) to world-space position (cm).

    mujoco -> kin_cm: kin_x = mj_y*100, kin_y = -mj_x*100, kin_z = mj_z*100
    Then: world_cm = A @ kin_cm + t_arm
    """
    kin_cm = np.array([mj_pos_m[1] * 100.0, -mj_pos_m[0] * 100.0, mj_pos_m[2] * 100.0])
    return A @ kin_cm + t_arm


def _mujoco_to_world_dir(mj_dir, A):
    """Convert MuJoCo direction to world-space direction."""
    kin_dir = np.array([mj_dir[1], -mj_dir[0], mj_dir[2]])
    world_dir = A @ kin_dir
    norm = np.linalg.norm(world_dir)
    return world_dir / norm if norm > 1e-10 else world_dir


def interpolate(start, end, num_steps):
    """Interpolate between two joint state dicts over num_steps.

    Args:
        start: dict of joint_name -> degrees
        end:   dict of joint_name -> degrees
        num_steps: number of intermediate waypoints (including final)

    Returns:
        list of num_steps dicts, ending at exactly `end`.
    """
    waypoints = []
    for step in range(1, num_steps + 1):
        t = step / num_steps
        wp = {}
        for name in JOINT_NAMES:
            if name not in start or name not in end:
                continue
            wp[name] = start[name] + (end[name] - start[name]) * t
        waypoints.append(wp)
    return waypoints


def _face_to_ik_rot(target_dir, target_rot):
    """Convert user-facing target_rot (jaw face normal = z-column) to
    IK target_rot (y-column = hinge axis).

    y-column = cross(z-column, x-column) = cross(target_rot, target_dir)
    """
    d = np.asarray(target_dir, dtype=float)
    r = np.asarray(target_rot, dtype=float)
    y = np.cross(r, d)
    n = np.linalg.norm(y)
    return y / n if n > 1e-10 else y


def _ik_rot_to_face(mj_dir, mj_y_col):
    """Convert IK y-column back to jaw face normal (z-column).

    z-column = cross(x-column, y-column) = cross(mj_dir, mj_y_col)
    """
    z = np.cross(mj_dir, mj_y_col)
    n = np.linalg.norm(z)
    return z / n if n > 1e-10 else z


def _solve_world_to_joints(target_pos, target_dir, target_rot, gripper,
                           A_inv, t_arm):
    """Solve IK for a world-space pose. Returns joint dict or None.

    target_rot is the jaw face normal (z-column). Internally converted to
    y-column (hinge axis) for the IK solver.
    """
    mj_pos = _world_to_mujoco_pos(target_pos, A_inv, t_arm)
    mj_dir = _world_to_mujoco_dir(target_dir, A_inv)
    mj_face = _world_to_mujoco_dir(target_rot, A_inv)
    # IK expects y-column (hinge axis), not z-column (face normal)
    mj_ik_rot = _face_to_ik_rot(mj_dir, mj_face)
    ik = solve_inverse_kinematics(mj_pos, target_dir=mj_dir, target_rot=mj_ik_rot, tool_offset=TOOL_OFFSET)
    if ik is not None and gripper is not None:
        ik["gripper"] = gripper
    return ik


_CALIB_JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
                      "wrist_flex", "wrist_roll"]


class SO101Arm:
    def __init__(self, port=PORT, robot_id=ROBOT_ID):
        self.cfg = SO101FollowerConfig(
            port=port,
            id=robot_id,
            use_degrees=True,
        )
        self.robot = SO101Follower(self.cfg)
        self._A = None       # forward: world = A @ kin + t
        self._A_inv = None   # inverse: kin = A_inv @ (world - t)
        self._t_arm = None
        # Effective zero offsets (base + calibration corrections)
        self._zero_offsets = dict(ZERO_OFFSETS)

    def _ensure_transform(self):
        if self._A is None:
            self._A, self._A_inv, self._t_arm, calib = _load_arm_transform()
            # Apply calibration joint zero corrections:
            # The optimizer found that adding delta to the model joint angles
            # improves the fit. So the real zero is shifted by -delta relative
            # to the hardware offset, i.e. subtract delta from the offset
            # sent to the servos.
            if 'zero_offsets_deg' in calib:
                names = calib.get('zero_offset_names',
                                  _CALIB_JOINT_NAMES)
                for name, delta in zip(names, calib['zero_offsets_deg']):
                    name = str(name)  # numpy string → str
                    self._zero_offsets[name] = ZERO_OFFSETS[name] - delta

    def connect(self):
        if is_llm_mode():
            print(f"[ARM] Connecting to SO-101 on {PORT}...")
        self.robot.connect(calibrate=True)
        if is_llm_mode():
            print(f"[ARM] Connected.")

    def disconnect(self):
        if is_llm_mode():
            print(f"[ARM] Disconnecting.")
        self.robot.disconnect()

    # ── Raw joint-level control ──────────────────────────────────

    def get_position_raw(self):
        """Return joint positions in degrees with zero offsets applied."""
        self._ensure_transform()
        obs = self.robot.get_observation()
        return {
            name: obs[f"{name}.pos"] - self._zero_offsets[name]
            for name in JOINT_NAMES
        }

    def send_position_raw(self, position):
        """Send joint positions in degrees (zero-offset corrected).

        Args:
            position: dict mapping joint names to target angles in degrees.
                      Missing joints are left unchanged.
        """
        self._ensure_transform()
        action = {}
        for name in JOINT_NAMES:
            if name in position:
                action[f"{name}.pos"] = position[name] + self._zero_offsets[name]
        self.robot.send_action(action)

    def move_to_raw(self, target, duration=2.0):
        """Smoothly interpolate from current position to target over duration.

        Args:
            target:   dict of joint_name -> degrees (missing joints stay put)
            duration: seconds for the move
        """
        current = self.get_position_raw()
        full_target = {name: target.get(name, current.get(name, 0.0))
                       for name in JOINT_NAMES}
        full_current = {name: current.get(name, 0.0) for name in JOINT_NAMES}

        num_steps = max(1, int(duration * CONTROL_HZ))
        dt = duration / num_steps
        waypoints = interpolate(full_current, full_target, num_steps)

        for wp in waypoints:
            self.send_position_raw(wp)
            time.sleep(dt)

    def move_to_zero(self, duration=3.0):
        """Smoothly move all joints to the zero position."""
        self.move_to_raw({name: 0.0 for name in JOINT_NAMES}, duration)

    # ── High-level world-space control ───────────────────────────

    def get_position(self):
        """Read current joint angles, apply FK, transform to world space.

        Returns:
            (target_pos, target_dir, target_rot, gripper) where:
              - target_pos: np.array([x, y, z]) in world cm
              - target_dir: np.array([dx, dy, dz]) unit direction the gripper points
              - target_rot: np.array([rx, ry, rz]) unit jaw face normal direction
              - gripper: float in [0, 100]
        """
        self._ensure_transform()
        joints = self.get_position_raw()
        fk_pos, fk_rot = get_forward_kinematics(joints)

        mj_dir = fk_rot[:, 0]
        mj_face = fk_rot[:, 2]

        world_pos = _mujoco_to_world_pos(fk_pos, self._A, self._t_arm)
        world_dir = _mujoco_to_world_dir(mj_dir, self._A)
        world_rot = _mujoco_to_world_dir(mj_face, self._A)

        if is_llm_mode():
            print(f"[ARM] get_position -> pos=[{world_pos[0]:+.1f}, {world_pos[1]:+.1f}, {world_pos[2]:+.1f}] cm  gripper={joints.get('gripper', 0.0):.0f}")

        return world_pos, world_dir, world_rot, joints.get("gripper", 0.0)

    def send_position(self, target_pos, target_dir, target_rot, gripper=None):
        """Solve IK for world-space pose and send to arm.

        Args:
            target_pos: [x, y, z] in world cm
            target_dir: [dx, dy, dz] unit direction the gripper points
            target_rot: [rx, ry, rz] unit jaw normal direction
            gripper: gripper value 0-100, or None to leave unchanged

        Returns:
            Joint dict sent, or None if IK failed.
        """
        self._ensure_transform()
        mj_pos = _world_to_mujoco_pos(target_pos, self._A_inv, self._t_arm)
        mj_dir = _world_to_mujoco_dir(target_dir, self._A_inv)
        mj_rot = _world_to_mujoco_dir(target_rot, self._A_inv)

        ik = solve_inverse_kinematics(mj_pos, target_dir=mj_dir, target_rot=mj_rot, tool_offset=TOOL_OFFSET)
        if ik is None:
            return None

        if gripper is not None:
            ik["gripper"] = gripper
        self.send_position_raw(ik)
        return ik

    def move_to(self, target_pos, target_dir, target_rot, gripper=None,
                duration=2.0):
        """Move to a world-space pose by solving IK at start/end and
        interpolating in joint space. This avoids wrist_roll dead zone issues.

        Args:
            target_pos: [x, y, z] in world cm
            target_dir: [dx, dy, dz] unit direction the gripper points
            target_rot: [rx, ry, rz] unit jaw normal direction
            gripper: target gripper value 0-100 (None = keep current)
            duration: seconds for the move

        Returns:
            Target joint dict, or None if IK failed.
        """
        self._ensure_transform()
        target_pos = np.asarray(target_pos, dtype=float)
        target_dir = np.asarray(target_dir, dtype=float)
        target_dir /= np.linalg.norm(target_dir)
        target_rot = np.asarray(target_rot, dtype=float)
        target_rot /= np.linalg.norm(target_rot)

        if gripper is None:
            gripper = self.get_position_raw().get("gripper", 0.0)

        if is_llm_mode():
            print(f"[ARM] move_to pos=[{target_pos[0]:+.1f}, {target_pos[1]:+.1f}, {target_pos[2]:+.1f}] cm  gripper={gripper:.0f}  duration={duration:.1f}s")

        target_joints = _solve_world_to_joints(
            target_pos, target_dir, target_rot, gripper,
            self._A_inv, self._t_arm
        )
        if target_joints is None:
            print(f"[ARM] ERROR: IK failed for target position")
            return None

        if is_llm_mode():
            print(f"[ARM] IK solved, moving...")
        self.move_to_raw(target_joints, duration=duration)
        if is_llm_mode():
            print(f"[ARM] Move complete.")
        return target_joints

    # ── Wrist camera frame helpers ──────────────────────────────
    # The wrist camera is mounted on the gripper looking along the
    # approach direction. Its image plane is perpendicular to the
    # gripper's approach axis. Movements in (cam_dx, cam_dy) translate
    # to world-space movements perpendicular to the approach.
    #
    # The mapping from camera (dx, dy) to gripper-frame axes depends on
    # the physical mounting (rotation/flip). Configured via wrist_camera
    # config (axis_mapping). Determined empirically by wrist_test.py.

    def get_wrist_axes(self):
        """Return (cam_x_world, cam_y_world) — unit vectors in world cm
        that correspond to a +1 pixel-x and +1 pixel-y movement in the
        (transformed) wrist camera image.

        Default mapping (no rotation/flip on the camera):
            cam_x = gripper hinge axis (y-column of FK rotation)
            cam_y = jaw face normal (z-column of FK rotation)
        wrist_test.py prints the observed mapping; update the config
        accordingly.
        """
        from ..server.wrist_camera import load_wrist_config

        self._ensure_transform()
        joints = self.get_position_raw()
        _, fk_rot = get_forward_kinematics(joints)

        # gripper-frame axes in MuJoCo
        mj_y = fk_rot[:, 1]  # hinge axis
        mj_z = fk_rot[:, 2]  # jaw face normal

        # Convert to world coordinates
        wy = _mujoco_to_world_dir(mj_y, self._A)
        wz = _mujoco_to_world_dir(mj_z, self._A)

        cfg = load_wrist_config()
        mapping = cfg.get("axis_mapping", {
            "cam_x": "+y", "cam_y": "+z",
        })

        def resolve(spec: str) -> np.ndarray:
            sign = 1.0
            if spec.startswith("-"):
                sign = -1.0
                spec = spec[1:]
            elif spec.startswith("+"):
                spec = spec[1:]
            axis_map = {"y": wy, "z": wz, "x": _mujoco_to_world_dir(fk_rot[:, 0], self._A)}
            return sign * axis_map[spec]

        cam_x_world = resolve(mapping["cam_x"])
        cam_y_world = resolve(mapping["cam_y"])
        return cam_x_world, cam_y_world

    def move_in_wrist_frame(self, dx_cm: float, dy_cm: float,
                            gripper=None, duration: float = 1.0):
        """Move the gripper by (dx_cm, dy_cm) in the wrist camera image plane.

        +dx is "right" in the wrist image; +dy is "down" in the wrist image
        (after rotation/flip transforms have been applied).

        Use this for fine alignment when the gripper is already near the
        target and you can see it in the wrist camera.
        """
        if is_llm_mode():
            print(f"[ARM] move_in_wrist_frame dx={dx_cm:+.2f} dy={dy_cm:+.2f} cm")

        pos, direction, rotation, current_gripper = self.get_position()
        cam_x_world, cam_y_world = self.get_wrist_axes()

        new_pos = pos + dx_cm * cam_x_world + dy_cm * cam_y_world
        if gripper is None:
            gripper = current_gripper

        return self.move_to(new_pos, direction, rotation,
                            gripper=gripper, duration=duration)

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.disconnect()
