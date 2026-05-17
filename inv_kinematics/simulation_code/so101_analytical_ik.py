"""
Analytical inverse kinematics for the SO-101 robot arm.

Decomposes into:
  1. Shoulder pan: solved from target xy position
  2. Planar 3-link arm (shoulder_lift, elbow_flex, wrist_flex):
     solved in the z-rotational plane using trig

Geometry calibrated from FK at zero config (xz plane, y ignored).
"""

import numpy as np
from so101_forward_kinematics import get_forward_kinematics, get_gw1, get_g12, get_g23, get_g34, get_g45, get_g5t

# ── Calibrate geometry from zero config ──────────────────────────

def _calibrate():
    """Compute link lengths and zero-config angles from FK."""
    zero = {'shoulder_pan': 0, 'shoulder_lift': 0, 'elbow_flex': 0,
            'wrist_flex': 0, 'wrist_roll': 0, 'gripper': 0}

    T = np.eye(4)
    frames = {}
    for name, g in [('shoulder', get_gw1(0)),
                    ('upper_arm', get_g12(0)),
                    ('lower_arm', get_g23(0)),
                    ('wrist', get_g34(0)),
                    ('gripper', get_g45(0)),
                    ('tool', get_g5t())]:
        T = T @ g
        frames[name] = T[:3, 3].copy()

    # Set tool z = gripper z (ignore off-axis tool-gripper translation)
    frames['tool'][2] = frames['gripper'][2]

    # Shoulder position (pan pivot)
    s = frames['shoulder']

    # Positions in rotational plane (r from shoulder, z in world).
    # At zero config the rotational plane = xz, so r = x - shoulder_x.
    ua = np.array([frames['upper_arm'][0] - s[0], frames['upper_arm'][2]])
    la = np.array([frames['lower_arm'][0] - s[0], frames['lower_arm'][2]])
    w  = np.array([frames['wrist'][0] - s[0], frames['wrist'][2]])
    t  = np.array([frames['tool'][0] - s[0], frames['tool'][2]])

    # Link vectors and lengths
    d1 = la - ua  # upper_arm → lower_arm
    d2 = w - la   # lower_arm → wrist
    d3 = t - w    # wrist → tool

    L1 = np.linalg.norm(d1)
    L2 = np.linalg.norm(d2)
    L3 = np.linalg.norm(d3)

    # Zero-config absolute angles (CCW from +r axis)
    a1_0 = np.arctan2(d1[1], d1[0])
    a2_0 = np.arctan2(d2[1], d2[0])
    a3_0 = np.arctan2(d3[1], d3[0])

    return s, ua, L1, L2, L3, a1_0, a2_0, a3_0


_SHOULDER, _UA, _L1, _L2, _L3, _A1_0, _A2_0, _A3_0 = _calibrate()


def _print_calibration():
    print("Calibrated planar geometry:")
    print(f"  Shoulder (world):  ({_SHOULDER[0]:.5f}, {_SHOULDER[1]:.5f}, {_SHOULDER[2]:.5f})")
    print(f"  Upper arm (r, z):  ({_UA[0]:.5f}, {_UA[1]:.5f})")
    print(f"  L1 (ua→la):  {_L1:.5f} m  angle_0 = {np.degrees(_A1_0):.1f}°")
    print(f"  L2 (la→w):   {_L2:.5f} m  angle_0 = {np.degrees(_A2_0):.1f}°")
    print(f"  L3 (w→tool): {_L3:.5f} m  angle_0 = {np.degrees(_A3_0):.1f}°")


# ── Analytical IK ────────────────────────────────────────────────

def solve_ik(target_pos, target_dir=None, target_rot=None, elbow_up=True,
             exact=True, tool_offset=0.0):
    """
    Analytical IK for the SO-101.

    Args:
        target_pos:  (3,) target tool position in world frame (metres)
        target_dir:  (3,) unit vector, direction the gripper points (world frame).
                     Only the component in the z-rotational plane is used.
                     If None, defaults to straight down [0, 0, -1].
        target_rot:  (3,) unit vector, desired jaw normal direction (world frame).
                     Must be orthogonal to target_dir. Controls wrist_roll.
                     If None, wrist_roll is set to 0.
        elbow_up:    If True, prefer elbow-up solution.
        exact:       If True (default), return None when unreachable instead of
                     sweeping for an approximate solution.
        tool_offset: Extra distance (metres) along the approach direction to
                     extend the effective tool length. Use this to target the
                     physical gripper tip instead of the gripperframe site.

    Returns:
        dict with joint angles in degrees + gripper, or None if unreachable.
    """
    target_pos = np.asarray(target_pos, dtype=np.float64)
    if target_dir is None:
        target_dir = np.array([0.0, 0.0, -1.0])
    target_dir = np.asarray(target_dir, dtype=np.float64)

    # Offset target so the extended tip reaches the target
    # The tip is tool_offset further along the approach direction from the site,
    # so the site must stop tool_offset short of the target.
    ik_target = target_pos - tool_offset * target_dir

    # ── Pass 1: solve with simplified planar geometry ──
    result = _solve_planar(ik_target, target_dir, elbow_up, exact)
    if result is None:
        return None

    # Set wrist_roll before correction so it's included in FK
    if target_rot is not None:
        result['wrist_roll'] = _solve_wrist_roll(result, target_rot)

    # ── Pass 2: compensate for off-axis tool offset ──
    # The planar model ignores the off-axis component of the gripper-to-tool
    # transform.  Now that we know the full orientation (including roll),
    # compute the real FK position error and correct for it.
    fk_pos, _ = get_forward_kinematics(result)
    offset = fk_pos - ik_target
    corrected_target = ik_target - offset
    result2 = _solve_planar(corrected_target, target_dir, elbow_up, exact)
    if result2 is not None:
        result = result2
        if target_rot is not None:
            result['wrist_roll'] = _solve_wrist_roll(result, target_rot)

    return result


def _solve_planar(target_pos, target_dir, elbow_up, exact):
    """Single-pass planar IK solve (no offset correction)."""
    tx, ty, tz = target_pos
    sx, sy, sz = _SHOULDER

    # Shoulder pan
    dx_xy = tx - sx
    dy_xy = ty - sy
    r_target = np.sqrt(dx_xy**2 + dy_xy**2)
    pan_rad = -np.arctan2(dy_xy, dx_xy)

    # Target in rotational plane
    target_rz = np.array([r_target, tz])

    # Project direction onto rotational plane
    cos_pan = np.cos(pan_rad)
    sin_pan = np.sin(pan_rad)
    dir_r = target_dir[0] * cos_pan + target_dir[1] * sin_pan
    dir_z = target_dir[2]

    dir_mag = np.sqrt(dir_r**2 + dir_z**2)
    if dir_mag < 1e-10:
        return None
    dir_r /= dir_mag
    dir_z /= dir_mag

    # Wrist position
    wrist_r = target_rz[0] - _L3 * dir_r
    wrist_z = target_rz[1] - _L3 * dir_z

    # Two-link IK
    result = _solve_2link(wrist_r, wrist_z, pan_rad, dir_r, dir_z,
                          target_rz, elbow_up)
    if result is None and not exact:
        best = None
        best_cost = np.inf
        for phi3_deg in range(-180, 181, 5):
            phi3 = np.radians(phi3_deg)
            wr = target_rz[0] - _L3 * np.cos(phi3)
            wz = target_rz[1] - _L3 * np.sin(phi3)
            res = _solve_2link(wr, wz, pan_rad, np.cos(phi3), np.sin(phi3),
                               target_rz, elbow_up)
            if res is None:
                continue
            desired_phi3 = np.arctan2(dir_z, dir_r)
            angle_diff = abs((phi3 - desired_phi3 + np.pi) % (2*np.pi) - np.pi)
            if angle_diff < best_cost:
                best_cost = angle_diff
                best = res
        result = best

    return result


def _solve_wrist_roll(joint_config, target_rot):
    """Compute wrist_roll to align the y-column of the tool frame with target_rot.

    The x-column of the tool frame is invariant to wrist_roll (it is the
    roll axis).  The y and z columns rotate with wrist_roll in the plane
    perpendicular to x.  We find the angle that maps y0 → target_rot.
    """
    target_rot = np.asarray(target_rot, dtype=np.float64)

    # FK at roll=0 to get reference frame
    cfg0 = dict(joint_config)
    cfg0['wrist_roll'] = 0.0
    _, rot0 = get_forward_kinematics(cfg0)

    x0 = rot0[:, 0]  # roll axis (invariant)
    y0 = rot0[:, 1]  # reference y at roll=0
    z0 = rot0[:, 2]  # reference z at roll=0

    # Project target_rot onto the plane perpendicular to x0
    proj = target_rot - np.dot(target_rot, x0) * x0
    proj_mag = np.linalg.norm(proj)
    if proj_mag < 1e-10:
        return 0.0
    proj /= proj_mag

    # y(θ) = cos(θ)*y0 - sin(θ)*z0
    # So cos(θ) = dot(proj, y0), sin(θ) = -dot(proj, z0)
    cos_roll = np.dot(proj, y0)
    sin_roll = -np.dot(proj, z0)
    roll_rad = np.arctan2(sin_roll, cos_roll)

    return np.degrees(roll_rad)


def _solve_2link(wrist_r, wrist_z, pan_rad, dir_r, dir_z,
                 target_rz, elbow_up):
    """Solve the 2-link IK sub-problem. Returns joint dict or None."""
    dr = wrist_r - _UA[0]
    dz = wrist_z - _UA[1]
    D = np.sqrt(dr**2 + dz**2)

    # Check reachability
    if D > _L1 + _L2 - 1e-6 or D < abs(_L1 - _L2) + 1e-6:
        return None

    alpha = np.arctan2(dz, dr)  # angle from ua to wrist

    # Law of cosines
    cos_gamma = (_L1**2 + D**2 - _L2**2) / (2 * _L1 * D)
    cos_gamma = np.clip(cos_gamma, -1, 1)
    gamma = np.arccos(cos_gamma)

    if elbow_up:
        phi1 = alpha + gamma
    else:
        phi1 = alpha - gamma

    la_r = _UA[0] + _L1 * np.cos(phi1)
    la_z = _UA[1] + _L1 * np.sin(phi1)
    phi2 = np.arctan2(wrist_z - la_z, wrist_r - la_r)
    phi3 = np.arctan2(dir_z, dir_r)

    theta_sl = _A1_0 - phi1
    theta_ef = (_A2_0 - _A1_0) + phi1 - phi2
    theta_wf = (_A3_0 - _A2_0) + phi2 - phi3

    result = {
        'shoulder_pan': np.degrees(pan_rad),
        'shoulder_lift': np.degrees(theta_sl),
        'elbow_flex': np.degrees(theta_ef),
        'wrist_flex': np.degrees(theta_wf),
        'wrist_roll': 0.0,
        'gripper': 50,
    }

    # Check joint limits (approximate)
    limits = {'shoulder_pan': (-110, 110), 'shoulder_lift': (-100, 100),
              'elbow_flex': (-97, 97), 'wrist_flex': (-95, 95)}
    for name, (lo, hi) in limits.items():
        if result[name] < lo - 0.5 or result[name] > hi + 0.5:
            return None

    return result


# ── Verification ─────────────────────────────────────────────────

def verify_against_fk(joint_config):
    """Compare analytical solution against FK."""
    pos_fk, rot_fk = get_forward_kinematics(joint_config)
    return pos_fk, rot_fk


# ── Main: test and print ────────────────────────────────────────

if __name__ == "__main__":
    _print_calibration()

    print("\n" + "=" * 70)
    print("TEST: Verify analytical IK against FK at various targets")
    print("=" * 70)

    # Test targets in world frame (MuJoCo coords)
    targets = [
        ("forward reach",       [0.30, 0.0, 0.10], [0, 0, -1]),
        ("forward-right",       [0.20, -0.15, 0.05], [0, 0, -1]),
        ("forward-left",        [0.20, 0.15, 0.10], [0, 0, -1]),
        ("close low",           [0.15, 0.0, 0.05], [0, 0, -1]),
        ("angled approach",     [0.25, 0.0, 0.05], [-0.707, 0, -0.707]),
        ("high reach",          [0.20, 0.0, 0.25], [0, 0, -1]),
    ]

    print(f"\n{'name':>20}  {'pos_err':>10}  {'sl':>7}  {'ef':>7}  {'wf':>7}  {'pan':>7}  status")
    print("-" * 80)

    for name, pos, direction in targets:
        pos = np.array(pos)
        direction = np.array(direction)

        ik = solve_ik(pos, direction)
        if ik is None:
            print(f"{name:>20}  {'---':>10}  {'---':>7}  {'---':>7}  {'---':>7}  {'---':>7}  UNREACHABLE")
            continue

        # Verify with FK
        fk_pos, fk_rot = get_forward_kinematics(ik)
        pos_err = np.linalg.norm(fk_pos - pos)

        # Check approach direction
        approach = fk_rot[:, 2]  # z-axis of gripper frame = approach direction
        dir_err = np.linalg.norm(approach - direction)

        status = "OK" if pos_err < 0.01 else "MISS"

        print(f"{name:>20}  {pos_err:10.4f}m  "
              f"{ik['shoulder_lift']:+7.1f}  {ik['elbow_flex']:+7.1f}  "
              f"{ik['wrist_flex']:+7.1f}  {ik['shoulder_pan']:+7.1f}  "
              f"{status}  (dir_err={dir_err:.3f})")

    # Also compare against MuJoCo if available
    try:
        import mujoco
        m = mujoco.MjModel.from_xml_path('../model/scene.xml')
        d = mujoco.MjData(m)
        site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'gripperframe')

        print("\n" + "=" * 70)
        print("TEST: Compare against MuJoCo FK")
        print("=" * 70)

        for name, pos, direction in targets:
            ik = solve_ik(np.array(pos), np.array(direction))
            if ik is None:
                print(f"{name:>20}  UNREACHABLE")
                continue

            # Set MuJoCo joints
            d.qpos[0] = np.radians(ik['shoulder_pan'])
            d.qpos[1] = np.radians(ik['shoulder_lift'])
            d.qpos[2] = np.radians(ik['elbow_flex'])
            d.qpos[3] = np.radians(ik['wrist_flex'])
            d.qpos[4] = np.radians(ik['wrist_roll'])
            d.qpos[5] = ik['gripper'] * np.pi / 100.0
            mujoco.mj_forward(m, d)

            mj_pos = d.site_xpos[site_id].copy()
            mj_rot = d.site_xmat[site_id].reshape(3, 3)

            pos_err_fk = np.linalg.norm(get_forward_kinematics(ik)[0] - pos)
            pos_err_mj = np.linalg.norm(mj_pos - pos)

            print(f"{name:>20}  FK_err={pos_err_fk:.4f}m  MJ_err={pos_err_mj:.4f}m  "
                  f"mj_pos=({mj_pos[0]:.4f},{mj_pos[1]:.4f},{mj_pos[2]:.4f})")

    except ImportError:
        print("MuJoCo not available, skipping MuJoCo comparison.")
