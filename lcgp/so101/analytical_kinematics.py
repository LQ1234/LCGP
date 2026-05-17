"""
Analytical kinematics for the SO-101 robot arm.

Provides both forward and inverse kinematics using a planar decomposition:
  1. Shoulder pan isolates a z-rotational plane
  2. A 3-link planar arm (shoulder_lift, elbow_flex, wrist_flex) is solved in that plane

The planar model ignores the off-axis gripper-to-tool offset (~0.7 cm).
Set ignore_gripper_off_axis=False to compensate using the matrix FK as a
correction step (more accurate, but couples to wrist_roll).

Geometry is auto-calibrated from the matrix FK at zero config.
"""

import os
import numpy as np
from .matrix_fk import get_forward_kinematics as _matrix_fk, get_gw1, get_g12, get_g23, get_g34, get_g45, get_g5t


# ── Calibrate geometry from zero config ──────────────────────────

def _calibrate():
    """Compute link lengths and zero-config angles from FK."""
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

    s = frames['shoulder']

    # Positions in rotational plane (r from shoulder, z in world).
    ua = np.array([frames['upper_arm'][0] - s[0], frames['upper_arm'][2]])
    la = np.array([frames['lower_arm'][0] - s[0], frames['lower_arm'][2]])
    w  = np.array([frames['wrist'][0] - s[0], frames['wrist'][2]])
    t  = np.array([frames['tool'][0] - s[0], frames['tool'][2]])

    d1 = la - ua
    d2 = w - la
    d3 = t - w

    L1 = np.linalg.norm(d1)
    L2 = np.linalg.norm(d2)
    L3 = np.linalg.norm(d3)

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


# ── Helpers ──────────────────────────────────────────────────────

def _rz_to_3d(r, z, pan_rad):
    """Convert (r, z) in the rotational plane to 3D MuJoCo world coords."""
    sx, sy, sz = _SHOULDER
    cos_pan = np.cos(pan_rad)
    sin_pan = np.sin(pan_rad)
    x = sx + r * cos_pan
    y = sy - r * sin_pan
    return np.array([x, y, z])


def _dir_rz_to_3d(dir_r, dir_z, pan_rad):
    """Convert a direction (dr, dz) in the rotational plane to 3D."""
    cos_pan = np.cos(pan_rad)
    sin_pan = np.sin(pan_rad)
    d = np.array([dir_r * cos_pan, -dir_r * sin_pan, dir_z])
    n = np.linalg.norm(d)
    return d / n if n > 1e-10 else d


def dir_from_angle(angle_rad, pan_rad):
    """Convert a z-rotational-plane angle to a 3D direction vector.

    angle=0      → forward along the rotational plane (+r direction)
    angle=-pi/2  → straight down [0, 0, -1]
    angle=pi/2   → straight up   [0, 0, +1]
    """
    return _dir_rz_to_3d(np.cos(angle_rad), np.sin(angle_rad), pan_rad)


def _pan_rad_for_target(target_pos):
    """Compute the shoulder pan angle (rad) for a target position."""
    sx, sy, _ = _SHOULDER
    dx = target_pos[0] - sx
    dy = target_pos[1] - sy
    return -np.arctan2(dy, dx)


# ── Forward kinematics (planar) ─────────────────────────────────

def solve_forward_kinematics(joint_dict, tool_offset=0.0,
                             ignore_gripper_off_axis=True):
    """Analytical forward kinematics using the planar decomposition.

    Args:
        joint_dict: dict with at least shoulder_pan, shoulder_lift, elbow_flex,
                    wrist_flex (degrees). wrist_roll and gripper are ignored
                    in the planar model.
        tool_offset: extra distance (m) along approach direction beyond the
                     gripperframe site.
        ignore_gripper_off_axis: if True (default), use the simplified planar
                     model. If False, use the matrix FK for the final tool
                     position (accounts for the ~0.7 cm off-axis offset).

    Returns:
        dict with keys:
          'shoulder', 'upper_arm', 'lower_arm', 'wrist', 'tool' — 3D positions (m)
          'tool_dir' — unit approach direction (3D)
          'pan_rad'  — shoulder pan angle (rad)
    """
    pan_rad = np.radians(joint_dict['shoulder_pan'])

    # Joint angles → planar absolute angles
    phi1 = _A1_0 - np.radians(joint_dict['shoulder_lift'])
    phi2 = phi1 - np.radians(joint_dict['elbow_flex']) + (_A2_0 - _A1_0)
    phi3 = phi2 - np.radians(joint_dict['wrist_flex']) + (_A3_0 - _A2_0)

    # Planar positions (r, z)
    ua_rz = _UA
    la_rz = ua_rz + _L1 * np.array([np.cos(phi1), np.sin(phi1)])
    w_rz  = la_rz + _L2 * np.array([np.cos(phi2), np.sin(phi2)])
    t_rz  = w_rz  + _L3 * np.array([np.cos(phi3), np.sin(phi3)])

    # Convert to 3D
    points = {
        'shoulder':  np.array(_SHOULDER, dtype=np.float64),
        'upper_arm': _rz_to_3d(ua_rz[0], ua_rz[1], pan_rad),
        'lower_arm': _rz_to_3d(la_rz[0], la_rz[1], pan_rad),
        'wrist':     _rz_to_3d(w_rz[0],  w_rz[1],  pan_rad),
        'tool':      _rz_to_3d(t_rz[0],  t_rz[1],  pan_rad),
        'tool_dir':  _dir_rz_to_3d(np.cos(phi3), np.sin(phi3), pan_rad),
        'pan_rad':   pan_rad,
    }

    # Off-axis correction: replace planar tool with matrix FK result
    if not ignore_gripper_off_axis:
        fk_pos, _ = _matrix_fk(joint_dict)
        points['tool'] = fk_pos

    # Tool offset: extend along approach direction
    if tool_offset != 0.0:
        points['tool'] = points['tool'] + tool_offset * points['tool_dir']

    return points


# ── Inverse kinematics ──────────────────────────────────────────

def solve_inverse_kinematics(target_pos, target_dir=None, target_angle=None,
                             target_rot=None, elbow_up=True,
                             ignore_gripper_off_axis=False, tool_offset=0.0):
    """Analytical IK for the SO-101.

    Args:
        target_pos:  (3,) target tool position in world frame (metres).
        target_dir:  (3,) unit vector, gripper approach direction.
                     Only the component in the z-rotational plane is used.
                     Mutually exclusive with target_angle.
                     If both None, defaults to straight down [0, 0, -1].
        target_angle: angle (rad) in the z-rotational plane.
                     0 = forward, -pi/2 = down, pi/2 = up.
                     Mutually exclusive with target_dir.
        target_rot:  (3,) unit vector, desired jaw normal direction.
                     Controls wrist_roll. If None, wrist_roll = 0.
        elbow_up:    prefer elbow-up solution.
        ignore_gripper_off_axis:
                     If True, skip the off-axis compensation pass (faster,
                     ~0.7 cm less accurate). If False (default), compensate
                     using matrix FK.
        tool_offset: extra distance (m) along approach direction to extend
                     effective tool length.

    Returns:
        dict with joint angles in degrees + gripper, or None if unreachable.
    """
    target_pos = np.asarray(target_pos, dtype=np.float64)

    # Resolve direction
    if target_angle is not None and target_dir is None:
        pan_rad = _pan_rad_for_target(target_pos)
        target_dir = dir_from_angle(target_angle, pan_rad)
    elif target_dir is None:
        target_dir = np.array([0.0, 0.0, -1.0])
    target_dir = np.asarray(target_dir, dtype=np.float64)
    target_dir = target_dir / np.linalg.norm(target_dir)

    # Offset target so the extended tip reaches the target
    ik_target = target_pos - tool_offset * target_dir

    # Pass 1: planar solve
    result = _solve_planar(ik_target, target_dir, elbow_up, exact=True)
    if result is None:
        if ignore_gripper_off_axis:
            return None
        # Try approximate sweep when not ignoring off-axis
        result = _solve_planar(ik_target, target_dir, elbow_up, exact=False)
        if result is None:
            return None

    # Set wrist_roll before correction so it's included in FK
    if target_rot is not None:
        result['wrist_roll'] = _solve_wrist_roll(result, target_rot)

    # Pass 2: off-axis compensation
    if not ignore_gripper_off_axis:
        fk_pos, _ = _matrix_fk(result)
        offset = fk_pos - ik_target
        corrected_target = ik_target - offset
        result2 = _solve_planar(corrected_target, target_dir, elbow_up, exact=True)
        if result2 is not None:
            result = result2
            if target_rot is not None:
                result['wrist_roll'] = _solve_wrist_roll(result, target_rot)

    return result


# ── Internal planar solver ──────────────────────────────────────

def _solve_planar(target_pos, target_dir, elbow_up, exact):
    """Single-pass planar IK solve (no offset correction)."""
    tx, ty, tz = target_pos
    sx, sy, sz = _SHOULDER

    dx_xy = tx - sx
    dy_xy = ty - sy
    r_target = np.sqrt(dx_xy**2 + dy_xy**2)
    pan_rad = -np.arctan2(dy_xy, dx_xy)

    target_rz = np.array([r_target, tz])

    cos_pan = np.cos(pan_rad)
    sin_pan = np.sin(pan_rad)
    dir_r = target_dir[0] * cos_pan + target_dir[1] * sin_pan
    dir_z = target_dir[2]

    dir_mag = np.sqrt(dir_r**2 + dir_z**2)
    if dir_mag < 1e-10:
        return None
    dir_r /= dir_mag
    dir_z /= dir_mag

    wrist_r = target_rz[0] - _L3 * dir_r
    wrist_z = target_rz[1] - _L3 * dir_z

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
    """Compute wrist_roll to align the y-column of the tool frame with target_rot."""
    target_rot = np.asarray(target_rot, dtype=np.float64)

    cfg0 = dict(joint_config)
    cfg0['wrist_roll'] = 0.0
    _, rot0 = _matrix_fk(cfg0)

    x0 = rot0[:, 0]
    y0 = rot0[:, 1]
    z0 = rot0[:, 2]

    proj = target_rot - np.dot(target_rot, x0) * x0
    proj_mag = np.linalg.norm(proj)
    if proj_mag < 1e-10:
        return 0.0
    proj /= proj_mag

    cos_roll = np.dot(proj, y0)
    sin_roll = -np.dot(proj, z0)
    return np.degrees(np.arctan2(sin_roll, cos_roll))


def _solve_2link(wrist_r, wrist_z, pan_rad, dir_r, dir_z,
                 target_rz, elbow_up):
    """Solve the 2-link IK sub-problem. Returns joint dict or None."""
    dr = wrist_r - _UA[0]
    dz = wrist_z - _UA[1]
    D = np.sqrt(dr**2 + dz**2)

    if D > _L1 + _L2 - 1e-6 or D < abs(_L1 - _L2) + 1e-6:
        return None

    alpha = np.arctan2(dz, dr)
    cos_gamma = np.clip((_L1**2 + D**2 - _L2**2) / (2 * _L1 * D), -1, 1)
    gamma = np.arccos(cos_gamma)

    phi1 = alpha + gamma if elbow_up else alpha - gamma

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

    limits = {'shoulder_pan': (-110, 110), 'shoulder_lift': (-100, 100),
              'elbow_flex': (-97, 97), 'wrist_flex': (-95, 95)}
    for name, (lo, hi) in limits.items():
        if result[name] < lo - 0.5 or result[name] > hi + 0.5:
            return None

    return result


# ── Main: compare planar FK against matrix FK ───────────────────

if __name__ == "__main__":
    _print_calibration()

    print("\n" + "=" * 70)
    print("TEST: Compare planar FK vs matrix FK at various configs")
    print("=" * 70)

    configs = [
        ("zero",          dict(shoulder_pan=0, shoulder_lift=0, elbow_flex=0,
                               wrist_flex=0, wrist_roll=0, gripper=50)),
        ("pan 45",        dict(shoulder_pan=45, shoulder_lift=0, elbow_flex=0,
                               wrist_flex=0, wrist_roll=0, gripper=50)),
        ("lift 45",       dict(shoulder_pan=0, shoulder_lift=45, elbow_flex=0,
                               wrist_flex=0, wrist_roll=0, gripper=50)),
        ("elbow -45",     dict(shoulder_pan=0, shoulder_lift=0, elbow_flex=-45,
                               wrist_flex=0, wrist_roll=0, gripper=50)),
        ("wrist 90",      dict(shoulder_pan=0, shoulder_lift=0, elbow_flex=0,
                               wrist_flex=90, wrist_roll=0, gripper=50)),
        ("combo",         dict(shoulder_pan=-30, shoulder_lift=30, elbow_flex=-20,
                               wrist_flex=45, wrist_roll=0, gripper=50)),
        ("combo+roll",    dict(shoulder_pan=-30, shoulder_lift=30, elbow_flex=-20,
                               wrist_flex=45, wrist_roll=60, gripper=50)),
    ]

    print(f"\n{'name':>16}  {'planar_tool':>36}  {'matrix_tool':>36}  {'err_cm':>8}  {'corr_cm':>8}")
    print("-" * 115)

    for name, cfg in configs:
        planar = solve_forward_kinematics(cfg, ignore_gripper_off_axis=True)
        corrected = solve_forward_kinematics(cfg, ignore_gripper_off_axis=False)
        matrix_pos, _ = _matrix_fk(cfg)

        p = planar['tool']
        c = corrected['tool']
        m = matrix_pos

        err_planar = np.linalg.norm(p - m) * 100
        err_corrected = np.linalg.norm(c - m) * 100

        print(f"{name:>16}  "
              f"[{p[0]:+.5f},{p[1]:+.5f},{p[2]:+.5f}]  "
              f"[{m[0]:+.5f},{m[1]:+.5f},{m[2]:+.5f}]  "
              f"{err_planar:7.3f}  {err_corrected:7.3f}")

    print("\n" + "=" * 70)
    print("TEST: IK round-trip (solve IK → planar FK → check target)")
    print("=" * 70)

    targets = [
        ("forward reach",   [0.30, 0.0, 0.10], [0, 0, -1]),
        ("forward-right",   [0.20, -0.15, 0.05], [0, 0, -1]),
        ("forward-left",    [0.20, 0.15, 0.10], [0, 0, -1]),
        ("close low",       [0.15, 0.0, 0.05], [0, 0, -1]),
        ("angled approach", [0.25, 0.0, 0.05], [-0.707, 0, -0.707]),
        ("high reach",      [0.20, 0.0, 0.25], [0, 0, -1]),
    ]

    print(f"\n{'name':>20}  {'planar_err':>12}  {'matrix_err':>12}  status")
    print("-" * 70)

    for name, pos, direction in targets:
        pos = np.array(pos)
        direction = np.array(direction)

        ik = solve_inverse_kinematics(pos, target_dir=direction)
        if ik is None:
            print(f"{name:>20}  {'---':>12}  {'---':>12}  UNREACHABLE")
            continue

        fk_planar = solve_forward_kinematics(ik, ignore_gripper_off_axis=False)
        fk_matrix, _ = _matrix_fk(ik)

        err_planar = np.linalg.norm(fk_planar['tool'] - pos) * 100
        err_matrix = np.linalg.norm(fk_matrix - pos) * 100
        status = "OK" if err_matrix < 1.0 else "MISS"

        print(f"{name:>20}  {err_planar:10.3f} cm  {err_matrix:10.3f} cm  {status}")
