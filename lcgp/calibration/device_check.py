"""Device check: detect and verify all hardware devices.

Checks:
  1. Stereo camera — detect available cameras, show which one is used, capture test frame
  2. Stereo server — check connection, fetch calibration params
  3. Robot arm — check serial port, connect, read joint positions
  4. Calibration files — check if camera/arm transforms exist

Usage:
    python -m lcgp.calibration.device_check [--server https://localhost:8443] [--headless]
"""

import argparse
import asyncio
import glob
import os
import time

import cv2
import numpy as np

CALIBRATION_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "calibration")


def _ok(msg: str):
    print(f"  \033[32m[OK]\033[0m {msg}")


def _warn(msg: str):
    print(f"  \033[33m[WARN]\033[0m {msg}")


def _fail(msg: str):
    print(f"  \033[31m[FAIL]\033[0m {msg}")


def _info(msg: str):
    print(f"  \033[90m[INFO]\033[0m {msg}")


def _header(msg: str):
    print(f"\n\033[1m{'─' * 50}\033[0m")
    print(f"\033[1m  {msg}\033[0m")
    print(f"\033[1m{'─' * 50}\033[0m")


# ── 1. Camera detection ──────────────────────────────────────────

def check_cameras(headless: bool) -> int | None:
    """Detect available cameras and return the best index."""
    _header("Camera Detection")

    found = []
    for idx in range(5):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            backend = cap.getBackendName()
            ret, frame = cap.read()
            if ret:
                actual_h, actual_w = frame.shape[:2]
                found.append({
                    "index": idx,
                    "default_res": f"{w}x{h}",
                    "actual_res": f"{actual_w}x{actual_h}",
                    "backend": backend,
                })
                _ok(f"Camera {idx}: {actual_w}x{actual_h} (backend: {backend})")
            else:
                _warn(f"Camera {idx}: opened but failed to read frame")
            cap.release()

    if not found:
        _fail("No cameras detected!")
        return None

    _info(f"Found {len(found)} camera(s)")

    # Try to identify the stereo camera (wide aspect ratio)
    stereo_idx = None
    for cam in found:
        w, h = cam["actual_res"].split("x")
        if int(w) >= 1280:
            stereo_idx = cam["index"]
            break

    if stereo_idx is None:
        stereo_idx = found[0]["index"]

    # Test stereo resolution
    _info(f"Testing stereo capture on camera {stereo_idx}...")
    cap = cv2.VideoCapture(stereo_idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 960)
    ret, frame = cap.read()
    if ret:
        h, w = frame.shape[:2]
        if w >= 2560:
            _ok(f"Stereo capture: {w}x{h} (side-by-side)")

            if not headless:
                # Save test image
                test_path = os.path.join(CALIBRATION_DIR, "device_check_camera.png")
                os.makedirs(CALIBRATION_DIR, exist_ok=True)
                left = frame[:, :w // 2]
                cv2.imwrite(test_path, left)
                _info(f"Saved left frame: {test_path}")
                print(f"<{test_path}>")
            else:
                test_path = os.path.join(CALIBRATION_DIR, "device_check_camera.png")
                os.makedirs(CALIBRATION_DIR, exist_ok=True)
                left = frame[:, :w // 2]
                cv2.imwrite(test_path, left)
                _info(f"Saved left frame: {test_path}")
                print(f"<{test_path}>")
        else:
            _warn(f"Camera {stereo_idx} at {w}x{h} — expected 2560x960 for stereo")
    else:
        _fail(f"Failed to capture from camera {stereo_idx} at stereo resolution")

    cap.release()
    return stereo_idx


# ── 2. Stereo server ─────────────────────────────────────────────

async def check_stereo_server(server_url: str) -> bool:
    _header("Stereo Server")

    _info(f"Connecting to {server_url}...")

    try:
        from ..stereo.client import StereoClient
        client = StereoClient(server_url)
        maps, params = client.get_rectify_maps()

        _ok(f"Connected to stereo server")
        _info(f"Capture resolution: {params['cap_width']}x{params['cap_height']}")
        _info(f"Inference resolution: {params['img_width']}x{params['img_height']}")
        _info(f"Preview scale: {params['preview_scale']}x")
        _info(f"Focal length: fx={params['fx']:.1f} fy={params['fy']:.1f}")
        _info(f"Principal point: cx={params['cx']:.1f} cy={params['cy']:.1f}")
        _info(f"Baseline: {params['baseline']:.4f} m ({params['baseline']*100:.2f} cm)")
        _info(f"Depth range: {params['znear']:.2f}m — {params['zfar']:.1f}m")
        return True

    except Exception as e:
        _fail(f"Cannot connect to stereo server: {e}")
        _info("Make sure the stereo server is running: ./start_stereo_server.sh")
        return False


# ── 3. Robot arm ──────────────────────────────────────────────────

def check_robot_arm() -> bool:
    _header("Robot Arm (SO-101)")

    from ..so101.arm import PORT, ROBOT_ID, JOINT_NAMES, ZERO_OFFSETS

    # Check serial port
    _info(f"Expected port: {PORT}")
    if os.path.exists(PORT):
        _ok(f"Serial port found: {PORT}")
    else:
        _fail(f"Serial port not found: {PORT}")
        # List available serial ports
        import glob as g
        ports = g.glob("/dev/tty.usbmodem*") + g.glob("/dev/ttyUSB*") + g.glob("/dev/ttyACM*")
        if ports:
            _info(f"Available serial ports:")
            for p in sorted(ports):
                _info(f"  {p}")
        else:
            _info("No USB serial ports detected. Is the arm plugged in?")
        return False

    # Try connecting
    _info(f"Connecting to robot (id: {ROBOT_ID})...")
    try:
        from ..so101.arm import SO101Arm
        arm = SO101Arm()
        arm.connect()

        # Read position
        raw = arm.get_position_raw()
        _ok("Connected and reading joint positions")
        _info("Current joint positions (degrees):")
        for name in JOINT_NAMES:
            val = raw.get(name, 0.0)
            _info(f"  {name:18s}: {val:+7.2f}°")

        # Read world-space position
        try:
            pos, direction, rotation, gripper = arm.get_position()
            _ok("World-space position available")
            _info(f"  Position:  [{pos[0]:+6.1f}, {pos[1]:+6.1f}, {pos[2]:+6.1f}] cm")
            _info(f"  Direction: [{direction[0]:+.3f}, {direction[1]:+.3f}, {direction[2]:+.3f}]")
            _info(f"  Rotation:  [{rotation[0]:+.3f}, {rotation[1]:+.3f}, {rotation[2]:+.3f}]")
            _info(f"  Gripper:   {gripper:.1f}")
        except Exception as e:
            _warn(f"Could not compute world-space position: {e}")
            _info("Arm calibration (arm_transform.npz) may be missing")

        # Show zero offsets
        _info("Zero offsets (applied on connect):")
        for name in JOINT_NAMES:
            offset = ZERO_OFFSETS.get(name, 0.0)
            if offset != 0.0:
                _info(f"  {name:18s}: {offset:+.1f}°")

        arm.disconnect()
        _ok("Disconnected cleanly")
        return True

    except Exception as e:
        _fail(f"Failed to connect: {e}")
        return False


# ── 4. Calibration files ─────────────────────────────────────────

def check_calibration_files():
    _header("Calibration Data")

    files = {
        "camera_transform.npz": "Camera-to-world transform",
        "arm_transform.npz": "Arm kinematics-to-world transform",
        "calibration.json": "Calibration data collection",
        "detected_points.npz": "Detected ball positions",
        "stereo_calib.yaml": None,  # in FFS directory
    }

    calib_dir = CALIBRATION_DIR
    ffs_calib = os.path.join(
        os.path.dirname(__file__), "..", "..", "Fast-FoundationStereoPose",
        "calibration", "stereo_calib.yaml"
    )

    for fname, desc in files.items():
        if fname == "stereo_calib.yaml":
            path = ffs_calib
            desc = "Stereo camera calibration (FFS)"
        else:
            path = os.path.join(calib_dir, fname)

        if os.path.isfile(path):
            size = os.path.getsize(path)
            mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))
            _ok(f"{fname} ({_human_size(size)}, {mtime})")

            # Print some details for transform files
            if fname == "camera_transform.npz":
                try:
                    data = np.load(path)
                    R, t = data['R'], data['t']
                    _info(f"  Translation: [{t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}] cm")
                    valid = data.get('valid_names', [])
                    if len(valid) > 0:
                        _info(f"  Calibration points: {', '.join(valid)}")
                except Exception:
                    pass

            elif fname == "arm_transform.npz":
                try:
                    data = np.load(path, allow_pickle=True)
                    t = data['t']
                    ttype = str(data.get('transform_type', 'unknown'))
                    inlier_mask = data.get('inlier_mask', None)
                    _info(f"  Type: {ttype}")
                    _info(f"  Translation: [{t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}] cm")
                    if inlier_mask is not None:
                        n_in = inlier_mask.sum()
                        n_tot = len(inlier_mask)
                        _info(f"  Inliers: {n_in}/{n_tot} ({n_in/n_tot*100:.0f}%)")
                    if 'zero_offsets_deg' in data:
                        offsets = data['zero_offsets_deg']
                        names = data.get('zero_offset_names', [])
                        _info(f"  Joint zero offsets: {', '.join(f'{n}={v:+.2f}°' for n, v in zip(names, offsets))}")
                except Exception:
                    pass

            elif fname == "calibration.json":
                try:
                    import json
                    with open(path) as f:
                        samples = json.load(f)
                    _info(f"  Samples: {len(samples)}")
                    # Count images
                    img_count = sum(1 for s in samples if os.path.isfile(
                        os.path.join(calib_dir, s.get('left_image', ''))))
                    _info(f"  Images present: {img_count}/{len(samples)}")
                except Exception:
                    pass

        else:
            if desc:
                _warn(f"{fname} — {desc} (not found)")


def _human_size(size: int) -> str:
    for unit in ["B", "KB", "MB"]:
        if size < 1024:
            return f"{size:.0f}{unit}"
        size /= 1024
    return f"{size:.1f}GB"


# ── 5. Environment ───────────────────────────────────────────────

def check_environment():
    _header("Environment")

    import sys
    _info(f"Python: {sys.version.split()[0]}")
    _info(f"Working directory: {os.getcwd()}")

    # Check conda env
    conda_env = os.environ.get("CONDA_DEFAULT_ENV", "unknown")
    if conda_env == "ffs":
        _ok(f"Conda environment: {conda_env}")
    else:
        _warn(f"Conda environment: {conda_env} (expected: ffs)")

    # Check key packages
    packages = ["torch", "cv2", "numpy", "open3d", "aiohttp", "fastapi"]
    for pkg in packages:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "?")
            _ok(f"{pkg} {ver}")
        except ImportError:
            _fail(f"{pkg} — not installed")

    # Check for GPU
    try:
        import torch
        if torch.cuda.is_available():
            _ok(f"CUDA available: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            _ok("MPS (Apple Silicon GPU) available")
        else:
            _warn("No GPU detected (CPU only)")
    except ImportError:
        pass

    # Check API keys
    for key_name in ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"]:
        val = os.environ.get(key_name, "")
        if val:
            masked = val[:8] + "..." + val[-4:]
            _ok(f"{key_name}: {masked}")
        else:
            _warn(f"{key_name}: not set")


# ── Main ──────────────────────────────────────────────────────────

async def main():
    parser = argparse.ArgumentParser(description="Device check — detect and verify all hardware")
    parser.add_argument('--server', default='https://localhost:8443',
                        help='Stereo server URL')
    parser.add_argument('--headless', action='store_true',
                        help='Run without GUI windows')
    args = parser.parse_args()

    print("\n\033[1;36m╔══════════════════════════════════════════════════╗\033[0m")
    print("\033[1;36m║          LCGP Device Check                       ║\033[0m")
    print("\033[1;36m╚══════════════════════════════════════════════════╝\033[0m")

    results = {}

    # 1. Environment
    check_environment()

    # 2. Camera
    cam_idx = check_cameras(args.headless)
    results["camera"] = cam_idx is not None

    # 3. Stereo server
    results["stereo_server"] = await check_stereo_server(args.server)

    # 4. Robot arm
    results["robot_arm"] = check_robot_arm()

    # 5. Calibration files
    check_calibration_files()

    # ── Summary ───────────────────────────────────────────────────
    _header("Summary")
    all_ok = True
    for name, ok in results.items():
        label = name.replace("_", " ").title()
        if ok:
            _ok(label)
        else:
            _fail(label)
            all_ok = False

    if all_ok:
        print(f"\n  \033[32;1mAll devices detected and working!\033[0m\n")
    else:
        print(f"\n  \033[33;1mSome devices need attention (see above).\033[0m\n")


if __name__ == "__main__":
    asyncio.run(main())
