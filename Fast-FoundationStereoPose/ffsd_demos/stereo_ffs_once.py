"""
Interactive single-shot FFS depth estimation.

Shows live stereo camera feeds. Press SPACE to capture and run inference,
then view the 3D point cloud. After closing the viewer, press SPACE again
for another shot or Q to quit.

Usage:
  conda activate ffs
  python stereo_ffs_once.py
"""

import os, sys
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')  # must be set before torch import
import time, logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import cv2
import open3d as o3d

# Add FFS path
FFS_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(FFS_DIR)
from core.utils.utils import InputPadder

logging.basicConfig(level=logging.INFO, format='%(message)s')

# ===== Device selection =====
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
    # ConvTranspose3D is not supported on MPS — call F.conv_transpose3d with CPU tensors directly
    _orig_ct3d = nn.ConvTranspose3d.forward
    def _ct3d_cpu_fallback(self, x):
        if x.device.type == 'mps':
            return F.conv_transpose3d(
                x.cpu(), self.weight.cpu(),
                self.bias.cpu() if self.bias is not None else None,
                self.stride, self.padding, self.output_padding, self.groups, self.dilation
            ).to('mps')
        return _orig_ct3d(self, x)
    nn.ConvTranspose3d.forward = _ct3d_cpu_fallback
else:
    device = torch.device('cpu')
logging.info(f"Using device: {device}")

# ===== Parameters =====
MODEL_DIR = os.path.join(FFS_DIR, "weights/23-36-37/model_best_bp2_serialize.pth")
CALIB_FILE = os.path.join(FFS_DIR, "calibration", "stereo_calib.yaml")
VALID_ITERS = 8
MAX_DISP = 192
ZFAR = 5.0
ZNEAR = 0.05
IMG_WIDTH = 640    # calibration / inference resolution (per eye)
IMG_HEIGHT = 480
PREVIEW_SCALE = 2  # capture at 2x for a sharper preview (1280x960); inference stays at 640x480

# ===== 1. Load calibration parameters =====
logging.info("Loading calibration parameters...")
with open(CALIB_FILE, 'r') as f:
    calib = yaml.safe_load(f)

K_l = np.array(calib['K_l'], dtype=np.float64)
K_r = np.array(calib['K_r'], dtype=np.float64)
dist_l = np.array(calib['dist_l'], dtype=np.float64)
dist_r = np.array(calib['dist_r'], dtype=np.float64)
R_l = np.array(calib['R_l'], dtype=np.float64)
R_r = np.array(calib['R_r'], dtype=np.float64)
P_l = np.array(calib['P_l'], dtype=np.float64)
P_r = np.array(calib['P_r'], dtype=np.float64)
baseline = float(calib['baseline'])

# Intrinsics at inference resolution (used for depth → 3D)
fx = P_l[0, 0]
fy = P_l[1, 1]
cx = P_l[0, 2]
cy = P_l[1, 2]

# Rectification maps at inference resolution (used to downscale for model input)
map_lx, map_ly = cv2.initUndistortRectifyMap(K_l, dist_l, R_l, P_l, (IMG_WIDTH, IMG_HEIGHT), cv2.CV_32FC1)
map_rx, map_ry = cv2.initUndistortRectifyMap(K_r, dist_r, R_r, P_r, (IMG_WIDTH, IMG_HEIGHT), cv2.CV_32FC1)

# Scaled calibration params and rectification maps for hi-res preview
S = PREVIEW_SCALE
CAP_WIDTH  = IMG_WIDTH  * S
CAP_HEIGHT = IMG_HEIGHT * S

def scale_camera_matrix(M):
    Ms = M.copy()
    Ms[:2, :] = M[:2, :] * S
    return Ms

K_l_s = scale_camera_matrix(K_l)
K_r_s = scale_camera_matrix(K_r)
P_l_s = scale_camera_matrix(P_l)
P_r_s = scale_camera_matrix(P_r)
# R and dist are dimensionless — unchanged

map_lx_s, map_ly_s = cv2.initUndistortRectifyMap(K_l_s, dist_l, R_l, P_l_s, (CAP_WIDTH, CAP_HEIGHT), cv2.CV_32FC1)
map_rx_s, map_ry_s = cv2.initUndistortRectifyMap(K_r_s, dist_r, R_r, P_r_s, (CAP_WIDTH, CAP_HEIGHT), cv2.CV_32FC1)

# ===== 2. Load and warm up model =====
logging.info("Loading FFS model...")
torch.autograd.set_grad_enabled(False)

with open(os.path.join(os.path.dirname(MODEL_DIR), "cfg.yaml"), 'r') as f:
    cfg = yaml.safe_load(f)
cfg['valid_iters'] = VALID_ITERS
cfg['max_disp'] = MAX_DISP

torch.set_num_threads(os.cpu_count())
torch.set_float32_matmul_precision('high')

model = torch.load(MODEL_DIR, map_location='cpu', weights_only=False)
model.args.valid_iters = VALID_ITERS
model.args.max_disp = MAX_DISP
model.to(device).eval()
logging.info("FFS model loaded")

logging.info("Warming up model...")
dummy = torch.randn(1, 3, IMG_HEIGHT, IMG_WIDTH).to(device).float()
padder = InputPadder(dummy.shape, divis_by=32, force_square=False)
d0, d1 = padder.pad(dummy, dummy)
_ = model.forward(d0, d1, iters=VALID_ITERS, test_mode=True, optimize_build_volume='pytorch1')
del dummy, d0, d1
logging.info("Warm-up complete")


def run_inference(frame):
    raw_left  = frame[:, :CAP_WIDTH]
    raw_right = frame[:, CAP_WIDTH:]

    t_start = time.perf_counter()

    t0 = time.perf_counter()
    # Rectify at hi-res for the color texture used in the point cloud
    rect_left_hires  = cv2.remap(raw_left,  map_lx_s, map_ly_s, cv2.INTER_LINEAR)
    rect_right_hires = cv2.remap(raw_right, map_rx_s, map_ry_s, cv2.INTER_LINEAR)
    # Downscale to inference resolution
    rect_left  = cv2.resize(rect_left_hires,  (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    rect_right = cv2.resize(rect_right_hires, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    t_rectify = time.perf_counter() - t0

    H, W = rect_left.shape[:2]  # 480 x 640 — inference resolution

    t0 = time.perf_counter()
    img0 = torch.as_tensor(rect_left[:, :, ::-1].copy()).to(device).float()[None].permute(0, 3, 1, 2)
    img1 = torch.as_tensor(rect_right[:, :, ::-1].copy()).to(device).float()[None].permute(0, 3, 1, 2)
    padder = InputPadder(img0.shape, divis_by=32, force_square=False)
    img0_p, img1_p = padder.pad(img0, img1)
    t_preprocess = time.perf_counter() - t0

    t0 = time.perf_counter()
    disp = model.forward(img0_p, img1_p, iters=VALID_ITERS, test_mode=True, optimize_build_volume='pytorch1')
    disp = padder.unpad(disp.float())
    disp = disp.data.cpu().numpy().reshape(H, W).clip(0, None)
    t_inference = time.perf_counter() - t0

    t0 = time.perf_counter()
    xx = np.arange(W)[None, :].repeat(H, axis=0)
    disp[xx - disp < 0] = np.inf
    depth = fx * baseline / disp
    depth[(depth < ZNEAR) | (depth > ZFAR) | ~np.isfinite(depth)] = 0
    grad_x = np.abs(cv2.Sobel(depth, cv2.CV_64F, 1, 0, ksize=3))
    grad_y = np.abs(cv2.Sobel(depth, cv2.CV_64F, 0, 1, ksize=3))
    depth[(grad_x > 0.5) | (grad_y > 0.5)] = 0
    t_depth = time.perf_counter() - t0

    t_total = time.perf_counter() - t_start

    logging.info("")
    logging.info("=== Timing breakdown ===")
    logging.info(f"  Rectify:       {t_rectify*1000:7.1f} ms")
    logging.info(f"  Preprocess:    {t_preprocess*1000:7.1f} ms")
    logging.info(f"  FFS inference: {t_inference*1000:7.1f} ms")
    logging.info(f"  Depth map:     {t_depth*1000:7.1f} ms")
    logging.info(f"  Total:         {t_total*1000:7.1f} ms  ({1/t_total:.2f} FPS)")
    logging.info(f"  Valid points:  {(depth > 0).sum()} / {H*W}")
    logging.info("")

    ts = time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(os.path.join(FFS_DIR, f"rect_left_{ts}.png"),  rect_left_hires)
    cv2.imwrite(os.path.join(FFS_DIR, f"rect_right_{ts}.png"), rect_right_hires)
    logging.info(f"Saved rect_left_{ts}.png and rect_right_{ts}.png")

    return rect_left_hires, depth, H, W


def show_point_cloud(rect_left, depth, H, W):
    z_flat = depth.reshape(-1)
    valid_mask = z_flat > 0
    z = z_flat[valid_mask]

    u_grid, v_grid = np.meshgrid(np.arange(W), np.arange(H))
    u = u_grid.reshape(-1).astype(np.float32)[valid_mask]
    v = v_grid.reshape(-1).astype(np.float32)[valid_mask]

    x3d = -(u - cx) * z / fx   # negated: camera mounted upside-down, x is mirrored
    y3d = -(v - cy) * z / fy   # negated: camera mounted upside-down, y is mirrored
    points = np.stack([x3d, y3d, z], axis=-1)
    # Sample colors from hi-res rectified image (scale pixel coords by PREVIEW_SCALE)
    u_hi = (u * PREVIEW_SCALE).astype(int).clip(0, CAP_WIDTH - 1)
    v_hi = (v * PREVIEW_SCALE).astype(int).clip(0, CAP_HEIGHT - 1)
    colors = rect_left[v_hi, u_hi, ::-1].astype(np.float64) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors)
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)

    logging.info("Showing point cloud — close the window to continue")
    o3d.visualization.draw_geometries(
        [pcd, coord_frame],
        window_name="FFS Point Cloud",
        width=1280, height=720,
        zoom=0.5,
        front=[0, 0, -1],   # looking in +Z = same direction as camera
        lookat=[0, 0, 1],
        up=[0, -1, 0],      # Y down matches image convention
    )


depth_mask = None  # updated after each inference (inference res 480x640, uint8)

def draw_depth_zone(left_rect):
    """Overlay valid-depth region on the hi-res rectified left image (in-place)."""
    if depth_mask is None:
        return
    mask_hires = cv2.resize(depth_mask, (CAP_WIDTH, CAP_HEIGHT), interpolation=cv2.INTER_NEAREST)
    green = np.zeros_like(left_rect)
    green[:, :, 1] = mask_hires
    cv2.addWeighted(left_rect, 1.0, green, 0.35, 0, left_rect)
    contours, _ = cv2.findContours(mask_hires, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(left_rect, contours, -1, (0, 220, 0), 2)
    cv2.putText(left_rect, "valid depth (last shot)", (6, CAP_HEIGHT - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)

# ===== 4. Main loop =====
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH * 2)   # side-by-side: both eyes
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
assert cap.isOpened(), "Failed to open camera"

logging.info("Camera ready — SPACE to capture, Q to quit")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        raw_left  = frame[:, :CAP_WIDTH]
        raw_right = frame[:, CAP_WIDTH:]
        rect_left_preview  = cv2.remap(raw_left,  map_lx_s, map_ly_s, cv2.INTER_LINEAR)
        rect_right_preview = cv2.remap(raw_right, map_rx_s, map_ry_s, cv2.INTER_LINEAR)

        draw_depth_zone(rect_left_preview)
        preview = np.hstack([rect_left_preview, rect_right_preview])
        cv2.putText(preview, "LEFT (rectified)",  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(preview, "RIGHT (rectified)", (CAP_WIDTH + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(preview, "SPACE: capture  Q: quit", (CAP_WIDTH + 10, CAP_HEIGHT - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("Stereo Camera", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            cv2.destroyAllWindows()
            rect_left, depth, H, W = run_inference(frame)
            depth_mask = (depth > 0).astype(np.uint8) * 255
            show_point_cloud(rect_left, depth, H, W)
            logging.info("SPACE to capture again, Q to quit")
finally:
    cap.release()
    cv2.destroyAllWindows()
    logging.info("Exited")
