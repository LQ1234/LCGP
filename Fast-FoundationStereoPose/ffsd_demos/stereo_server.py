"""
HTTPS server for FFS stereo depth estimation.

Endpoints:
  POST /inference    – accepts a full-res side-by-side stereo image (JPEG/PNG),
                       returns depth map and rectified left image as compressed npz.
  GET  /rectify_maps – returns rectification maps and calibration params
                       so the client can rectify locally.

Usage:
  conda activate ffs
  pip install flask pyopenssl
  python stereo_server.py [--port 8443] [--host 0.0.0.0]
"""

import os, sys, io, argparse, logging, time
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import cv2
from flask import Flask, request, Response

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
VALID_ITERS = 8 * 2
MAX_DISP = 192 // 2
ZFAR = 5.0
ZNEAR = 0.05
IMG_WIDTH = 640
IMG_HEIGHT = 480
PREVIEW_SCALE = 2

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

fx = P_l[0, 0]
fy = P_l[1, 1]
cx = P_l[0, 2]
cy = P_l[1, 2]

# Rectification maps at inference resolution
map_lx, map_ly = cv2.initUndistortRectifyMap(K_l, dist_l, R_l, P_l, (IMG_WIDTH, IMG_HEIGHT), cv2.CV_32FC1)
map_rx, map_ry = cv2.initUndistortRectifyMap(K_r, dist_r, R_r, P_r, (IMG_WIDTH, IMG_HEIGHT), cv2.CV_32FC1)

# Scaled maps for hi-res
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
    """Run stereo depth inference on a raw side-by-side frame."""
    raw_left  = frame[:, :CAP_WIDTH]
    raw_right = frame[:, CAP_WIDTH:]

    t_start = time.perf_counter()

    t0 = time.perf_counter()
    rect_left_hires  = cv2.remap(raw_left,  map_lx_s, map_ly_s, cv2.INTER_LINEAR)
    rect_right_hires = cv2.remap(raw_right, map_rx_s, map_ry_s, cv2.INTER_LINEAR)
    rect_left  = cv2.resize(rect_left_hires,  (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    rect_right = cv2.resize(rect_right_hires, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    t_rectify = time.perf_counter() - t0

    H, W = rect_left.shape[:2]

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

    return rect_left_hires, depth, H, W


# ===== Flask app =====
app = Flask(__name__)


@app.route('/inference', methods=['POST'])
def inference_endpoint():
    """Accept a full-res side-by-side stereo image, return depth + rectified left."""
    if 'image' not in request.files:
        return "Missing 'image' file in request", 400

    img_bytes = request.files['image'].read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return "Failed to decode image", 400

    expected_w = CAP_WIDTH * 2
    if frame.shape[1] != expected_w or frame.shape[0] != CAP_HEIGHT:
        return f"Expected image size {expected_w}x{CAP_HEIGHT}, got {frame.shape[1]}x{frame.shape[0]}", 400

    rect_left_hires, depth, H, W = run_inference(frame)

    buf = io.BytesIO()
    np.savez_compressed(buf,
                        depth=depth,
                        rect_left=rect_left_hires,
                        inference_height=np.int32(H),
                        inference_width=np.int32(W))
    buf.seek(0)
    return Response(buf.read(), mimetype='application/octet-stream')


@app.route('/rectify_maps', methods=['GET'])
def rectify_maps_endpoint():
    """Return rectification maps and calibration params for client-side rectification."""
    buf = io.BytesIO()
    np.savez_compressed(buf,
                        map_lx_s=map_lx_s,
                        map_ly_s=map_ly_s,
                        map_rx_s=map_rx_s,
                        map_ry_s=map_ry_s,
                        fx=np.float64(fx),
                        fy=np.float64(fy),
                        cx=np.float64(cx),
                        cy=np.float64(cy),
                        baseline=np.float64(baseline),
                        cap_width=np.int32(CAP_WIDTH),
                        cap_height=np.int32(CAP_HEIGHT),
                        img_width=np.int32(IMG_WIDTH),
                        img_height=np.int32(IMG_HEIGHT),
                        preview_scale=np.int32(PREVIEW_SCALE),
                        znear=np.float64(ZNEAR),
                        zfar=np.float64(ZFAR))
    buf.seek(0)
    return Response(buf.read(), mimetype='application/octet-stream')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="FFS Stereo Depth HTTPS Server")
    parser.add_argument('--port', type=int, default=8443)
    parser.add_argument('--host', default='0.0.0.0')
    args = parser.parse_args()

    logging.info(f"Starting HTTPS server on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, ssl_context='adhoc', threaded=False)
