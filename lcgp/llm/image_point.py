"""
Standalone LLM image point finder.

Two methods available:
  - "correction" (default): GPT-5.4 none reasoning, high detail, multi-round correction
  - "tool": GPT-5.4 medium reasoning, original detail, unlimited crop tool calls

Usage:
    from llm_image_point import find_point, find_point_tool

    # Correction approach (default):
    x, y = await find_point("img.png", "find the center of the red block")

    # Tool-calling approach:
    x, y = await find_point_tool("img.png", "find the center of the red block")

    # Multiple concurrent requests:
    import asyncio
    results = await asyncio.gather(
        find_point("img.png", "center of red block"),
        find_point_tool("img.png", "top of blue cylinder"),
    )
"""

import asyncio
import base64
import hashlib
import io
import json
import os
import re
import sys
import threading

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import aiohttp
from PIL import Image

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

# Model used for vision point detection.
# Override with LCGP_VISION_MODEL env var.
MODEL = os.environ.get("LCGP_VISION_MODEL", "gpt-5.4")
# Whether the model supports the `temperature` parameter (gpt-5.4 does, gpt-5.5 doesn't)
SUPPORTS_TEMPERATURE = not MODEL.startswith("gpt-5.5")

MAX_DIM = 720
_mpl_lock = threading.Lock()

# ── Result cache (keyed on image content hash + prompt) ──────────
_CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "llm_cache")


def _cache_key(image_path: str, prompt: str, method: str) -> str:
    with open(image_path, "rb") as f:
        img_hash = hashlib.sha256(f.read()).hexdigest()[:16]
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    return f"{method}_{img_hash}_{prompt_hash}"


def _cache_get(image_path: str, prompt: str, method: str):
    key = _cache_key(image_path, prompt, method)
    path = os.path.join(_CACHE_DIR, f"{key}.json")
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        return tuple(data["result"])
    return None


def _cache_put(image_path: str, prompt: str, method: str, result: tuple):
    os.makedirs(_CACHE_DIR, exist_ok=True)
    key = _cache_key(image_path, prompt, method)
    path = os.path.join(_CACHE_DIR, f"{key}.json")
    with open(path, "w") as f:
        json.dump({"prompt": prompt, "result": list(result)}, f)


# ============================================================
# Image rendering helpers
# ============================================================

def _render_image(img_array, img_w, img_h, x_min=0, x_max=None, y_min=0, y_max=None, point=None):
    """Render image region with matplotlib grid + axes. Returns base64 PNG."""
    if x_max is None:
        x_max = img_w
    if y_max is None:
        y_max = img_h

    crop_box = (
        max(0, int(x_min)), max(0, int(y_min)),
        min(img_w, int(x_max)), min(img_h, int(y_max)),
    )
    cropped = img_array[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]

    region_w = crop_box[2] - crop_box[0]
    region_h = crop_box[3] - crop_box[1]
    aspect = region_w / max(region_h, 1)
    fig_w = 5.3
    fig_h = max(2.5, min(5.3, fig_w / aspect))

    with _mpl_lock:
        fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=100)
        ax.imshow(cropped, extent=[crop_box[0], crop_box[2], crop_box[3], crop_box[1]], aspect="equal")
        x_ticks = np.linspace(crop_box[0], crop_box[2], 7)
        y_ticks = np.linspace(crop_box[1], crop_box[3], 7)
        ax.set_xticks(x_ticks)
        ax.set_yticks(y_ticks)
        ax.set_xticklabels([f"{int(v)}" for v in x_ticks], fontsize=8)
        ax.set_yticklabels([f"{int(v)}" for v in y_ticks], fontsize=8)
        ax.grid(True, color="white", alpha=0.4, linewidth=0.5)
        ax.set_xlabel("x (pixels)", fontsize=9)
        ax.set_ylabel("y (pixels)", fontsize=9)
        ax.set_xlim(crop_box[0], crop_box[2])
        ax.set_ylim(crop_box[3], crop_box[1])
        ax.set_title(f"x=[{crop_box[0]}, {crop_box[2]}], y=[{crop_box[1]}, {crop_box[3]}]", fontsize=10)
        if point is not None:
            px, py = point
            ax.plot(px, py, marker='+', color='red', markersize=14, markeredgewidth=2.5)
            ax.plot(px, py, 'o', color='red', markersize=6)
            ax.annotate(f'({int(px)}, {int(py)})', (px, py), textcoords="offset points",
                        xytext=(10, -12), fontsize=8, color='red', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7, ec='red', lw=0.5))
        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
        plt.close(fig)

    buf.seek(0)
    rendered = Image.open(buf)
    rendered.load()
    if rendered.width > MAX_DIM or rendered.height > MAX_DIM:
        rendered.thumbnail((MAX_DIM, MAX_DIM), Image.LANCZOS)
    out = io.BytesIO()
    rendered.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


def _render_correction_views(img_array, img_w, img_h, guess_x, guess_y):
    """Render 3 views centered on guess: full, 200x200, 50x50. Axes offset so (0,0)=guess."""
    views = []
    zooms = [
        ("Full image", img_w, img_h),
        ("200\u00d7200 px crop", 200, 200),
        ("50\u00d750 px crop", 50, 50),
    ]
    for label, win_w, win_h in zooms:
        x_min = max(0, guess_x - win_w / 2)
        x_max = min(img_w, guess_x + win_w / 2)
        y_min = max(0, guess_y - win_h / 2)
        y_max = min(img_h, guess_y + win_h / 2)

        crop_box = (int(x_min), int(y_min), int(x_max), int(y_max))
        cropped = img_array[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]

        with _mpl_lock:
            region_w = crop_box[2] - crop_box[0]
            region_h = crop_box[3] - crop_box[1]
            aspect = region_w / max(region_h, 1)
            fig_w = 5.3
            fig_h = max(2.5, min(5.3, fig_w / aspect))
            fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=100)

            ox_min = crop_box[0] - guess_x
            ox_max = crop_box[2] - guess_x
            oy_min = crop_box[1] - guess_y
            oy_max = crop_box[3] - guess_y
            ax.imshow(cropped, extent=[ox_min, ox_max, oy_max, oy_min], aspect="equal")

            x_ticks = np.linspace(ox_min, ox_max, 7)
            y_ticks = np.linspace(oy_min, oy_max, 7)
            ax.set_xticks(x_ticks)
            ax.set_yticks(y_ticks)
            ax.set_xticklabels([f"{int(v)}" for v in x_ticks], fontsize=12)
            ax.set_yticklabels([f"{int(v)}" for v in y_ticks], fontsize=12)
            ax.grid(True, color="white", alpha=0.4, linewidth=0.5)
            ax.set_xlabel("dx (pixels)", fontsize=13.5)
            ax.set_ylabel("dy (pixels)", fontsize=13.5)
            ax.set_xlim(ox_min, ox_max)
            ax.set_ylim(oy_max, oy_min)
            ax.set_title(f"{label} \u2014 crosshair at (0, 0)", fontsize=15)
            ax.axhline(0, color='red', linewidth=1, alpha=0.6)
            ax.axvline(0, color='red', linewidth=1, alpha=0.6)
            ax.plot(0, 0, marker='+', color='red', markersize=16, markeredgewidth=2.5)
            ax.plot(0, 0, 'o', color='red', markersize=6)

            plt.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
            plt.close(fig)

        buf.seek(0)
        rendered = Image.open(buf)
        rendered.load()
        if rendered.width > MAX_DIM or rendered.height > MAX_DIM:
            rendered.thumbnail((MAX_DIM, MAX_DIM), Image.LANCZOS)
        out = io.BytesIO()
        rendered.save(out, format="PNG")
        views.append((label, base64.b64encode(out.getvalue()).decode()))
    return views


def _make_image(b64, detail="high"):
    img = {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}
    if detail:
        img["detail"] = detail
    return img


def _extract_text(resp_data):
    text = ""
    for item in resp_data.get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") == "output_text":
                    text += c.get("text", "")
    return text


def _parse_coordinates(text, img_w, img_h):
    """Extract pixel (x, y) coordinates from model response."""
    coords = []
    patterns = [
        r'\((\d+\.?\d*)\s*,\s*(\d+\.?\d*)\)',
        r'\[(\d+\.?\d*)\s*,\s*(\d+\.?\d*)\]',
        r'x\s*[:=]\s*(\d+\.?\d*).*?y\s*[:=]\s*(\d+\.?\d*)',
    ]
    for pat in patterns:
        matches = re.findall(pat, text, re.IGNORECASE)
        if matches:
            for m in matches:
                x, y = float(m[0]), float(m[1])
                if x <= 1.0 and y <= 1.0:
                    x, y = x * img_w, y * img_h
                if 0 <= x <= img_w and 0 <= y <= img_h:
                    coords.append((round(x), round(y)))
            break
    return coords


# ============================================================
# Shared API helper
# ============================================================

async def _call_api(session, payload, debug=False, max_retries: int = 5):
    """POST to OpenAI Responses API with retries on transient errors.

    Retries on:
      - 5xx HTTP errors (502/503/504 are common during high concurrency)
      - 429 rate-limit errors
      - Network/timeout errors
      - HTML responses (CDN errors that return 200 with HTML)
    """
    last_err = None
    for attempt in range(max_retries):
        try:
            async with session.post(
                "https://api.openai.com/v1/responses",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
                json=payload,
                timeout=aiohttp.ClientTimeout(total=180),
            ) as resp:
                status = resp.status
                content_type = resp.headers.get("Content-Type", "")
                text = await resp.text()

                # Retry on 5xx, 429, or non-JSON responses (CDN error pages)
                retryable = (
                    status >= 500
                    or status == 429
                    or (status == 200 and "json" not in content_type.lower())
                )
                if retryable and attempt < max_retries - 1:
                    delay = min(2 ** attempt, 30)
                    print(f"  [API] {status} ({content_type[:40]}), retrying in {delay}s "
                          f"(attempt {attempt + 1}/{max_retries})")
                    await asyncio.sleep(delay)
                    continue

                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    data = {"error": {"message": f"Non-JSON response (status {status}): {text[:200]}"}}

                if debug:
                    usage = data.get("usage", {})
                    print(f"  [API] input_tokens={usage.get('input_tokens', '?')} output_tokens={usage.get('output_tokens', '?')}")
                return status, data

        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            last_err = e
            if attempt < max_retries - 1:
                delay = min(2 ** attempt, 30)
                print(f"  [API] {type(e).__name__}: {e}, retrying in {delay}s "
                      f"(attempt {attempt + 1}/{max_retries})")
                await asyncio.sleep(delay)
                continue
            raise

    raise last_err if last_err else RuntimeError("API call failed after retries")


# ============================================================
# Method 1: Correction approach (GPT-5.4 none, high detail)
# ============================================================

async def find_point(image_path: str, prompt: str, debug: bool = False,
                     session: aiohttp.ClientSession | None = None,
                     reference_image_path: str | None = None,
                     no_cache: bool = False) -> tuple[int, int]:
    """Find a point using multi-round correction (GPT-5.4 none reasoning, high detail).

    Args:
        image_path: Path to the image file.
        prompt: Description of the point to find.
        debug: If True, print model output for each round.
        session: Optional aiohttp session to reuse.
        reference_image_path: Optional path to a reference image shown alongside.
        no_cache: If True, skip cache lookup (still writes new result to cache).

    Returns:
        (x, y) pixel coordinates as integers.
    """
    if not no_cache:
        cached = _cache_get(image_path, prompt, "correction")
        if cached is not None:
            if debug:
                print(f"[Correction] Cache hit: {cached}")
            return cached

    img = Image.open(image_path)
    img.load()
    img_array = np.array(img)
    img_w, img_h = img.size

    loop = asyncio.get_event_loop()
    initial_b64 = await loop.run_in_executor(None, _render_image, img_array, img_w, img_h)

    ref_b64 = None
    if reference_image_path:
        ref_img = Image.open(reference_image_path)
        ref_img.load()
        if ref_img.width > MAX_DIM or ref_img.height > MAX_DIM:
            ref_img.thumbnail((MAX_DIM, MAX_DIM), Image.LANCZOS)
        buf = io.BytesIO()
        ref_img.save(buf, format="PNG")
        ref_b64 = base64.b64encode(buf.getvalue()).decode()

    if debug:
        print(f"[Correction Round 1] Sending full image ({img_w}x{img_h}) with prompt: {prompt!r}")

    ref_note = ""
    if ref_b64:
        ref_note = " A reference image is provided showing what the target looks like."

    sys_prompt = (
        "You are a vision assistant. The user will ask you to find a location in an image. "
        f"The image is plotted with matplotlib showing pixel coordinates on the axes and grid lines. "
        f"The full image is {img_w}x{img_h} pixels.{ref_note} "
        "Follow the user's prompt with the utmost accuracy \u2014 identify the precise pixel location described. "
        "Respond with JSON only, explanation MUST come first: "
        '{"explanation": "<one sentence>", "x": <int>, "y": <int>}'
    )
    user_content = [
        {"type": "input_text", "text": prompt},
        _make_image(initial_b64),
    ]
    if ref_b64:
        user_content.insert(0, {"type": "input_text", "text": "Reference image of the target:"})
        user_content.insert(1, _make_image(ref_b64))
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]

    owns_session = session is None
    if owns_session:
        session = aiohttp.ClientSession()

    try:
        payload = {"model": MODEL, "input": messages}
        if SUPPORTS_TEMPERATURE:
            payload["temperature"] = 0
        status, data = await _call_api(session, payload, debug=debug)
        if status != 200:
            err = data.get("error", {})
            raise RuntimeError(f"API error: {err.get('message', str(data)) if isinstance(err, dict) else str(data)}")

        text = _extract_text(data)
        if debug:
            print(f"  Response: {text}")

        try:
            parsed = json.loads(text.strip().strip("`").removeprefix("json").strip())
            guess_x, guess_y = float(parsed["x"]), float(parsed["y"])
        except (json.JSONDecodeError, KeyError, TypeError):
            coords = re.findall(r'\(?\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)?', text)
            if not coords:
                raise ValueError(f"Could not parse coordinates from model response: {text}")
            guess_x, guess_y = float(coords[-1][0]), float(coords[-1][1])

        if debug:
            print(f"  Initial guess: ({int(guess_x)}, {int(guess_y)})")

        # Correction rounds
        correction_prompt = (
            "You are a vision assistant refining a location estimate. "
            "The images below show three views (full image, 200\u00d7200 px crop, 50\u00d750 px crop) "
            "all centered on a red crosshair marking the current guess. "
            "The axes show pixel offsets from the crosshair: (0, 0) = the red crosshair. "
            "Examine all three views carefully. Ensure the user's prompt is followed with the utmost accuracy \u2014 "
            "the target must be precisely at the described location, not merely nearby. "
            "Only report 'correct' if the crosshair is within 2 pixels of the exact target; "
            "any error greater than 2 pixels MUST be corrected with a dx/dy adjustment. "
            "Respond with JSON only, explanation MUST come first:\n"
            '  If correct (within 2px): {"explanation": "<one sentence>", "status": "correct"}\n'
            '  If adjustment needed (>2px off): {"explanation": "<one sentence>", "dx": <int>, "dy": <int>}\n'
            "dx/dy are pixel offsets to ADD to the current position. Positive dx = right, positive dy = down."
        )

        for round_num in range(2, 4):
            if debug:
                print(f"\n[Correction Round {round_num}] Current guess: ({int(guess_x)}, {int(guess_y)})")

            views = await loop.run_in_executor(
                None, _render_correction_views, img_array, img_w, img_h, guess_x, guess_y
            )

            corr_user_content = [
                {"type": "input_text", "text": f'Request: "{prompt}"\n\nIs the red crosshair at the correct location for the request above? If not, provide the dx/dy adjustment needed.'},
            ]
            if ref_b64:
                corr_user_content.append({"type": "input_text", "text": "Reference image of the target:"})
                corr_user_content.append(_make_image(ref_b64))
            corr_user_content.extend([
                _make_image(views[0][1]),
                _make_image(views[1][1]),
                _make_image(views[2][1]),
            ])
            corr_messages = [
                {"role": "system", "content": correction_prompt},
                {"role": "user", "content": corr_user_content},
            ]

            payload = {"model": MODEL, "input": corr_messages}
            if SUPPORTS_TEMPERATURE:
                payload["temperature"] = 0
            status, data = await _call_api(session, payload, debug=debug)
            if status != 200:
                if debug:
                    print(f"  API error, stopping corrections")
                break

            corr_text = _extract_text(data)
            if debug:
                print(f"  Response: {corr_text}")

            try:
                parsed = json.loads(corr_text.strip().strip("`").removeprefix("json").strip())
            except (json.JSONDecodeError, TypeError):
                parsed = {}

            if parsed.get("status") == "correct":
                if debug:
                    print(f"  Model confirmed position is correct.")
                break

            dx = parsed.get("dx")
            dy = parsed.get("dy")
            if dx is not None and dy is not None:
                guess_x = max(0, min(img_w, guess_x + float(dx)))
                guess_y = max(0, min(img_h, guess_y + float(dy)))
                if debug:
                    print(f"  Adjusted by (dx={dx}, dy={dy}) \u2192 ({int(guess_x)}, {int(guess_y)})")
            else:
                offset_match = re.findall(r'"dx"\s*:\s*(-?\d+\.?\d*)\s*,\s*"dy"\s*:\s*(-?\d+\.?\d*)', corr_text)
                if offset_match:
                    dx_val, dy_val = float(offset_match[-1][0]), float(offset_match[-1][1])
                    guess_x = max(0, min(img_w, guess_x + dx_val))
                    guess_y = max(0, min(img_h, guess_y + dy_val))
                    if debug:
                        print(f"  Adjusted by (dx={dx_val}, dy={dy_val}) \u2192 ({int(guess_x)}, {int(guess_y)})")
                else:
                    if debug:
                        print(f"  Could not parse correction, stopping.")
                    break

        final_x, final_y = int(guess_x), int(guess_y)
        if debug:
            print(f"\n[Correction Result] ({final_x}, {final_y})")
        result = (final_x, final_y)
        _cache_put(image_path, prompt, "correction", result)
        return result

    finally:
        if owns_session:
            await session.close()


# ============================================================
# Method 2: Tool-calling approach (GPT-5.4 medium, original detail)
# ============================================================

CROP_TOOL_DEF = {
    "type": "function",
    "name": "crop",
    "description": (
        "Crop and zoom into a region of the image to see it more clearly. "
        "Provide pixel coordinates for the bounding box. "
        "Optionally, provide point_x and point_y to plot a marker at that pixel location on the cropped image."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "x_min": {"type": "number", "description": "Left edge in pixels"},
            "y_min": {"type": "number", "description": "Top edge in pixels"},
            "x_max": {"type": "number", "description": "Right edge in pixels"},
            "y_max": {"type": "number", "description": "Bottom edge in pixels"},
            "point_x": {"type": "number", "description": "Optional: x pixel coordinate to plot a marker"},
            "point_y": {"type": "number", "description": "Optional: y pixel coordinate to plot a marker"},
        },
        "required": ["x_min", "y_min", "x_max", "y_max"],
    },
}


MAX_CROPS = 5


def _get_tool_system_prompt(img_w, img_h):
    return (
        "You are a vision assistant. The user will ask you to find a location in the image. "
        "The image is plotted with matplotlib showing pixel coordinates on the axes and grid lines. "
        f"The full image is {img_w}x{img_h} pixels. "
        f"You have a `crop` tool that you can use up to {MAX_CROPS} times to zoom into regions for more precision. "
        "When calling crop, you can include point_x and point_y to plot a red marker "
        "at those pixel coordinates on the cropped image.\n\n"
        "Follow this workflow:\n"
        "1. Look at the full image and identify the approximate region of interest.\n"
        "2. Use crop to zoom into that region.\n"
        "3. From the zoomed view, estimate the target pixel coordinates.\n"
        "4. Use crop again on a tight region around your estimate, passing point_x and point_y "
        "with your proposed coordinates. This will plot a red marker so you can visually verify "
        "whether the marker is at the correct location.\n"
        "5. If the marker is correct, report the coordinates. If not, adjust and crop again.\n\n"
        "When you are done, respond with your final answer as plain text containing "
        "the pixel coordinates in the format (x, y) where x is the horizontal pixel "
        "and y is the vertical pixel. Top-left is (0, 0). "
        "You MUST include the final coordinates in (x, y) format in your response text."
    )


async def find_point_tool(image_path: str, prompt: str, debug: bool = False,
                          session: aiohttp.ClientSession | None = None,
                          max_iterations: int = MAX_CROPS + 2,
                          reference_image_path: str | None = None,
                          no_cache: bool = False) -> tuple[int, int]:
    """Find a point using tool-calling approach (GPT-5.4 medium reasoning, original detail).

    The model can call the crop tool up to MAX_CROPS times to zoom in and verify.

    Args:
        image_path: Path to the image file.
        prompt: Description of the point to find.
        debug: If True, print model output for each round.
        session: Optional aiohttp session to reuse.
        max_iterations: Safety cap on API round-trips (default 10).
        reference_image_path: Optional path to a reference image shown alongside.
        no_cache: If True, skip cache lookup (still writes new result to cache).

    Returns:
        (x, y) pixel coordinates as integers.
    """
    if not no_cache:
        cached = _cache_get(image_path, prompt, "tool")
        if cached is not None:
            if debug:
                print(f"[Tool] Cache hit: {cached}")
            return cached

    img = Image.open(image_path)
    img.load()
    img_array = np.array(img)
    img_w, img_h = img.size

    loop = asyncio.get_event_loop()
    initial_b64 = await loop.run_in_executor(None, _render_image, img_array, img_w, img_h)

    ref_b64 = None
    if reference_image_path:
        ref_img = Image.open(reference_image_path)
        ref_img.load()
        if ref_img.width > MAX_DIM or ref_img.height > MAX_DIM:
            ref_img.thumbnail((MAX_DIM, MAX_DIM), Image.LANCZOS)
        buf = io.BytesIO()
        ref_img.save(buf, format="PNG")
        ref_b64 = base64.b64encode(buf.getvalue()).decode()

    if debug:
        print(f"[Tool] Sending full image ({img_w}x{img_h}) with prompt: {prompt!r}")

    sys_prompt = _get_tool_system_prompt(img_w, img_h)
    user_content = [
        {"type": "input_text", "text": prompt},
        _make_image(initial_b64, detail="original"),
    ]
    if ref_b64:
        user_content.insert(0, {"type": "input_text", "text": "Reference image of the target:"})
        user_content.insert(1, _make_image(ref_b64))
    input_messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]

    owns_session = session is None
    if owns_session:
        session = aiohttp.ClientSession()

    try:
        crop_count = 0
        full_text = ""
        prev_response_id = None

        for iteration in range(max_iterations):
            # Stop offering the crop tool once we've hit the limit
            at_crop_limit = crop_count >= MAX_CROPS

            payload = {
                "model": MODEL,
                "input": input_messages,
                "reasoning": {"effort": "medium", "summary": "auto"},
            }
            if not at_crop_limit:
                payload["tools"] = [CROP_TOOL_DEF]
            if prev_response_id:
                payload["previous_response_id"] = prev_response_id

            status, data = await _call_api(session, payload, debug=debug)
            if status != 200:
                err = data.get("error", {})
                raise RuntimeError(f"API error: {err.get('message', str(data)) if isinstance(err, dict) else str(data)}")

            prev_response_id = data.get("id")
            output_items = data.get("output", [])

            # Check for function calls
            func_calls = [item for item in output_items if item.get("type") == "function_call"]

            if func_calls:
                # Process ALL function calls so every call_id gets a response
                input_messages = []
                last_b64 = None
                for fc in func_calls:
                    crop_count += 1
                    try:
                        args = json.loads(fc.get("arguments", "{}")) if isinstance(fc.get("arguments"), str) else fc.get("arguments", {})
                    except (json.JSONDecodeError, TypeError):
                        args = {}

                    x_min = args.get("x_min", 0)
                    y_min = args.get("y_min", 0)
                    x_max = args.get("x_max", img_w)
                    y_max = args.get("y_max", img_h)
                    point = None
                    if "point_x" in args and "point_y" in args:
                        point = (float(args["point_x"]), float(args["point_y"]))

                    if debug:
                        point_str = f", point=({int(point[0])},{int(point[1])})" if point else ""
                        print(f"  [Crop {crop_count}] x=[{int(x_min)},{int(x_max)}] y=[{int(y_min)},{int(y_max)}]{point_str}")

                    last_b64 = await loop.run_in_executor(
                        None, _render_image, img_array, img_w, img_h, x_min, x_max, y_min, y_max, point
                    )

                    input_messages.append(
                        {"type": "function_call_output", "call_id": fc["call_id"],
                         "output": f"Cropped x=[{int(x_min)},{int(x_max)}] y=[{int(y_min)},{int(y_max)}]."}
                    )

                remaining = MAX_CROPS - crop_count
                if remaining > 0:
                    hint = f"Zoomed view. You have {remaining} crop(s) remaining."
                else:
                    hint = ("No crops remaining. Now give your final answer with the "
                            "pixel coordinates in (x, y) format.")
                input_messages.append(
                    {"role": "user", "content": [
                        {"type": "input_text", "text": hint},
                        _make_image(last_b64, detail="original"),
                    ]}
                )
                continue

            # No tool call — extract final text
            for item in output_items:
                if item.get("type") == "message":
                    for c in item.get("content", []):
                        if c.get("type") == "output_text":
                            full_text += c.get("text", "")
            break

        if debug:
            print(f"  Final response ({crop_count} crops): {full_text}")

        coords = _parse_coordinates(full_text, img_w, img_h)
        if not coords:
            raise ValueError(f"Could not parse coordinates from model response: {full_text}")

        final_x, final_y = coords[-1]
        if debug:
            print(f"\n[Tool Result] ({final_x}, {final_y})")
        result = (final_x, final_y)
        _cache_put(image_path, prompt, "tool", result)
        return result

    finally:
        if owns_session:
            await session.close()


# ============================================================
# CLI
# ============================================================

async def _main():
    if len(sys.argv) < 3:
        print(f"Usage: python {sys.argv[0]} [--method correction|tool] <image_path> <prompt>")
        sys.exit(1)

    args = sys.argv[1:]
    method = "correction"
    if args[0] == "--method":
        method = args[1]
        args = args[2:]

    image_path = args[0]
    prompt = " ".join(args[1:])

    if method == "tool":
        x, y = await find_point_tool(image_path, prompt, debug=True)
    else:
        x, y = await find_point(image_path, prompt, debug=True)
    print(f"\nFinal coordinates: ({x}, {y})")


if __name__ == "__main__":
    asyncio.run(_main())
