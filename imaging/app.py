"""
Vision Model Coordinate Finder
Flask app that sends matplotlib-rendered images (with grid + pixel axes) to
multiple vision models via their native APIs. Models get a `crop` tool (max 2 uses).
Images are capped at 720p resolution.
"""

import base64
import copy
import io
import json
import os
import re
import threading
import time as _time
import uuid
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from flask import Flask, jsonify, render_template_string, send_file
from PIL import Image

app = Flask(__name__)

# --- API Keys (read from environment) ---
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

IMAGE_PATH = Path(__file__).parent / "image.png"

_raw_image = Image.open(IMAGE_PATH)
_raw_image.load()  # Force full decode into memory (thread-safe reads)
_raw_array = np.array(_raw_image)  # Pre-convert to numpy array
IMG_W, IMG_H = _raw_image.size  # 1280, 960

MODELS = {
    # OpenAI — GPT-5.4 reasoning variants
    "GPT-5.4 (none)":        {"provider": "openai", "model_id": "gpt-5.4", "reasoning": "none",   "default": False},
    "GPT-5.4 (none, high)":  {"provider": "openai", "model_id": "gpt-5.4", "reasoning": "none",   "default": False, "detail": "high"},
    "GPT-5.4 (none, orig)":  {"provider": "openai", "model_id": "gpt-5.4", "reasoning": "none",   "default": False, "detail": "original"},
    "GPT-5.4 (low)":          {"provider": "openai", "model_id": "gpt-5.4", "reasoning": "low",    "default": False},
    "GPT-5.4 (low, high)":    {"provider": "openai", "model_id": "gpt-5.4", "reasoning": "low",    "default": False, "detail": "high"},
    "GPT-5.4 (low, orig)":    {"provider": "openai", "model_id": "gpt-5.4", "reasoning": "low",    "default": False, "detail": "original"},
    "GPT-5.4 (medium)":       {"provider": "openai", "model_id": "gpt-5.4", "reasoning": "medium", "default": False},
    "GPT-5.4 (medium, high)": {"provider": "openai", "model_id": "gpt-5.4", "reasoning": "medium", "default": False, "detail": "high"},
    "GPT-5.4 (medium, orig)": {"provider": "openai", "model_id": "gpt-5.4", "reasoning": "medium", "default": True, "detail": "original"},
    # OpenAI — Correction approach (multi-turn refinement, no tool calls)
    "GPT-5.4 (correction)": {"provider": "openai_correction", "model_id": "gpt-5.4", "reasoning": "none", "default": True, "detail": "high"},
    # OpenAI — GPT-5-mini reasoning variants
    "GPT-5-mini (none)":   {"provider": "openai", "model_id": "gpt-5-mini", "reasoning": "none",   "default": False},
    "GPT-5-mini (low)":    {"provider": "openai", "model_id": "gpt-5-mini", "reasoning": "low",    "default": False},
    "GPT-5-mini (medium)": {"provider": "openai", "model_id": "gpt-5-mini", "reasoning": "medium", "default": False},
    "GPT-5-mini (high)":   {"provider": "openai", "model_id": "gpt-5-mini", "reasoning": "high",   "default": False},
    # Anthropic
    "Claude Opus 4.6":  {"provider": "anthropic", "model_id": "claude-opus-4-6",  "default": False},
    "Claude Sonnet 4.6":{"provider": "anthropic", "model_id": "claude-sonnet-4-6","default": False},
    # Google
    "Gemini 2.5 Pro":   {"provider": "google", "model_id": "gemini-2.5-pro",  "default": False},
    "Gemini 2.5 Flash": {"provider": "google", "model_id": "gemini-2.5-flash","default": False},
}

MODEL_COLORS = {
    "GPT-5.4 (none)":       "#15803d",
    "GPT-5.4 (none, high)": "#166534",
    "GPT-5.4 (none, orig)": "#14532d",
    "GPT-5.4 (low)":          "#22c55e",
    "GPT-5.4 (low, high)":    "#16a34a",
    "GPT-5.4 (low, orig)":    "#15803d",
    "GPT-5.4 (medium)":       "#4ade80",
    "GPT-5.4 (medium, high)": "#86efac",
    "GPT-5.4 (medium, orig)": "#bbf7d0",
    "GPT-5.4 (correction)": "#ef4444",
    "GPT-5-mini (none)":    "#854d0e",
    "GPT-5-mini (low)":     "#a3e635",
    "GPT-5-mini (medium)":  "#bef264",
    "GPT-5-mini (high)":    "#d9f99d",
    "Claude Opus 4.6":      "#f97316",
    "Claude Sonnet 4.6":    "#fdba74",
    "Gemini 2.5 Pro":       "#3b82f6",
    "Gemini 2.5 Flash":     "#93c5fd",
}

queries = {}

MAX_DIM = 720  # Cap rendered images at 720p

# Pricing per million tokens (USD)
MODEL_PRICING = {
    "gpt-5.4":          {"input": 2.50,  "output": 15.00},
    "gpt-5-mini":       {"input": 0.25,  "output": 2.00},
    "claude-opus-4-6":  {"input": 5.00,  "output": 25.00},
    "claude-sonnet-4-6":{"input": 3.00,  "output": 15.00},
    "gemini-2.5-pro":   {"input": 1.25,  "output": 10.00},
    "gemini-2.5-flash": {"input": 0.30,  "output": 2.50},
}


def _accumulate_cost(query_id, model_name, model_id, input_tokens, output_tokens):
    """Add token cost to running total for this model in the query."""
    pricing = MODEL_PRICING.get(model_id, {"input": 0, "output": 0})
    cost = (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000
    m = queries[query_id]["models"][model_name]
    m["cost"] = m.get("cost", 0) + cost
    m["input_tokens"] = m.get("input_tokens", 0) + input_tokens
    m["output_tokens"] = m.get("output_tokens", 0) + output_tokens

_mpl_lock = threading.Lock()


def render_matplotlib_image(x_min=0, x_max=None, y_min=0, y_max=None, point=None):
    """Render image region in matplotlib with grid + pixel axes. Returns base64 PNG.
    point: optional (x, y) in pixel coords to plot as a red marker on the image.
    """
    if x_max is None:
        x_max = IMG_W
    if y_max is None:
        y_max = IMG_H

    crop_box = (
        max(0, int(x_min)), max(0, int(y_min)),
        min(IMG_W, int(x_max)), min(IMG_H, int(y_max)),
    )
    # Use pre-loaded numpy array (thread-safe slicing)
    img_array = _raw_array[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]

    region_w = crop_box[2] - crop_box[0]
    region_h = crop_box[3] - crop_box[1]
    aspect = region_w / max(region_h, 1)
    # Fixed figure size so text scale is consistent across all crop sizes
    fig_w = 5.3
    fig_h = fig_w / aspect
    # Clamp height to reasonable range
    fig_h = max(2.5, min(fig_h, 5.3))

    with _mpl_lock:
        fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=100)
        ax.imshow(img_array, extent=[crop_box[0], crop_box[2], crop_box[3], crop_box[1]], aspect="equal")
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
        # Plot optional point marker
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


def render_correction_views(guess_x, guess_y):
    """Render 3 views centered on (guess_x, guess_y): full, 200x200px, 50x50px.
    Axes are offset so (0,0) = the guess. Returns list of (label, base64 PNG)."""
    views = []
    zooms = [
        ("Full image", IMG_W, IMG_H),
        ("200×200 px crop", 200, 200),
        ("50×50 px crop", 50, 50),
    ]
    for label, win_w, win_h in zooms:
        x_min = max(0, guess_x - win_w / 2)
        x_max = min(IMG_W, guess_x + win_w / 2)
        y_min = max(0, guess_y - win_h / 2)
        y_max = min(IMG_H, guess_y + win_h / 2)

        crop_box = (int(x_min), int(y_min), int(x_max), int(y_max))
        img_array = _raw_array[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]

        with _mpl_lock:
            fig, ax = plt.subplots(1, 1, figsize=(5.3, 5.3 * (crop_box[3]-crop_box[1]) / max(crop_box[2]-crop_box[0], 1)), dpi=100)
            fig.set_size_inches(5.3, max(2.5, min(5.3, 5.3 * (crop_box[3]-crop_box[1]) / max(crop_box[2]-crop_box[0], 1))))

            # Axes in offset coordinates: (0,0) = guess
            ox_min = crop_box[0] - guess_x
            ox_max = crop_box[2] - guess_x
            oy_min = crop_box[1] - guess_y
            oy_max = crop_box[3] - guess_y
            ax.imshow(img_array, extent=[ox_min, ox_max, oy_max, oy_min], aspect="equal")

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
            ax.set_title(f"{label} — crosshair at (0, 0)", fontsize=15)

            # Draw crosshair at (0, 0)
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


CROP_DESCRIPTION = (
    "Crop and zoom into a region of the image to see it more clearly. "
    "Provide pixel coordinates for the bounding box. "
    "Optionally, provide point_x and point_y to plot a marker at that pixel location on the cropped image."
)


def get_system_prompt(force_crops=0, max_crops=2, terse=False):
    """Build system prompt with optional forced crops and terse mode."""
    base = (
        "You are a vision assistant. The user will ask you to find a location in the image. "
        "The image is plotted with matplotlib showing pixel coordinates on the axes and grid lines. "
        f"The full image is {IMG_W}x{IMG_H} pixels. "
        f"You have a `crop` tool (max {max_crops} uses) to zoom into a region for more precision. "
        "When calling crop, you can include point_x and point_y to plot a red marker "
        "at those pixel coordinates on the cropped image.\n\n"
        "Follow this workflow:\n"
        "1. Look at the full image and identify the approximate region of interest.\n"
        "2. Use crop to zoom into that region.\n"
        "3. From the zoomed view, estimate the target pixel coordinates.\n"
        "4. Use crop again on a tight region around your estimate, passing point_x and point_y "
        "with your proposed coordinates. This will plot a red marker so you can visually verify "
        "whether the marker is at the correct location.\n"
        "5. If the marker is correct, report the coordinates. If not, adjust and report.\n\n"
    )

    if terse:
        base += (
            "Reply with ONLY the pixel coordinates as (x, y). "
            "No explanation, no extra text. Just the coordinates."
        )
    else:
        base += (
            "Return your final answer with the pixel coordinates as (x, y) where x is the "
            "horizontal pixel and y is the vertical pixel. Top-left is (0, 0). "
            "Always include the final coordinates in (x, y) format."
        )
    return base


SYSTEM_PROMPT = get_system_prompt(force_crops=0, max_crops=2, terse=False)


def parse_crop_args(raw):
    """Parse crop arguments from various formats."""
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"x_min": 0, "y_min": 0, "x_max": IMG_W, "y_max": IMG_H}


def do_crop(args, query_id, model_name):
    """Execute a crop and return the base64 image + record it."""
    x_min = args.get("x_min", 0)
    y_min = args.get("y_min", 0)
    x_max = args.get("x_max", IMG_W)
    y_max = args.get("y_max", IMG_H)
    point = None
    if "point_x" in args and "point_y" in args:
        point = (float(args["point_x"]), float(args["point_y"]))
    cropped_b64 = render_matplotlib_image(x_min, x_max, y_min, y_max, point=point)
    record = {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max, "image": cropped_b64}
    if point:
        record["point"] = list(point)
    queries[query_id]["models"][model_name]["tool_calls"].append(record)
    return cropped_b64, x_min, y_min, x_max, y_max


def parse_coordinates(text):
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
                # Skip values that are clearly not pixel coords (e.g. 0-1 normalised)
                if x <= 1.0 and y <= 1.0:
                    x, y = x * IMG_W, y * IMG_H
                if 0 <= x <= IMG_W and 0 <= y <= IMG_H:
                    coords.append((round(x), round(y)))
            break
    return coords


# ============================================================
# Provider-specific query functions
# ============================================================

def query_openai(model_name, model_id, prompt, query_id, reasoning_effort="medium", max_crops=2, force_crops=0, terse=False, detail=None):
    """OpenAI Responses API with vision + tool calling + reasoning."""
    initial_b64 = render_matplotlib_image()
    queries[query_id]["models"][model_name]["initial_image"] = initial_b64

    def make_image_input(b64):
        img = {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}
        if detail:
            img["detail"] = detail
        return img

    sys_prompt = get_system_prompt(force_crops=force_crops, max_crops=max_crops, terse=terse)
    input_messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [
            {"type": "input_text", "text": prompt},
            make_image_input(initial_b64),
        ]},
    ]

    tool_def = {
        "type": "function",
        "name": "crop",
        "description": CROP_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "x_min": {"type": "number", "description": "Left edge in pixels"},
                "y_min": {"type": "number", "description": "Top edge in pixels"},
                "x_max": {"type": "number", "description": "Right edge in pixels"},
                "y_max": {"type": "number", "description": "Bottom edge in pixels"},
                "point_x": {"type": "number", "description": "Optional: x pixel coordinate to plot a marker on the cropped image"},
                "point_y": {"type": "number", "description": "Optional: y pixel coordinate to plot a marker on the cropped image"},
            },
            "required": ["x_min", "y_min", "x_max", "y_max"],
        },
    }

    crop_count = 0
    full_text = ""
    prev_response_id = None
    tools_list = [tool_def]

    for _ in range(max_crops + 2):
        payload = {
            "model": model_id,
            "input": input_messages,
            "tools": tools_list if crop_count < max_crops else [],
        }
        if reasoning_effort != "none":
            payload["reasoning"] = {"effort": reasoning_effort, "summary": "auto"}
        if prev_response_id:
            payload["previous_response_id"] = prev_response_id

        resp = requests.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
            json=payload, timeout=120,
        )
        data = resp.json()
        if resp.status_code != 200:
            err = data.get("error", {})
            return f"Error: {err.get('message', str(data)) if isinstance(err, dict) else str(data)}"
        if data.get("error"):
            return f"Error: {data['error']}"

        prev_response_id = data.get("id")
        output_items = data.get("output", [])

        # Track token usage
        usage = data.get("usage", {})
        _accumulate_cost(query_id, model_name, model_id,
                         usage.get("input_tokens", 0),
                         usage.get("output_tokens", 0))

        # Extract reasoning summaries
        for item in output_items:
            if item.get("type") == "reasoning":
                summaries = [s.get("text", "") for s in item.get("summary", []) if s.get("text")]
                if summaries:
                    prev = queries[query_id]["models"][model_name].get("thinking", "")
                    queries[query_id]["models"][model_name]["thinking"] = (prev + "\n---\n" + "\n".join(summaries)).strip()

        # Check for function calls
        func_calls = [item for item in output_items if item.get("type") == "function_call"]

        if func_calls and crop_count < max_crops:
            fc = func_calls[0]
            crop_count += 1
            args = parse_crop_args(fc.get("arguments", "{}"))
            cropped_b64, x0, y0, x1, y1 = do_crop(args, query_id, model_name)

            # Build follow-up input with tool result + image
            input_messages = [
                {"type": "function_call_output", "call_id": fc["call_id"],
                 "output": f"Cropped x=[{x0},{x1}] y=[{y0},{y1}]."},
                {"role": "user", "content": [
                    {"type": "input_text", "text": f"Zoomed view. {max_crops - crop_count} crop(s) left."},
                    make_image_input(cropped_b64),
                ]},
            ]
            continue

        # Extract text output
        for item in output_items:
            if item.get("type") == "message":
                for c in item.get("content", []):
                    if c.get("type") == "output_text":
                        full_text += c.get("text", "")
        break

    return full_text


def query_anthropic(model_name, model_id, prompt, query_id):
    """Anthropic Messages API with vision + tool use."""
    initial_b64 = render_matplotlib_image()
    queries[query_id]["models"][model_name]["initial_image"] = initial_b64

    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": initial_b64}},
        ]},
    ]

    tool_def = {
        "name": "crop",
        "description": CROP_DESCRIPTION,
        "input_schema": {
            "type": "object",
            "properties": {
                "x_min": {"type": "number", "description": "Left edge in pixels"},
                "y_min": {"type": "number", "description": "Top edge in pixels"},
                "x_max": {"type": "number", "description": "Right edge in pixels"},
                "y_max": {"type": "number", "description": "Bottom edge in pixels"},
                "point_x": {"type": "number", "description": "Optional: x pixel coordinate to plot a marker on the cropped image"},
                "point_y": {"type": "number", "description": "Optional: y pixel coordinate to plot a marker on the cropped image"},
            },
            "required": ["x_min", "y_min", "x_max", "y_max"],
        },
    }

    crop_count = 0
    full_text = ""

    for _ in range(4):
        payload = {
            "model": model_id,
            "max_tokens": 16384,
            "system": SYSTEM_PROMPT,
            "messages": messages,
            "thinking": {
                "type": "enabled",
                "budget_tokens": 8192,
            },
        }
        if crop_count < 2:
            payload["tools"] = [tool_def]

        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
                "anthropic-beta": "interleaved-thinking-2025-05-14",
                "Content-Type": "application/json",
            },
            json=payload, timeout=120,
        )
        data = resp.json()
        if data.get("type") == "error" or "error" in data:
            err = data.get("error", data)
            return f"Error: {err.get('message', str(err))}"

        # Track token usage
        usage = data.get("usage", {})
        _accumulate_cost(query_id, model_name, model_id,
                         usage.get("input_tokens", 0),
                         usage.get("output_tokens", 0))

        # Collect assistant content blocks (includes thinking, text, tool_use)
        content_blocks = data.get("content", [])

        # Append full assistant message (preserving thinking blocks for multi-turn)
        messages.append({"role": "assistant", "content": content_blocks})

        # Extract thinking, text, and tool_use blocks
        tool_uses = [b for b in content_blocks if b.get("type") == "tool_use"]
        text_blocks = [b.get("text", "") for b in content_blocks if b.get("type") == "text"]
        thinking_blocks = [b.get("thinking", "") for b in content_blocks if b.get("type") == "thinking"]

        # Store thinking in the query log
        if thinking_blocks:
            thinking_text = "\n".join(thinking_blocks)
            prev = queries[query_id]["models"][model_name].get("thinking", "")
            queries[query_id]["models"][model_name]["thinking"] = (prev + "\n---\n" + thinking_text).strip()

        if tool_uses and crop_count < 2:
            tool_results = []
            cropped_b64 = None
            for tu in tool_uses:
                if tu["name"] == "crop" and crop_count < 2:
                    crop_count += 1
                    args = tu.get("input", {})
                    cropped_b64, x0, y0, x1, y1 = do_crop(args, query_id, model_name)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tu["id"],
                        "content": f"Cropped x=[{x0},{x1}] y=[{y0},{y1}]. See the zoomed image below.",
                    })
            user_content = tool_results[:]
            if cropped_b64:
                user_content.append({"type": "text", "text": f"Zoomed view. {2 - crop_count} crop(s) left."})
                user_content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": cropped_b64}})
            messages.append({"role": "user", "content": user_content})
            continue

        full_text = "\n".join(text_blocks)
        break

    return full_text


def query_google(model_name, model_id, prompt, query_id):
    """Google Gemini generateContent API with vision + function calling."""
    initial_b64 = render_matplotlib_image()
    queries[query_id]["models"][model_name]["initial_image"] = initial_b64

    contents = [
        {"role": "user", "parts": [
            {"text": SYSTEM_PROMPT + "\n\n" + prompt},
            {"inline_data": {"mime_type": "image/png", "data": initial_b64}},
        ]},
    ]

    tool_def = {
        "functionDeclarations": [{
            "name": "crop",
            "description": CROP_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "x_min": {"type": "number", "description": "Left edge in pixels"},
                    "y_min": {"type": "number", "description": "Top edge in pixels"},
                    "x_max": {"type": "number", "description": "Right edge in pixels"},
                    "y_max": {"type": "number", "description": "Bottom edge in pixels"},
                    "point_x": {"type": "number", "description": "Optional: x pixel coordinate to plot a marker on the cropped image"},
                    "point_y": {"type": "number", "description": "Optional: y pixel coordinate to plot a marker on the cropped image"},
                },
                "required": ["x_min", "y_min", "x_max", "y_max"],
            },
        }],
    }

    crop_count = 0
    full_text = ""

    for _ in range(4):
        payload = {"contents": contents}
        if crop_count < 2:
            payload["tools"] = [tool_def]

        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent",
            headers={"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"},
            json=payload, timeout=120,
        )
        data = resp.json()
        if "error" in data:
            return f"Error: {data['error'].get('message', str(data['error']))}"

        # Track token usage
        usage_meta = data.get("usageMetadata", {})
        g_input = usage_meta.get("promptTokenCount", 0)
        g_output = usage_meta.get("candidatesTokenCount", 0) + usage_meta.get("thoughtsTokenCount", 0)
        _accumulate_cost(query_id, model_name, model_id, g_input, g_output)

        candidates = data.get("candidates", [])
        if not candidates:
            return f"Error: No candidates returned. Response: {json.dumps(data)[:300]}"

        parts = candidates[0].get("content", {}).get("parts", [])

        # Check for function calls
        func_calls = [p for p in parts if "functionCall" in p]
        text_parts = [p.get("text", "") for p in parts if "text" in p]

        if func_calls and crop_count < 2:
            # Append model response (preserve thoughtSignature if present)
            model_parts = []
            for p in parts:
                part = {}
                if "functionCall" in p:
                    part["functionCall"] = p["functionCall"]
                if "thoughtSignature" in p:
                    part["thoughtSignature"] = p["thoughtSignature"]
                if "text" in p:
                    part["text"] = p["text"]
                if part:
                    model_parts.append(part)
            contents.append({"role": "model", "parts": model_parts})

            # Process first crop call
            fc = func_calls[0]
            crop_count += 1
            args = fc["functionCall"].get("args", {})
            cropped_b64, x0, y0, x1, y1 = do_crop(args, query_id, model_name)

            # Send function response + cropped image
            contents.append({"role": "user", "parts": [
                {"functionResponse": {
                    "name": "crop",
                    "response": {"status": "ok", "region": f"x=[{x0},{x1}] y=[{y0},{y1}]"},
                }},
                {"text": f"Zoomed view. {2 - crop_count} crop(s) left."},
                {"inline_data": {"mime_type": "image/png", "data": cropped_b64}},
            ]})
            continue

        full_text = "\n".join(text_parts)
        break

    return full_text


def query_openai_correction(model_name, model_id, prompt, query_id, reasoning_effort="none", detail="high"):
    """Correction-based approach: no tool calls, multi-turn refinement.
    Round 1: full image with grid → model gives initial (x, y).
    Rounds 2-3: 3 views (full, 200x200, 50x50) centered on guess, axes offset so (0,0)=guess.
    Model says 'correct' or gives (dx, dy) correction.
    """
    initial_b64 = render_matplotlib_image()
    queries[query_id]["models"][model_name]["initial_image"] = initial_b64

    def make_image(b64):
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

    def _extract_reasoning(resp_data):
        for item in resp_data.get("output", []):
            if item.get("type") == "reasoning":
                summaries = [s.get("text", "") for s in item.get("summary", []) if s.get("text")]
                if summaries:
                    prev = queries[query_id]["models"][model_name].get("thinking", "")
                    queries[query_id]["models"][model_name]["thinking"] = (prev + "\n---\n" + "\n".join(summaries)).strip()

    def _call_api(msgs):
        payload = {"model": model_id, "input": msgs}
        if reasoning_effort != "none":
            payload["reasoning"] = {"effort": reasoning_effort, "summary": "auto"}
        resp = requests.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
            json=payload, timeout=120,
        )
        data = resp.json()
        usage = data.get("usage", {})
        _accumulate_cost(query_id, model_name, model_id,
                         usage.get("input_tokens", 0),
                         usage.get("output_tokens", 0))
        return resp

    # ---- Round 1: initial guess ----
    sys_prompt = (
        "You are a vision assistant. The user will ask you to find a location in an image. "
        f"The image is plotted with matplotlib showing pixel coordinates on the axes and grid lines. "
        f"The full image is {IMG_W}x{IMG_H} pixels. "
        "Follow the user's prompt with the utmost accuracy — identify the precise pixel location described. "
        "Respond with JSON only, explanation MUST come first: "
        "{\"explanation\": \"<one sentence>\", \"x\": <int>, \"y\": <int>}"
    )
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [
            {"type": "input_text", "text": prompt},
            make_image(initial_b64),
        ]},
    ]

    resp = _call_api(messages)
    data = resp.json()
    if resp.status_code != 200:
        err = data.get("error", {})
        return f"Error: {err.get('message', str(data)) if isinstance(err, dict) else str(data)}"

    initial_text = _extract_text(data)
    _extract_reasoning(data)

    # Parse JSON response
    try:
        parsed = json.loads(initial_text.strip().strip("`").removeprefix("json").strip())
        guess_x, guess_y = float(parsed["x"]), float(parsed["y"])
    except (json.JSONDecodeError, KeyError, TypeError):
        # Fallback to regex
        initial_coords = parse_coordinates(initial_text)
        if not initial_coords:
            queries[query_id]["models"][model_name]["tool_calls"].append({
                "label": "Round 1: Initial guess (failed to parse)",
                "response": initial_text,
                "image": initial_b64,
            })
            return initial_text
        guess_x, guess_y = initial_coords[-1]

    queries[query_id]["models"][model_name]["tool_calls"].append({
        "label": f"Round 1: Initial guess → ({int(guess_x)}, {int(guess_y)})",
        "response": initial_text,
        "image": initial_b64,
    })

    # ---- Correction rounds 2-3 ----
    correction_prompt = (
        "You are a vision assistant refining a location estimate. "
        "The images below show three views (full image, 200×200 px crop, 50×50 px crop) "
        "all centered on a red crosshair marking the current guess. "
        "The axes show pixel offsets from the crosshair: (0, 0) = the red crosshair. "
        "Examine all three views carefully. Ensure the user's prompt is followed with the utmost accuracy — "
        "the target must be precisely at the described location, not merely nearby. "
        "Only report 'correct' if the crosshair is within 2 pixels of the exact target; "
        "any error greater than 2 pixels MUST be corrected with a dx/dy adjustment. "
        "Respond with JSON only, explanation MUST come first:\n"
        '  If correct (within 2px): {"explanation": "<one sentence>", "status": "correct"}\n'
        '  If adjustment needed (>2px off): {"explanation": "<one sentence>", "dx": <int>, "dy": <int>}\n'
        "dx/dy are pixel offsets to ADD to the current position. Positive dx = right, positive dy = down."
    )

    for round_num in range(2, 4):
        views = render_correction_views(guess_x, guess_y)

        # Store each view for display
        for vlabel, vb64 in views:
            queries[query_id]["models"][model_name]["tool_calls"].append({
                "label": f"Round {round_num}: {vlabel} — guess ({int(guess_x)}, {int(guess_y)})",
                "image": vb64,
            })

        corr_messages = [
            {"role": "system", "content": correction_prompt},
            {"role": "user", "content": [
                {"type": "input_text", "text": f"Request: \"{prompt}\"\n\nIs the red crosshair at the correct location for the request above? If not, provide the dx/dy adjustment needed."},
                make_image(views[0][1]),
                make_image(views[1][1]),
                make_image(views[2][1]),
            ]},
        ]

        resp = _call_api(corr_messages)
        data = resp.json()
        if resp.status_code != 200:
            break

        corr_text = _extract_text(data)
        _extract_reasoning(data)

        # Attach response to last view entry
        queries[query_id]["models"][model_name]["tool_calls"][-1]["response"] = corr_text

        # Parse JSON response
        try:
            parsed = json.loads(corr_text.strip().strip("`").removeprefix("json").strip())
        except (json.JSONDecodeError, TypeError):
            parsed = {}

        if parsed.get("status") == "correct":
            break

        dx = parsed.get("dx")
        dy = parsed.get("dy")
        if dx is not None and dy is not None:
            guess_x = max(0, min(IMG_W, guess_x + float(dx)))
            guess_y = max(0, min(IMG_H, guess_y + float(dy)))
        else:
            # Fallback: try to extract offsets from raw text
            offset_match = re.findall(r'"dx"\s*:\s*(-?\d+\.?\d*)\s*,\s*"dy"\s*:\s*(-?\d+\.?\d*)', corr_text)
            if offset_match:
                guess_x = max(0, min(IMG_W, guess_x + float(offset_match[-1][0])))
                guess_y = max(0, min(IMG_H, guess_y + float(offset_match[-1][1])))
            else:
                break

    return f"Final estimate: ({int(guess_x)}, {int(guess_y)})"


# ============================================================
# Generic query dispatcher
# ============================================================

PROVIDER_FN = {
    "openai": query_openai,
    "openai_correction": query_openai_correction,
    "anthropic": query_anthropic,
    "google": query_google,
}


def query_model(model_name, model_info, prompt, query_id):
    """Dispatch to provider-specific function."""
    queries[query_id]["models"][model_name] = {
        "status": "running", "text": "", "coords": [], "tool_calls": [],
        "initial_image": "", "thinking": "",
        "start_time": _time.time(), "done_time": None,
    }

    provider = model_info["provider"]
    model_id = model_info["model_id"]
    fn = PROVIDER_FN[provider]

    try:
        kwargs = {}
        if provider == "openai":
            if "reasoning" in model_info:
                kwargs["reasoning_effort"] = model_info["reasoning"]
            if "max_crops" in model_info:
                kwargs["max_crops"] = model_info["max_crops"]
            if "force_crops" in model_info:
                kwargs["force_crops"] = model_info["force_crops"]
            if "terse" in model_info:
                kwargs["terse"] = model_info["terse"]
            if "detail" in model_info:
                kwargs["detail"] = model_info["detail"]
        elif provider == "openai_correction":
            if "reasoning" in model_info:
                kwargs["reasoning_effort"] = model_info["reasoning"]
            if "detail" in model_info:
                kwargs["detail"] = model_info["detail"]
        full_text = fn(model_name, model_id, prompt, query_id, **kwargs)
    except Exception as e:
        full_text = f"Error: {e}"

    coords = parse_coordinates(full_text or "")
    queries[query_id]["models"][model_name].update({
        "status": "done", "text": full_text or "", "coords": coords,
        "done_time": _time.time(),
    })


# ============================================================
# Flask routes
# ============================================================

@app.route("/")
def index():
    return render_template_string(
        HTML_TEMPLATE.replace("__IMG_W__", str(IMG_W)).replace("__IMG_H__", str(IMG_H))
    )


@app.route("/image.png")
def serve_image():
    return send_file(IMAGE_PATH, mimetype="image/png")


@app.route("/upload", methods=["POST"])
def upload_image():
    """Replace the current image with an uploaded file."""
    global _raw_image, _raw_array, IMG_W, IMG_H
    from flask import request as req
    if "file" not in req.files:
        return jsonify({"error": "No file"}), 400
    f = req.files["file"]
    if not f.filename:
        return jsonify({"error": "No file selected"}), 400
    # Save to IMAGE_PATH (overwrite)
    f.save(IMAGE_PATH)
    # Reload globals
    _raw_image = Image.open(IMAGE_PATH)
    _raw_image.load()
    _raw_array = np.array(_raw_image)
    IMG_W, IMG_H = _raw_image.size
    return jsonify({"ok": True, "width": IMG_W, "height": IMG_H})


@app.route("/image_info")
def image_info():
    return jsonify({"width": IMG_W, "height": IMG_H})


@app.route("/models")
def get_models():
    """Return model list with defaults for the UI."""
    return jsonify({name: {"color": MODEL_COLORS.get(name, "#888"), "default": info.get("default", False)}
                    for name, info in MODELS.items()})


@app.route("/query", methods=["POST"])
def start_query():
    from flask import request
    prompt = request.json.get("prompt", "")
    selected = request.json.get("models", [])
    if not prompt:
        return jsonify({"error": "No prompt"}), 400

    query_id = str(uuid.uuid4())[:8]
    queries[query_id] = {"prompt": prompt, "models": {}, "submit_time": _time.time()}

    for name, info in MODELS.items():
        if name in selected:
            t = threading.Thread(target=query_model, args=(name, info, prompt, query_id))
            t.daemon = True
            t.start()

    return jsonify({"query_id": query_id})


@app.route("/status/<query_id>")
def status(query_id):
    if query_id not in queries:
        return jsonify({"error": "Not found"}), 404
    return jsonify(queries[query_id])


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Vision Coordinate Finder</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0f172a; color: #e2e8f0; height: 100vh; display: flex; flex-direction: column; }

  .topbar { display: flex; gap: 10px; padding: 12px 16px; background: #1e293b; border-bottom: 1px solid #334155; align-items: center; }
  .topbar input { flex: 1; padding: 10px 14px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #e2e8f0; font-size: 15px; outline: none; }
  .topbar input:focus { border-color: #3b82f6; }
  .topbar button { padding: 10px 20px; border-radius: 8px; border: none; background: #3b82f6; color: white; font-weight: 600; cursor: pointer; font-size: 15px; }
  .topbar button:hover { background: #2563eb; }
  .topbar button:disabled { opacity: 0.5; cursor: not-allowed; }

  .model-toggles { display: flex; flex-wrap: wrap; gap: 4px 8px; padding: 6px 16px; background: #1e293b; border-bottom: 1px solid #334155; }
  .model-toggle { display: flex; align-items: center; gap: 4px; cursor: pointer; font-size: 11px; color: #94a3b8; padding: 2px 6px; border-radius: 4px; user-select: none; }
  .model-toggle:hover { background: #334155; }
  .model-toggle input { display: none; }
  .model-toggle .check { width: 14px; height: 14px; border-radius: 3px; border: 1.5px solid #475569; display: flex; align-items: center; justify-content: center; font-size: 10px; }
  .model-toggle input:checked + .check { border-color: currentColor; }
  .model-toggle input:checked + .check::after { content: '\\2713'; }
  .model-toggle .swatch { width: 8px; height: 8px; border-radius: 50%; }
  .toggle-actions { display: flex; gap: 6px; margin-right: 8px; }
  .toggle-actions button { font-size: 10px; padding: 1px 6px; border-radius: 3px; border: 1px solid #475569; background: transparent; color: #94a3b8; cursor: pointer; }
  .toggle-actions button:hover { background: #334155; color: #e2e8f0; }

  .main { flex: 1; display: flex; overflow: hidden; }

  .image-panel { flex: 1; display: flex; align-items: center; justify-content: center; padding: 16px; min-width: 0; }
  .image-container { position: relative; max-width: 100%; max-height: 100%; }
  .image-container img { max-width: 100%; max-height: calc(100vh - 70px); display: block; border-radius: 8px; }
  .image-container canvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; border-radius: 8px; }

  .output-panel { width: 500px; min-width: 500px; background: #1e293b; border-left: 1px solid #334155; display: flex; flex-direction: column; }
  .tabs { display: flex; flex-wrap: wrap; gap: 2px; padding: 8px 8px 0; }
  .tab { padding: 6px 12px; border-radius: 6px 6px 0 0; border: 1px solid transparent; background: #0f172a; color: #94a3b8; cursor: pointer; font-size: 12px; font-weight: 500; }
  .tab:hover { color: #e2e8f0; }
  .tab.active { background: #334155; color: #e2e8f0; border-color: #475569; }
  .tab .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }

  .tab-content { flex: 1; overflow-y: auto; padding: 12px; }
  .model-output { display: none; }
  .model-output.active { display: block; }
  .model-output .status { font-size: 12px; color: #94a3b8; margin-bottom: 8px; }
  .model-output .response { font-size: 13px; line-height: 1.6; white-space: pre-wrap; word-wrap: break-word; background: #0f172a; padding: 10px; border-radius: 6px; }
  .coords-badge { display: inline-block; margin-top: 4px; padding: 4px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; }
  .time-badge { display: inline-block; padding: 2px 8px; border-radius: 8px; font-size: 11px; color: #94a3b8; background: #1e293b; border: 1px solid #334155; margin-left: 6px; font-variant-numeric: tabular-nums; }
  .log-section { margin-bottom: 10px; }
  .log-label { font-size: 11px; color: #64748b; margin-bottom: 4px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
  .log-image { width: 100%; border-radius: 6px; margin: 4px 0 8px; border: 1px solid #334155; }
  .crop-label { font-size: 11px; color: #94a3b8; padding: 3px 8px; border-radius: 4px; background: #334155; display: inline-block; margin: 4px 0; }
  .thinking-block { font-size: 12px; line-height: 1.5; white-space: pre-wrap; word-wrap: break-word; background: #1a1a2e; border-left: 3px solid #7c3aed; padding: 8px 10px; border-radius: 4px; color: #a78bfa; margin: 4px 0 8px; max-height: 200px; overflow-y: auto; }

  .legend { display: flex; flex-wrap: wrap; gap: 8px; padding: 8px 16px; background: #1e293b; border-top: 1px solid #334155; }
  .legend-item { display: flex; align-items: center; gap: 4px; font-size: 11px; color: #94a3b8; }
  .legend-item .swatch { width: 10px; height: 10px; border-radius: 50%; }
</style>
</head>
<body>
<div class="topbar">
  <input type="text" id="prompt" placeholder="e.g. Find the center of the red block" autofocus />
  <button id="go" onclick="submitQuery()">Find</button>
  <input type="file" id="fileInput" accept="image/*" style="display:none" onchange="uploadImage(this)" />
  <button onclick="document.getElementById('fileInput').click()" style="background:#475569;font-size:13px;padding:10px 14px;">Upload Image</button>
</div>
<div class="model-toggles" id="modelToggles"></div>
<div class="main">
  <div class="image-panel">
    <div class="image-container">
      <img id="baseImage" src="/image.png" onload="initCanvas()" />
      <canvas id="overlay"></canvas>
    </div>
  </div>
  <div class="output-panel">
    <div class="tabs" id="tabs"></div>
    <div class="tab-content" id="tabContent"></div>
  </div>
</div>
<div class="legend" id="legend"></div>
<script>
let ALL_MODELS = {};  // {name: {color, default}}
let IMG_W = __IMG_W__, IMG_H = __IMG_H__;
let activeTab = null, currentResults = {}, pollTimer = null;

async function uploadImage(input) {
  const file = input.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  const resp = await fetch('/upload', {method: 'POST', body: fd});
  const data = await resp.json();
  if (data.ok) {
    IMG_W = data.width; IMG_H = data.height;
    document.getElementById('baseImage').src = '/image.png?' + Date.now();
    currentResults = {};
    drawPoints();
  } else {
    alert('Upload failed: ' + (data.error || 'unknown'));
  }
  input.value = '';
}

function getSelectedModels() {
  return Array.from(document.querySelectorAll('.model-toggle input:checked')).map(cb => cb.value);
}

function buildToggles(models) {
  const container = document.getElementById('modelToggles');
  container.innerHTML = '';
  // Quick actions
  const actions = document.createElement('div');
  actions.className = 'toggle-actions';
  actions.innerHTML = `<button onclick="toggleAll(true)">All</button><button onclick="toggleAll(false)">None</button>`;
  container.appendChild(actions);
  for (const [name, info] of Object.entries(models)) {
    const label = document.createElement('label');
    label.className = 'model-toggle';
    label.style.color = info.color;
    label.innerHTML = `<input type="checkbox" value="${name}" ${info.default?'checked':''}><span class="check"></span><span class="swatch" style="background:${info.color}"></span>${name}`;
    container.appendChild(label);
  }
}

function toggleAll(on) {
  document.querySelectorAll('.model-toggle input').forEach(cb => cb.checked = on);
}

function buildUI(selectedNames) {
  const tabs = document.getElementById('tabs'), content = document.getElementById('tabContent'), legend = document.getElementById('legend');
  tabs.innerHTML = ''; content.innerHTML = ''; legend.innerHTML = '';
  activeTab = selectedNames[0] || null;
  selectedNames.forEach((name, i) => {
    const color = ALL_MODELS[name]?.color || '#888';
    const tab = document.createElement('div');
    tab.className = 'tab' + (i===0?' active':''); tab.dataset.model = name;
    tab.innerHTML = `<span class="dot" style="background:${color}"></span>${name}`;
    tab.onclick = () => switchTab(name); tabs.appendChild(tab);
    const div = document.createElement('div');
    div.className = 'model-output' + (i===0?' active':''); div.id = 'output-'+name;
    div.innerHTML = `<div class="status" id="status-${name}">Waiting...</div><div class="log" id="log-${name}"></div>`;
    content.appendChild(div);
    const li = document.createElement('div'); li.className = 'legend-item';
    li.innerHTML = `<span class="swatch" style="background:${color}"></span>${name}`; legend.appendChild(li);
  });
}
function switchTab(name) {
  activeTab = name;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.model===name));
  document.querySelectorAll('.model-output').forEach(d => d.classList.toggle('active', d.id==='output-'+name));
}
function initCanvas() {
  const img = document.getElementById('baseImage'), c = document.getElementById('overlay');
  c.width = img.naturalWidth; c.height = img.naturalHeight;
}
function drawPoints() {
  const img = document.getElementById('baseImage'), c = document.getElementById('overlay');
  if (!c) return;
  const ctx = c.getContext('2d'); c.width = img.naturalWidth; c.height = img.naturalHeight;
  ctx.clearRect(0,0,c.width,c.height);
  const scaleX = c.width / IMG_W, scaleY = c.height / IMG_H;
  for (const name in currentResults) {
    const res = currentResults[name];
    if (!res||!res.coords||!res.coords.length) continue;
    const color = ALL_MODELS[name]?.color || '#888';
    res.coords.forEach(([px,py]) => {
      const x = px * scaleX, y = py * scaleY;
      ctx.strokeStyle=color; ctx.lineWidth=2;
      ctx.beginPath();ctx.moveTo(x-15,y);ctx.lineTo(x+15,y);ctx.stroke();
      ctx.beginPath();ctx.moveTo(x,y-15);ctx.lineTo(x,y+15);ctx.stroke();
      ctx.beginPath();ctx.arc(x,y,10,0,Math.PI*2);ctx.stroke();
      ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill();
      ctx.font='bold 14px sans-serif';
      ctx.fillStyle='#000';ctx.fillText(name,x+14,y-14);
      ctx.fillStyle=color;ctx.fillText(name,x+13,y-15);
      ctx.font='11px sans-serif';ctx.fillText(`(${px}, ${py})`,x+13,y+2);
    });
  }
}

function renderLog(name, m) {
  const logEl = document.getElementById('log-'+name);
  if (!logEl) return;
  let html = '';

  // Initial image
  if (m.initial_image) {
    html += `<div class="log-section"><div class="log-label">Input Image (with grid)</div><img class="log-image" src="data:image/png;base64,${m.initial_image}" /></div>`;
  }

  // Crop tool calls / correction views with images
  if (m.tool_calls && m.tool_calls.length > 0) {
    m.tool_calls.forEach((tc, i) => {
      if (tc.label) {
        html += `<div class="log-section"><div class="crop-label">${escapeHtml(tc.label)}</div>`;
      } else {
        const pointInfo = tc.point ? ` | marker at (${tc.point[0]}, ${tc.point[1]})` : '';
        html += `<div class="log-section"><div class="crop-label">Crop #${i+1}: x=[${tc.x_min}, ${tc.x_max}] y=[${tc.y_min}, ${tc.y_max}]${pointInfo}</div>`;
      }
      if (tc.image) {
        html += `<img class="log-image" src="data:image/png;base64,${tc.image}" />`;
      }
      if (tc.response) {
        html += `<div class="response" style="margin:4px 0 8px;font-size:12px;">${escapeHtml(tc.response)}</div>`;
      }
      html += `</div>`;
    });
  }

  // Thinking (if available)
  if (m.thinking) {
    html += `<div class="log-section"><div class="log-label">Thinking</div><div class="thinking-block">${escapeHtml(m.thinking)}</div></div>`;
  }

  // Final response text
  if (m.text) {
    html += `<div class="log-section"><div class="log-label">Response</div><div class="response">${escapeHtml(m.text)}</div></div>`;
  }

  logEl.innerHTML = html;
}

function escapeHtml(text) {
  const d = document.createElement('div'); d.textContent = text; return d.innerHTML;
}

async function submitQuery() {
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) return;
  const selected = getSelectedModels();
  if (selected.length === 0) return alert('Select at least one model');
  const btn = document.getElementById('go'); btn.disabled=true; btn.textContent='Querying...';
  currentResults = {};
  buildUI(selected);
  drawPoints();
  const resp = await fetch('/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt, models: selected})});
  const {query_id} = await resp.json();
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async()=>{
    const sr = await fetch('/status/'+query_id); const data = await sr.json(); let allDone=true;
    const now = Date.now() / 1000;
    const queried = Object.keys(data.models);
    if (queried.length === 0) { allDone = false; }
    queried.forEach(name=>{
      const m=data.models[name]; if(!m){allDone=false;return;} currentResults[name]=m;
      const sEl=document.getElementById('status-'+name);
      if (!sEl) return;
      const elapsed = m.done_time ? (m.done_time - m.start_time) : (now - (m.start_time || now));
      const timeBadge = `<span class="time-badge">${elapsed.toFixed(1)}s</span>`;
      const color = ALL_MODELS[name]?.color || '#888';
      if(m.status==='running'){
        allDone=false;
        const n=(m.tool_calls||[]).length;
        sEl.innerHTML=(n>0?`Cropping (${n}/2)...`:'Querying...') + timeBadge;
        renderLog(name, m);
      } else {
        if(m.coords&&m.coords.length>0){
          sEl.innerHTML=m.coords.map(c=>`<span class="coords-badge" style="background:${color}20;color:${color};border:1px solid ${color}">(${c[0]}, ${c[1]}) px</span>`).join(' ') + timeBadge;
        } else {
          sEl.innerHTML='Done (no coordinates parsed)' + timeBadge;
        }
        renderLog(name, m);
      }
      const tab = document.querySelector(`.tab[data-model="${name}"]`);
      if (tab) {
        const dot = tab.querySelector('.dot');
        const dotHtml = dot ? dot.outerHTML : '';
        if (m.status === 'done') {
          tab.innerHTML = `${dotHtml}${name} <span style="font-size:10px;color:#64748b">${elapsed.toFixed(1)}s</span>`;
        } else {
          tab.innerHTML = `${dotHtml}${name} <span style="font-size:10px;color:#64748b">${elapsed.toFixed(0)}s...</span>`;
        }
      }
    });
    drawPoints();
    if(allDone && queried.length > 0){clearInterval(pollTimer);btn.disabled=false;btn.textContent='Find';}
  },800);
}

// Init: fetch models, build toggles
(async () => {
  const resp = await fetch('/models');
  ALL_MODELS = await resp.json();
  buildToggles(ALL_MODELS);
})();
document.getElementById('prompt').addEventListener('keydown',e=>{if(e.key==='Enter')submitQuery();});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print("Starting Vision Coordinate Finder at http://localhost:5001")
    app.run(port=5001, debug=False)
