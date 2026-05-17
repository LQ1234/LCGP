"""Settings and memories persistence."""

from __future__ import annotations

import os
from datetime import datetime

import yaml
from fastapi import APIRouter, HTTPException

from .models import Memory, Settings, new_id

router = APIRouter(prefix="/api", tags=["settings"])

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")
SETTINGS_PATH = os.path.join(DATA_DIR, "settings.yaml")
MEMORIES_DIR = os.path.join(DATA_DIR, "memories")
CUSTOM_PROMPT_PATH = os.path.join(DATA_DIR, "system_prompt_custom.md")


def _ensure_dirs():
    os.makedirs(MEMORIES_DIR, exist_ok=True)


# ── Settings ──────────────────────────────────────────────────────

def load_settings() -> Settings:
    if os.path.exists(SETTINGS_PATH):
        with open(SETTINGS_PATH) as f:
            data = yaml.safe_load(f) or {}
        return Settings(**data)
    return Settings()


def save_settings(settings: Settings):
    os.makedirs(os.path.dirname(SETTINGS_PATH), exist_ok=True)
    with open(SETTINGS_PATH, "w") as f:
        yaml.dump(settings.model_dump(), f, default_flow_style=False)


@router.get("/settings")
async def get_settings():
    return load_settings()


@router.put("/settings")
async def update_settings(settings: Settings):
    save_settings(settings)
    return settings


# ── Memories ──────────────────────────────────────────────────────

def _memory_path(mem_id: str) -> str:
    return os.path.join(MEMORIES_DIR, f"{mem_id}.yaml")


def load_all_memories() -> list[Memory]:
    _ensure_dirs()
    memories = []
    for fname in sorted(os.listdir(MEMORIES_DIR)):
        if not fname.endswith(".yaml"):
            continue
        with open(os.path.join(MEMORIES_DIR, fname)) as f:
            data = yaml.safe_load(f) or {}
        memories.append(Memory(**data))
    return memories


def save_memory(mem: Memory):
    _ensure_dirs()
    with open(_memory_path(mem.id), "w") as f:
        yaml.dump(mem.model_dump(), f, default_flow_style=False)


@router.get("/memories")
async def list_memories():
    return load_all_memories()


@router.post("/memories")
async def create_memory(mem: Memory | None = None):
    if mem is None:
        mem = Memory()
    if not mem.id:
        mem.id = new_id()
    save_memory(mem)
    return mem


@router.put("/memories/{mem_id}")
async def update_memory(mem_id: str, mem: Memory):
    if not os.path.exists(_memory_path(mem_id)):
        raise HTTPException(404, "Memory not found")
    mem.id = mem_id
    mem.updated_at = datetime.now().isoformat()
    save_memory(mem)
    return mem


@router.delete("/memories/{mem_id}")
async def delete_memory(mem_id: str):
    path = _memory_path(mem_id)
    if os.path.exists(path):
        os.remove(path)
    return {"ok": True}


# ── System prompt ────────────────────────────────────────────────

@router.get("/system-prompt/custom")
async def get_custom_prompt():
    if os.path.exists(CUSTOM_PROMPT_PATH):
        with open(CUSTOM_PROMPT_PATH) as f:
            return {"content": f.read(), "is_custom": True}
    return {"content": None, "is_custom": False}


@router.put("/system-prompt/custom")
async def set_custom_prompt(body: dict):
    content = body.get("content", "")
    os.makedirs(os.path.dirname(CUSTOM_PROMPT_PATH), exist_ok=True)
    with open(CUSTOM_PROMPT_PATH, "w") as f:
        f.write(content)
    return {"ok": True}


@router.delete("/system-prompt/custom")
async def reset_prompt():
    if os.path.exists(CUSTOM_PROMPT_PATH):
        os.remove(CUSTOM_PROMPT_PATH)
    return {"ok": True}
