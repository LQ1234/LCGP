"""Pydantic models for the LCGP server API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


def new_id() -> str:
    return uuid.uuid4().hex[:12]


# ── Settings ──────────────────────────────────────────────────────

class Settings(BaseModel):
    model: str = "gpt-5.4"
    thinking: str = "medium"  # none, low, medium, high
    temperature: float = 0.7
    max_tokens: int = 4096


# ── Memories ──────────────────────────────────────────────────────

class Memory(BaseModel):
    id: str = Field(default_factory=new_id)
    title: str = "New Memory"
    content: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())


# ── Chat ──────────────────────────────────────────────────────────

class ToolCall(BaseModel):
    id: str = ""
    name: str = ""
    input: str = ""
    output: str = ""
    images: list[str] = Field(default_factory=list)


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant" | "system"
    content: str = ""
    images: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class Conversation(BaseModel):
    id: str = Field(default_factory=new_id)
    title: str = "New Chat"
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    forked_from: str | None = None
    messages: list[ChatMessage] = Field(default_factory=list)


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: str
    forked_from: str | None = None
    message_count: int = 0


# ── Chat requests ────────────────────────────────────────────────

class SendMessageRequest(BaseModel):
    content: str


class ForkRequest(BaseModel):
    at_index: int


class UpdateConversationRequest(BaseModel):
    title: str | None = None


# ── Calibration ───────────────────────────────────────────────────

class RoutineParam(BaseModel):
    name: str
    label: str
    default: str = ""
    type: str = "text"  # text, select, checkbox


class CalibrationRoutine(BaseModel):
    id: str
    name: str
    description: str
    params: list[RoutineParam] = Field(default_factory=list)


class RunRoutineRequest(BaseModel):
    routine_id: str
    params: dict[str, str] = Field(default_factory=dict)
