const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

async function fetchJSON<T>(path: string, options?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...options?.headers,
      },
    });
  } catch {
    throw new Error(`Cannot connect to backend at ${API_BASE}. Is the server running?`);
  }
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API error ${res.status}: ${text}`);
  }
  return res.json();
}

// ── Settings ─────────────────────────────────────────────────────

import type {
  Settings,
  Memory,
  ConversationSummary,
  Conversation,
  CalibrationRoutine,
} from "./types";

export const settingsAPI = {
  get: () => fetchJSON<Settings>("/api/settings"),
  update: (s: Settings) =>
    fetchJSON<Settings>("/api/settings", {
      method: "PUT",
      body: JSON.stringify(s),
    }),
};

export const memoriesAPI = {
  list: () => fetchJSON<Memory[]>("/api/memories"),
  create: (m?: Partial<Memory>) =>
    fetchJSON<Memory>("/api/memories", {
      method: "POST",
      body: JSON.stringify(m || {}),
    }),
  update: (id: string, m: Memory) =>
    fetchJSON<Memory>(`/api/memories/${id}`, {
      method: "PUT",
      body: JSON.stringify(m),
    }),
  delete: (id: string) =>
    fetchJSON<{ ok: boolean }>(`/api/memories/${id}`, { method: "DELETE" }),
};

export const systemPromptAPI = {
  getRendered: () =>
    fetchJSON<{ rendered: string; default: string }>("/api/system-prompt"),
  getCustom: () =>
    fetchJSON<{ content: string | null; is_custom: boolean }>(
      "/api/system-prompt/custom"
    ),
  setCustom: (content: string) =>
    fetchJSON<{ ok: boolean }>("/api/system-prompt/custom", {
      method: "PUT",
      body: JSON.stringify({ content }),
    }),
  reset: () =>
    fetchJSON<{ ok: boolean }>("/api/system-prompt/custom", {
      method: "DELETE",
    }),
};

// ── Chat ─────────────────────────────────────────────────────────

export const chatAPI = {
  list: () => fetchJSON<ConversationSummary[]>("/api/chats"),
  create: () =>
    fetchJSON<Conversation>("/api/chats", { method: "POST" }),
  get: (id: string) => fetchJSON<Conversation>(`/api/chats/${id}`),
  update: (id: string, title: string) =>
    fetchJSON<Conversation>(`/api/chats/${id}`, {
      method: "PUT",
      body: JSON.stringify({ title }),
    }),
  delete: (id: string) =>
    fetchJSON<{ ok: boolean }>(`/api/chats/${id}`, { method: "DELETE" }),
  fork: (id: string, atIndex: number) =>
    fetchJSON<Conversation>(`/api/chats/${id}/fork`, {
      method: "POST",
      body: JSON.stringify({ at_index: atIndex }),
    }),
  abort: (id: string) =>
    fetchJSON<{ ok: boolean }>(`/api/chats/${id}/abort`, { method: "POST" }),
  sendMessage: (id: string, content: string) =>
    fetch(`${API_BASE}/api/chats/${id}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content }),
    }),
  reconnectStream: (id: string, fromEvent: number) =>
    fetch(`${API_BASE}/api/chats/${id}/stream?from_event=${fromEvent}`),
  isGenerating: (id: string) =>
    fetchJSON<{ generating: boolean; event_count: number }>(
      `/api/chats/${id}/generating`
    ),
  interpreterStatus: (id: string) =>
    fetchJSON<{ running: boolean; executing: boolean }>(
      `/api/chats/${id}/interpreter`
    ),
  restartInterpreter: (id: string) =>
    fetchJSON<{ ok: boolean }>(`/api/chats/${id}/interpreter/restart`, {
      method: "POST",
    }),
};

// ── MCP ──────────────────────────────────────────────────────────

export const mcpAPI = {
  status: () =>
    fetchJSON<{
      python_path: string;
      project_root: string;
      mcp_installed: boolean;
      command: string[];
      config_snippet: Record<string, unknown>;
      tools: { name: string; description: string }[];
      claude_desktop_config_path_macos: string;
      claude_code_config_path: string;
    }>("/api/mcp/status"),
};

// ── Wrist camera ─────────────────────────────────────────────────

export const wristAPI = {
  status: () =>
    fetchJSON<{
      available: boolean;
      device_index: number | null;
      config: Record<string, unknown>;
    }>("/api/wrist/status"),
  updateConfig: (cfg: Record<string, unknown>) =>
    fetchJSON<{ ok: boolean; config: Record<string, unknown> }>(
      "/api/wrist/config",
      { method: "PUT", body: JSON.stringify(cfg) }
    ),
};

export const wristStreamURL = `${API_BASE}/api/wrist/stream`;

// ── Calibration ──────────────────────────────────────────────────

export const calibrationAPI = {
  routines: () => fetchJSON<CalibrationRoutine[]>("/api/calibration/routines"),
  run: (routineId: string, params: Record<string, string>) =>
    fetchJSON<{ ok: boolean; pid?: number }>("/api/calibration/run", {
      method: "POST",
      body: JSON.stringify({ routine_id: routineId, params }),
    }),
  abort: () =>
    fetchJSON<{ ok: boolean }>("/api/calibration/abort", { method: "POST" }),
  status: () =>
    fetchJSON<{ running: boolean; routine_id: string | null; pid: number | null }>(
      "/api/calibration/status"
    ),
};

// ── Files ────────────────────────────────────────────────────────

export function fileURL(path: string): string {
  if (path.startsWith("http")) return path;
  const encoded = encodeURIComponent(path);
  return `${API_BASE}/api/files/${encoded}`;
}

export const cameraStreamURL = `${API_BASE}/api/camera/stream`;
