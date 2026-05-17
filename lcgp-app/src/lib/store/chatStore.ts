import { create } from "zustand";
import type {
  ChatMessage,
  ConversationSummary,
  MediaItem,
  ToolCall,
} from "../types";
import { chatAPI } from "../api";

interface ChatState {
  conversations: ConversationSummary[];
  activeId: string | null;
  messages: ChatMessage[];
  isStreaming: boolean;
  mediaItems: MediaItem[];
  activeMediaId: string | null;

  loadConversations: () => Promise<void>;
  selectConversation: (id: string) => Promise<void>;
  createConversation: () => Promise<string>;
  deleteConversation: (id: string) => Promise<void>;
  forkConversation: (id: string, atIndex: number) => Promise<string>;
  renameConversation: (id: string, title: string) => Promise<void>;
  sendMessage: (content: string) => Promise<void>;
  abortStream: () => void;
  openMedia: (item: MediaItem) => void;
  closeMedia: (id: string) => void;
  setActiveMedia: (id: string) => void;
}

/**
 * Extract the "code" value from a partially-streamed JSON string like:
 *   {"code": "import numpy\nprint('hello'
 * Returns the unescaped code so far, or null if we can't find it yet.
 */
function extractPartialCode(partial: string): string | null {
  // Look for "code": " or "code":" pattern
  const match = partial.match(/"code"\s*:\s*"/);
  if (!match) return null;
  const start = match.index! + match[0].length;
  // Take everything after the opening quote, unescape JSON string chars
  let raw = partial.slice(start);
  // Remove trailing incomplete escape or closing quote
  if (raw.endsWith('"')) raw = raw.slice(0, -1);
  if (raw.endsWith('"}')) raw = raw.slice(0, -2);
  // Unescape JSON string escapes
  try {
    return JSON.parse('"' + raw + '"');
  } catch {
    // If it fails (incomplete escape at the end), trim the last char and retry
    try {
      return JSON.parse('"' + raw.slice(0, -1) + '"');
    } catch {
      // Just do basic unescaping
      return raw.replace(/\\n/g, "\n").replace(/\\t/g, "\t").replace(/\\"/g, '"').replace(/\\\\/g, "\\");
    }
  }
}

// ── SSE consumer (module-level, operates on store directly) ──────

async function consumeStream(
  response: Response,
  baseMessages: ChatMessage[],
) {
  const store = useChatStore;

  // contentSegments[i] is the text that appears BEFORE tool_calls[i].
  // contentSegments[toolCalls.length] is the text that appears AFTER all tool calls.
  const contentSegments: string[] = [""];
  const toolCalls: ToolCall[] = [];
  const toolOutputLines: string[] = [];
  let toolArgsBuffer = "";

  const updateAssistant = () => {
    store.setState(() => {
      const msgs = [...baseMessages];
      msgs.push({
        role: "assistant",
        content: contentSegments.join("\n"),
        images: [],
        tool_calls: toolCalls.map((tc) => ({ ...tc })),
        timestamp: new Date().toISOString(),
        content_segments: [...contentSegments],
      });
      return { messages: msgs };
    });
  };

  updateAssistant();

  if (!response.body) return;
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";

    for (const part of parts) {
      if (!part.trim()) continue;
      let eventType = "message";
      let dataStr = "";
      for (const line of part.split("\n")) {
        if (line.startsWith("event: ")) eventType = line.slice(7).trim();
        else if (line.startsWith("data: ")) dataStr = line.slice(6);
      }
      if (!dataStr) continue;

      let data: Record<string, unknown>;
      try {
        data = JSON.parse(dataStr);
      } catch {
        continue;
      }

      switch (eventType) {
        case "text":
          // Append to the current (last) content segment
          contentSegments[contentSegments.length - 1] += data.content as string;
          updateAssistant();
          break;

        case "tool_call_start": {
          // Create the tool call entry immediately so input streams live
          const tc: ToolCall = {
            id: data.id as string,
            name: data.name as string,
            input: "",
            output: "",
            images: [],
          };
          toolCalls.push(tc);
          toolOutputLines.length = 0;
          toolArgsBuffer = "";
          updateAssistant();
          break;
        }

        case "tool_call_delta":
          // Stream tool call arguments (code) as they arrive
          toolArgsBuffer += data.content as string;
          // Try to extract partial code from the JSON being built
          if (toolCalls.length > 0) {
            const partial = extractPartialCode(toolArgsBuffer);
            if (partial !== null) {
              toolCalls[toolCalls.length - 1].input = partial;
              updateAssistant();
            }
          }
          break;

        case "tool_call":
          // Final tool call input — update the existing entry
          if (toolCalls.length > 0) {
            toolCalls[toolCalls.length - 1].input = data.input as string;
            updateAssistant();
          }
          break;

        case "tool_output": {
          const line = data.line as string;
          toolOutputLines.push(line);
          if (toolCalls.length > 0) {
            toolCalls[toolCalls.length - 1].output = toolOutputLines.join("\n");
            updateAssistant();
          }
          break;
        }

        case "tool_result": {
          const output = data.output as string;
          const isAsync = output.includes("running in background");
          if (toolCalls.length > 0) {
            const last = toolCalls[toolCalls.length - 1];
            // Only overwrite output if it has real content (not async placeholder)
            // or if we don't have live output already
            if (!isAsync || !last.output) {
              last.output = output;
            }
            last.images = (data.images as string[]) || [];
          }
          toolOutputLines.length = 0;
          toolArgsBuffer = "";
          // Start a new content segment for text after this tool call
          contentSegments.push("");
          updateAssistant();
          break;
        }

        case "error":
          contentSegments[contentSegments.length - 1] +=
            "\n\n**Error:** " + (data.message || "Unknown error");
          updateAssistant();
          break;

        case "done":
        case "abort":
          break;
      }
    }
  }

  store.setState({ isStreaming: false });

  // Reload final state from server
  const { activeId } = store.getState();
  if (activeId) {
    try {
      const conv = await chatAPI.get(activeId);
      store.setState({ messages: conv.messages });
      store.getState().loadConversations().catch(() => {});
    } catch {
      // ignore
    }
  }
}

// ── Store ────────────────────────────────────────────────────────

export const useChatStore = create<ChatState>((set, get) => ({
  conversations: [],
  activeId: null,
  messages: [],
  isStreaming: false,
  mediaItems: [],
  activeMediaId: null,

  loadConversations: async () => {
    const convs = await chatAPI.list();
    set({ conversations: convs });
  },

  selectConversation: async (id: string) => {
    const conv = await chatAPI.get(id);
    set({ activeId: id, messages: conv.messages, mediaItems: [] });

    // Check if there's an active generation to reconnect to
    try {
      const status = await chatAPI.isGenerating(id);
      if (status.generating) {
        set({ isStreaming: true });
        const response = await chatAPI.reconnectStream(id, 0);
        consumeStream(response, conv.messages);
      }
    } catch {
      // no active generation
    }
  },

  createConversation: async () => {
    const conv = await chatAPI.create();
    await get().loadConversations();
    set({ activeId: conv.id, messages: [], mediaItems: [] });
    return conv.id;
  },

  deleteConversation: async (id: string) => {
    await chatAPI.delete(id);
    await get().loadConversations();
    if (get().activeId === id) {
      set({ activeId: null, messages: [], mediaItems: [] });
    }
  },

  forkConversation: async (id: string, atIndex: number) => {
    const conv = await chatAPI.fork(id, atIndex);
    await get().loadConversations();
    set({ activeId: conv.id, messages: conv.messages, mediaItems: [] });
    return conv.id;
  },

  renameConversation: async (id: string, title: string) => {
    await chatAPI.update(id, title);
    await get().loadConversations();
  },

  sendMessage: async (content: string) => {
    let { activeId } = get();
    if (!activeId) {
      activeId = await get().createConversation();
    }

    const userMsg: ChatMessage = {
      role: "user",
      content,
      images: [],
      tool_calls: [],
      timestamp: new Date().toISOString(),
    };
    const baseMessages = [...get().messages, userMsg];
    set({ messages: baseMessages, isStreaming: true });

    try {
      const response = await chatAPI.sendMessage(activeId, content);
      await consumeStream(response, baseMessages);
    } catch (err) {
      console.error("Stream error:", err);
      set({ isStreaming: false });
    }
  },

  abortStream: () => {
    const { activeId } = get();
    if (activeId) chatAPI.abort(activeId);
  },

  openMedia: (item: MediaItem) => {
    set((s) => {
      if (s.mediaItems.find((m) => m.id === item.id)) {
        return { activeMediaId: item.id };
      }
      return {
        mediaItems: [...s.mediaItems, item],
        activeMediaId: item.id,
      };
    });
  },

  closeMedia: (id: string) => {
    set((s) => {
      const filtered = s.mediaItems.filter((m) => m.id !== id);
      return {
        mediaItems: filtered,
        activeMediaId:
          s.activeMediaId === id ? filtered[0]?.id || null : s.activeMediaId,
      };
    });
  },

  setActiveMedia: (id: string) => set({ activeMediaId: id }),
}));
