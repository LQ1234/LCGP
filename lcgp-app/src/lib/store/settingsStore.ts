import { create } from "zustand";
import type { Memory, Settings } from "../types";
import { memoriesAPI, settingsAPI, systemPromptAPI } from "../api";

interface SettingsState {
  settings: Settings;
  memories: Memory[];
  selectedMemoryId: string | null;
  customPrompt: string | null;
  defaultPrompt: string;
  isCustomPrompt: boolean;

  loadSettings: () => Promise<void>;
  updateSettings: (s: Partial<Settings>) => Promise<void>;
  loadMemories: () => Promise<void>;
  createMemory: () => Promise<void>;
  updateMemory: (id: string, m: Memory) => Promise<void>;
  deleteMemory: (id: string) => Promise<void>;
  selectMemory: (id: string | null) => void;
  loadSystemPrompt: () => Promise<void>;
  setCustomPrompt: (content: string) => Promise<void>;
  resetPrompt: () => Promise<void>;
}

export const useSettingsStore = create<SettingsState>((set, get) => ({
  settings: {
    model: "gpt-5.4",
    thinking: "medium",
    temperature: 0.7,
    max_tokens: 4096,
  },
  memories: [],
  selectedMemoryId: null,
  customPrompt: null,
  defaultPrompt: "",
  isCustomPrompt: false,

  loadSettings: async () => {
    const s = await settingsAPI.get();
    set({ settings: s });
  },

  updateSettings: async (partial) => {
    const current = get().settings;
    const updated = { ...current, ...partial };
    set({ settings: updated });
    await settingsAPI.update(updated);
  },

  loadMemories: async () => {
    const mems = await memoriesAPI.list();
    set({ memories: mems });
  },

  createMemory: async () => {
    const mem = await memoriesAPI.create();
    await get().loadMemories();
    set({ selectedMemoryId: mem.id });
  },

  updateMemory: async (id, m) => {
    await memoriesAPI.update(id, m);
    await get().loadMemories();
  },

  deleteMemory: async (id) => {
    await memoriesAPI.delete(id);
    await get().loadMemories();
    if (get().selectedMemoryId === id) {
      set({ selectedMemoryId: null });
    }
  },

  selectMemory: (id) => set({ selectedMemoryId: id }),

  loadSystemPrompt: async () => {
    const [rendered, custom] = await Promise.all([
      systemPromptAPI.getRendered(),
      systemPromptAPI.getCustom(),
    ]);
    set({
      defaultPrompt: rendered.default,
      customPrompt: custom.content,
      isCustomPrompt: custom.is_custom,
    });
  },

  setCustomPrompt: async (content) => {
    await systemPromptAPI.setCustom(content);
    set({ customPrompt: content, isCustomPrompt: true });
  },

  resetPrompt: async () => {
    await systemPromptAPI.reset();
    set({ customPrompt: null, isCustomPrompt: false });
  },
}));
