import { create } from "zustand";
import type { CalibrationRoutine, MediaItem } from "../types";
import { calibrationAPI } from "../api";

interface CalibrationState {
  routines: CalibrationRoutine[];
  isRunning: boolean;
  runningRoutineId: string | null;
  params: Record<string, Record<string, string>>;
  mediaItems: MediaItem[];
  activeMediaId: string | null;

  loadRoutines: () => Promise<void>;
  setParam: (routineId: string, name: string, value: string) => void;
  runRoutine: (routineId: string) => Promise<void>;
  abortRoutine: () => Promise<void>;
  checkStatus: () => Promise<void>;
  openMedia: (item: MediaItem) => void;
  closeMedia: (id: string) => void;
  setActiveMedia: (id: string) => void;
}

export const useCalibrationStore = create<CalibrationState>((set, get) => ({
  routines: [],
  isRunning: false,
  runningRoutineId: null,
  params: {},
  mediaItems: [],
  activeMediaId: null,

  loadRoutines: async () => {
    const routines = await calibrationAPI.routines();
    const params: Record<string, Record<string, string>> = {};
    for (const r of routines) {
      params[r.id] = {};
      for (const p of r.params) {
        params[r.id][p.name] = p.default;
      }
    }
    set({ routines, params });
  },

  setParam: (routineId, name, value) => {
    set((s) => ({
      params: {
        ...s.params,
        [routineId]: { ...s.params[routineId], [name]: value },
      },
    }));
  },

  runRoutine: async (routineId) => {
    const params = get().params[routineId] || {};
    const result = await calibrationAPI.run(routineId, params);
    if (result.ok) {
      set({ isRunning: true, runningRoutineId: routineId });
    }
  },

  abortRoutine: async () => {
    await calibrationAPI.abort();
    set({ isRunning: false, runningRoutineId: null });
  },

  checkStatus: async () => {
    const status = await calibrationAPI.status();
    set({
      isRunning: status.running,
      runningRoutineId: status.routine_id,
    });
  },

  openMedia: (item) => {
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

  closeMedia: (id) => {
    set((s) => {
      const filtered = s.mediaItems.filter((m) => m.id !== id);
      return {
        mediaItems: filtered,
        activeMediaId:
          s.activeMediaId === id ? filtered[0]?.id || null : s.activeMediaId,
      };
    });
  },

  setActiveMedia: (id) => set({ activeMediaId: id }),
}));
