"use client";

import { useSettingsStore } from "@/lib/store/settingsStore";

const MODELS = [
  { value: "gpt-5.4", label: "GPT-5.4" },
  { value: "claude-4.6", label: "Claude Opus 4.6" },
  { value: "claude-sonnet-4.6", label: "Claude Sonnet 4.6" },
];

const THINKING_LEVELS = [
  { value: "none", label: "None" },
  { value: "low", label: "Low" },
  { value: "medium", label: "Medium" },
  { value: "high", label: "High" },
];

export default function LLMSettings() {
  const { settings, updateSettings } = useSettingsStore();

  return (
    <div className="p-4 space-y-5">
      <h2 className="text-sm font-semibold text-text-primary">LLM Settings</h2>

      {/* Model */}
      <div>
        <label className="block text-xs text-text-secondary mb-1.5">
          Model
        </label>
        <select
          value={settings.model}
          onChange={(e) => updateSettings({ model: e.target.value })}
          className="w-full bg-bg-tertiary border border-border rounded px-3 py-1.5 text-sm text-text-primary focus:outline-none focus:border-accent"
        >
          {MODELS.map((m) => (
            <option key={m.value} value={m.value}>
              {m.label}
            </option>
          ))}
        </select>
      </div>

      {/* Thinking */}
      <div>
        <label className="block text-xs text-text-secondary mb-1.5">
          Thinking Level
        </label>
        <select
          value={settings.thinking}
          onChange={(e) => updateSettings({ thinking: e.target.value })}
          className="w-full bg-bg-tertiary border border-border rounded px-3 py-1.5 text-sm text-text-primary focus:outline-none focus:border-accent"
        >
          {THINKING_LEVELS.map((t) => (
            <option key={t.value} value={t.value}>
              {t.label}
            </option>
          ))}
        </select>
      </div>

      {/* Temperature */}
      <div>
        <label className="block text-xs text-text-secondary mb-1.5">
          Temperature: {settings.temperature.toFixed(2)}
        </label>
        <input
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={settings.temperature}
          onChange={(e) =>
            updateSettings({ temperature: parseFloat(e.target.value) })
          }
          className="w-full accent-accent"
        />
        <div className="flex justify-between text-[10px] text-text-muted">
          <span>Precise</span>
          <span>Creative</span>
        </div>
      </div>

      {/* Max tokens */}
      <div>
        <label className="block text-xs text-text-secondary mb-1.5">
          Max Tokens
        </label>
        <input
          type="number"
          min={256}
          max={32768}
          step={256}
          value={settings.max_tokens}
          onChange={(e) =>
            updateSettings({ max_tokens: parseInt(e.target.value) || 4096 })
          }
          className="w-full bg-bg-tertiary border border-border rounded px-3 py-1.5 text-sm text-text-primary focus:outline-none focus:border-accent"
        />
      </div>
    </div>
  );
}
