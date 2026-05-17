"use client";

import { useEffect, useState } from "react";
import {
  Panel,
  Group,
  Separator,
} from "react-resizable-panels";
import { useSettingsStore } from "@/lib/store/settingsStore";
import LLMSettings from "./LLMSettings";
import MemoryList from "./MemoryList";
import MemoryEditor from "./MemoryEditor";
import SystemPromptEditor from "./SystemPromptEditor";

export default function PromptingView() {
  const { loadSettings, loadMemories, loadSystemPrompt } = useSettingsStore();
  const [rightTab, setRightTab] = useState<"memories" | "system">("memories");

  useEffect(() => {
    loadSettings().catch(() => {});
    loadMemories().catch(() => {});
    loadSystemPrompt().catch(() => {});
  }, [loadSettings, loadMemories, loadSystemPrompt]);

  return (
    <Group orientation="horizontal" className="h-full">
      {/* Left: Settings */}
      <Panel defaultSize={30} minSize={20}>
        <div className="h-full bg-bg-secondary border-r border-border overflow-y-auto">
          <LLMSettings />
        </div>
      </Panel>

      <Separator />

      {/* Right: Memories / System Prompt */}
      <Panel defaultSize={70} minSize={40}>
        <div className="flex flex-col h-full">
          {/* Sub-tabs */}
          <div className="flex items-center gap-1 px-3 py-2 border-b border-border bg-bg-secondary shrink-0">
            <button
              onClick={() => setRightTab("memories")}
              className={`px-3 py-1 rounded text-xs font-medium transition-colors ${
                rightTab === "memories"
                  ? "bg-accent-bg text-accent"
                  : "text-text-secondary hover:text-text-primary hover:bg-bg-hover"
              }`}
            >
              Memories
            </button>
            <button
              onClick={() => setRightTab("system")}
              className={`px-3 py-1 rounded text-xs font-medium transition-colors ${
                rightTab === "system"
                  ? "bg-accent-bg text-accent"
                  : "text-text-secondary hover:text-text-primary hover:bg-bg-hover"
              }`}
            >
              System Prompt
            </button>
          </div>

          {/* Content */}
          <div className="flex-1 min-h-0">
            {rightTab === "memories" ? (
              <Group orientation="horizontal" className="h-full">
                <Panel defaultSize={30} minSize={15}>
                  <div className="h-full border-r border-border bg-bg-secondary">
                    <MemoryList />
                  </div>
                </Panel>
                <Separator />
                <Panel defaultSize={70} minSize={30}>
                  <MemoryEditor />
                </Panel>
              </Group>
            ) : (
              <SystemPromptEditor />
            )}
          </div>
        </div>
      </Panel>
    </Group>
  );
}
