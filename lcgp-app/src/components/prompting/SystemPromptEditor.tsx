"use client";

import { useCallback, useRef } from "react";
import dynamic from "next/dynamic";
import { RotateCcw } from "lucide-react";
import { useSettingsStore } from "@/lib/store/settingsStore";

const MonacoEditor = dynamic(() => import("@monaco-editor/react"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-full flex items-center justify-center text-text-muted text-sm">
      Loading editor...
    </div>
  ),
});

export default function SystemPromptEditor() {
  const {
    customPrompt,
    defaultPrompt,
    isCustomPrompt,
    setCustomPrompt,
    resetPrompt,
  } = useSettingsStore();
  const debounceRef = useRef<ReturnType<typeof setTimeout>>(undefined);

  const value = isCustomPrompt ? customPrompt || "" : defaultPrompt;

  const handleChange = useCallback(
    (val: string | undefined) => {
      clearTimeout(debounceRef.current);
      debounceRef.current = setTimeout(() => {
        setCustomPrompt(val || "");
      }, 1000);
    },
    [setCustomPrompt]
  );

  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center justify-between px-3 py-2 border-b border-border shrink-0">
        <div className="flex items-center gap-2">
          <span className="text-xs text-text-secondary">
            {isCustomPrompt ? "Custom prompt" : "Default prompt"}
          </span>
          {isCustomPrompt && (
            <span className="px-1.5 py-0.5 text-[10px] bg-warning/20 text-warning rounded">
              Modified
            </span>
          )}
        </div>
        {isCustomPrompt && (
          <button
            onClick={() => {
              if (confirm("Reset to default system prompt?")) {
                resetPrompt();
              }
            }}
            className="flex items-center gap-1 px-2 py-1 text-xs text-text-secondary hover:text-warning rounded hover:bg-bg-hover transition-colors"
          >
            <RotateCcw size={12} />
            Reset to Default
          </button>
        )}
      </div>
      <div className="flex-1 min-h-0">
        <MonacoEditor
          defaultLanguage="markdown"
          value={value}
          onChange={handleChange}
          theme="vs-dark"
          options={{
            minimap: { enabled: false },
            fontSize: 13,
            wordWrap: "on",
            scrollBeyondLastLine: false,
            padding: { top: 12 },
            readOnly: false,
          }}
        />
      </div>
    </div>
  );
}
