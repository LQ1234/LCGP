"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import dynamic from "next/dynamic";
import { useSettingsStore } from "@/lib/store/settingsStore";

const MonacoEditor = dynamic(() => import("@monaco-editor/react"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-full flex items-center justify-center text-text-muted text-sm">
      Loading editor...
    </div>
  ),
});

export default function MemoryEditor() {
  const { memories, selectedMemoryId, updateMemory } = useSettingsStore();
  const memory = memories.find((m) => m.id === selectedMemoryId);
  const [title, setTitle] = useState("");
  const [content, setContent] = useState("");
  const debounceRef = useRef<ReturnType<typeof setTimeout>>(undefined);

  useEffect(() => {
    if (memory) {
      setTitle(memory.title);
      setContent(memory.content);
    }
  }, [memory]);

  const saveDebounced = useCallback(
    (newTitle: string, newContent: string) => {
      if (!memory) return;
      clearTimeout(debounceRef.current);
      debounceRef.current = setTimeout(() => {
        updateMemory(memory.id, {
          ...memory,
          title: newTitle,
          content: newContent,
        });
      }, 500);
    },
    [memory, updateMemory]
  );

  if (!memory) {
    return (
      <div className="h-full flex items-center justify-center text-text-muted text-sm">
        Select a memory to edit
      </div>
    );
  }

  return (
    <div className="flex flex-col h-full">
      {/* Title */}
      <div className="px-3 py-2 border-b border-border shrink-0">
        <input
          value={title}
          onChange={(e) => {
            setTitle(e.target.value);
            saveDebounced(e.target.value, content);
          }}
          className="w-full bg-transparent text-sm font-medium text-text-primary focus:outline-none"
          placeholder="Memory title"
        />
      </div>
      {/* Editor */}
      <div className="flex-1 min-h-0">
        <MonacoEditor
          defaultLanguage="markdown"
          value={content}
          onChange={(val) => {
            const v = val || "";
            setContent(v);
            saveDebounced(title, v);
          }}
          theme="vs-dark"
          options={{
            minimap: { enabled: false },
            fontSize: 13,
            lineNumbers: "off",
            wordWrap: "on",
            scrollBeyondLastLine: false,
            padding: { top: 12 },
          }}
        />
      </div>
    </div>
  );
}
