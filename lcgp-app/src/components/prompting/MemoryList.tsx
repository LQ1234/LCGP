"use client";

import { useState, useRef, useEffect } from "react";
import { Plus, Trash2, Brain } from "lucide-react";
import { useSettingsStore } from "@/lib/store/settingsStore";

export default function MemoryList() {
  const {
    memories,
    selectedMemoryId,
    selectMemory,
    createMemory,
    deleteMemory,
    updateMemory,
  } = useSettingsStore();

  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (editingId && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [editingId]);

  const startRename = (id: string, currentTitle: string) => {
    setEditingId(id);
    setEditTitle(currentTitle);
  };

  const commitRename = () => {
    if (editingId && editTitle.trim()) {
      const mem = memories.find((m) => m.id === editingId);
      if (mem) {
        updateMemory(editingId, { ...mem, title: editTitle.trim() });
      }
    }
    setEditingId(null);
  };

  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center justify-between px-3 py-2 border-b border-border">
        <span className="text-xs font-medium text-text-secondary uppercase tracking-wider">
          Memories
        </span>
        <button
          onClick={() => createMemory()}
          className="p-1 rounded hover:bg-bg-hover text-text-secondary hover:text-accent transition-colors"
          title="Add memory"
        >
          <Plus size={14} />
        </button>
      </div>
      <div className="flex-1 overflow-y-auto">
        {memories.length === 0 && (
          <div className="p-4 text-center text-text-muted text-xs">
            No memories. Add one to provide guidance to the LLM.
          </div>
        )}
        {memories.map((mem) => (
          <div
            key={mem.id}
            onClick={() => selectMemory(mem.id)}
            onDoubleClick={(e) => {
              e.stopPropagation();
              startRename(mem.id, mem.title);
            }}
            className={`group flex items-center gap-2 px-3 py-2 cursor-pointer border-b border-border/50 transition-colors ${
              selectedMemoryId === mem.id
                ? "bg-accent-bg border-l-2 border-l-accent"
                : "hover:bg-bg-hover"
            }`}
          >
            <Brain size={13} className="shrink-0 text-text-muted" />
            <div className="flex-1 min-w-0">
              {editingId === mem.id ? (
                <input
                  ref={inputRef}
                  value={editTitle}
                  onChange={(e) => setEditTitle(e.target.value)}
                  onBlur={commitRename}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") commitRename();
                    if (e.key === "Escape") setEditingId(null);
                  }}
                  onClick={(e) => e.stopPropagation()}
                  className="w-full text-xs bg-bg-tertiary border border-accent rounded px-1 py-0.5 text-text-primary focus:outline-none"
                />
              ) : (
                <>
                  <div className="text-xs truncate">{mem.title}</div>
                  <div className="text-[10px] text-text-muted truncate">
                    {mem.content.slice(0, 60) || "Empty"}
                  </div>
                </>
              )}
            </div>
            <button
              onClick={(e) => {
                e.stopPropagation();
                deleteMemory(mem.id);
              }}
              className="opacity-0 group-hover:opacity-100 p-1 hover:text-danger transition-all"
            >
              <Trash2 size={12} />
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
