"use client";

import { useEffect, useState, useRef } from "react";
import {
  Plus,
  Trash2,
  GitBranch,
  MessageSquare,
} from "lucide-react";
import { useChatStore } from "@/lib/store/chatStore";

export default function ConversationList() {
  const {
    conversations,
    activeId,
    loadConversations,
    selectConversation,
    createConversation,
    deleteConversation,
    renameConversation,
  } = useChatStore();

  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    loadConversations().catch(() => {});
  }, [loadConversations]);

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
      renameConversation(editingId, editTitle.trim());
    }
    setEditingId(null);
  };

  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center justify-between px-3 py-2 border-b border-border">
        <span className="text-xs font-medium text-text-secondary uppercase tracking-wider">
          Conversations
        </span>
        <button
          onClick={() => createConversation()}
          className="p-1 rounded hover:bg-bg-hover text-text-secondary hover:text-accent transition-colors"
          title="New conversation"
        >
          <Plus size={14} />
        </button>
      </div>
      <div className="flex-1 overflow-y-auto">
        {conversations.length === 0 && (
          <div className="p-4 text-center text-text-muted text-xs">
            No conversations yet
          </div>
        )}
        {conversations.map((conv) => (
          <div
            key={conv.id}
            onClick={() => selectConversation(conv.id)}
            onDoubleClick={(e) => {
              e.stopPropagation();
              startRename(conv.id, conv.title);
            }}
            className={`group flex items-center gap-2 px-3 py-2 cursor-pointer border-b border-border/50 transition-colors ${
              activeId === conv.id
                ? "bg-accent-bg border-l-2 border-l-accent"
                : "hover:bg-bg-hover"
            }`}
          >
            <MessageSquare size={13} className="shrink-0 text-text-muted" />
            <div className="flex-1 min-w-0">
              {editingId === conv.id ? (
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
                  <div className="text-xs truncate text-text-primary">
                    {conv.title}
                  </div>
                  <div className="text-[10px] text-text-muted">
                    {conv.message_count} messages
                    {conv.forked_from && (
                      <GitBranch size={10} className="inline ml-1" />
                    )}
                  </div>
                </>
              )}
            </div>
            <button
              onClick={(e) => {
                e.stopPropagation();
                deleteConversation(conv.id);
              }}
              className="opacity-0 group-hover:opacity-100 p-1 hover:text-danger transition-all"
              title="Delete"
            >
              <Trash2 size={12} />
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
