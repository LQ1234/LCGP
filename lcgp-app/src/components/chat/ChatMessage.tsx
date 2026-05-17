"use client";

import { useState, useRef, useEffect } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  User,
  Bot,
  ChevronDown,
  ChevronRight,
  Code,
  Image as ImageIcon,
  Loader2,
} from "lucide-react";
import type { ChatMessage as ChatMsgType, MediaItem } from "@/lib/types";
import { fileURL } from "@/lib/api";

interface Props {
  message: ChatMsgType;
  onOpenMedia: (item: MediaItem) => void;
}

function ToolCallBlock({
  tc,
  onOpenMedia,
  isLast,
}: {
  tc: ChatMsgType["tool_calls"][0];
  onOpenMedia: (item: MediaItem) => void;
  isLast: boolean;
}) {
  const [userToggled, setUserToggled] = useState<boolean | null>(null);
  const outputEndRef = useRef<HTMLDivElement>(null);

  // Auto-open if it's the last (active) tool call, unless user explicitly closed it
  const isOpen = userToggled !== null ? userToggled : isLast;
  const Icon = isOpen ? ChevronDown : ChevronRight;

  // Auto-scroll output as it streams in
  useEffect(() => {
    if (isOpen && isLast && outputEndRef.current) {
      outputEndRef.current.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [tc.output, isOpen, isLast]);

  return (
    <div className="border border-border rounded-md my-2 overflow-hidden">
      <button
        onClick={() => setUserToggled(isOpen ? false : true)}
        className="flex items-center gap-2 w-full px-3 py-1.5 text-xs bg-bg-tertiary hover:bg-bg-hover transition-colors text-text-secondary"
      >
        <Icon size={12} />
        <Code size={12} />
        <span className="font-mono">{tc.name}</span>
        {isLast && !tc.output && tc.input && (
          <Loader2 size={10} className="ml-auto animate-spin text-accent" />
        )}
      </button>
      {isOpen && (
        <div className="border-t border-border">
          {tc.input && (
            <div className="p-3 bg-bg-primary">
              <div className="text-xs text-text-muted mb-1">Input:</div>
              <pre className="text-xs font-mono text-text-primary whitespace-pre-wrap break-words overflow-x-auto">
                {tc.input}
              </pre>
            </div>
          )}
          {tc.output && (
            <div className="p-3 border-t border-border bg-bg-primary">
              <div className="text-xs text-text-muted mb-1">Output:</div>
              <pre className="text-xs font-mono text-text-secondary whitespace-pre-wrap break-words max-h-80 overflow-y-auto">
                {tc.output}
                <div ref={outputEndRef} />
              </pre>
            </div>
          )}
          {tc.images.length > 0 && (
            <div className="p-3 border-t border-border bg-bg-primary flex flex-wrap gap-2">
              {tc.images.map((img, i) => {
                const isPointCloud = img.endsWith(".ply");
                return (
                  <button
                    key={i}
                    onClick={() =>
                      onOpenMedia({
                        id: img,
                        type: isPointCloud ? "pointcloud" : "image",
                        path: img,
                        title: img.split("/").pop() || `File ${i}`,
                      })
                    }
                    className="flex items-center gap-1 px-2 py-1 text-xs bg-accent-bg text-accent rounded hover:bg-accent/20 transition-colors"
                  >
                    <ImageIcon size={12} />
                    {img.split("/").pop()}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function ChatMessage({ message, onOpenMedia }: Props) {
  const isUser = message.role === "user";

  // Parse inline media links like <path/to/file.png>
  const renderContent = (text: string) => {
    const parts = text.split(/(<[^>]+\.(?:png|jpg|jpeg|ply)>)/gi);
    return parts.map((part, i) => {
      const match = part.match(/^<(.+\.(?:png|jpg|jpeg|ply))>$/i);
      if (match) {
        const path = match[1];
        const isPointCloud = path.endsWith(".ply");
        return (
          <button
            key={i}
            onClick={() =>
              onOpenMedia({
                id: path,
                type: isPointCloud ? "pointcloud" : "image",
                path,
                title: path.split("/").pop() || "File",
              })
            }
            className="inline-flex items-center gap-1 px-1.5 py-0.5 text-xs bg-accent-bg text-accent rounded hover:bg-accent/20 transition-colors mx-0.5"
          >
            <ImageIcon size={10} />
            {path.split("/").pop()}
          </button>
        );
      }
      return (
        <ReactMarkdown key={i} remarkPlugins={[remarkGfm]}>
          {part}
        </ReactMarkdown>
      );
    });
  };

  return (
    <div
      className={`flex gap-3 px-4 py-3 ${
        isUser ? "bg-bg-secondary/50" : ""
      }`}
    >
      {/* Avatar */}
      <div
        className={`shrink-0 w-7 h-7 rounded-full flex items-center justify-center ${
          isUser ? "bg-accent-bg" : "bg-success/15"
        }`}
      >
        {isUser ? (
          <User size={14} className="text-accent" />
        ) : (
          <Bot size={14} className="text-success" />
        )}
      </div>

      {/* Content */}
      <div className="flex-1 min-w-0">
        <div className="text-xs font-medium text-text-muted mb-1">
          {isUser ? "You" : "Assistant"}
        </div>

        {/* Camera capture thumbnails */}
        {isUser && message.images.length > 0 && (
          <div className="flex gap-2 mb-2">
            {message.images.map((img, i) => (
              <button
                key={i}
                onClick={() =>
                  onOpenMedia({
                    id: img,
                    type: "image",
                    path: img,
                    title: "Camera Capture",
                  })
                }
                className="relative w-20 h-15 rounded overflow-hidden border border-border hover:border-accent transition-colors"
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={fileURL(img)}
                  alt="Capture"
                  className="w-full h-full object-cover"
                />
              </button>
            ))}
          </div>
        )}

        {/* Interleaved content segments and tool calls */}
        {message.content_segments && message.content_segments.length > 0 ? (
          <>
            {message.tool_calls.map((tc, i) => (
              <div key={tc.id || i}>
                {message.content_segments![i] && (
                  <div className="markdown-body text-sm">
                    {renderContent(message.content_segments![i])}
                  </div>
                )}
                <ToolCallBlock tc={tc} onOpenMedia={onOpenMedia} isLast={i === message.tool_calls.length - 1} />
              </div>
            ))}
            {/* Trailing text after all tool calls */}
            {message.content_segments![message.tool_calls.length] && (
              <div className="markdown-body text-sm">
                {renderContent(message.content_segments![message.tool_calls.length])}
              </div>
            )}
          </>
        ) : (
          <>
            {/* Fallback for persisted messages without segments */}
            {message.content && (
              <div className="markdown-body text-sm">
                {renderContent(message.content)}
              </div>
            )}
            {message.tool_calls.map((tc, i) => (
              <ToolCallBlock key={tc.id || i} tc={tc} onOpenMedia={onOpenMedia} isLast={i === message.tool_calls.length - 1} />
            ))}
          </>
        )}
      </div>
    </div>
  );
}
