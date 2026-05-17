"use client";

import { useEffect, useRef } from "react";
import {
  Panel,
  Group,
  Separator,
} from "react-resizable-panels";
import { useChatStore } from "@/lib/store/chatStore";
import MediaTabs from "@/components/media/MediaTabs";
import ChatMessage from "./ChatMessage";
import ChatInput from "./ChatInput";
import ConversationList from "./ConversationList";
import InterpreterBar from "./InterpreterBar";
import { Loader2 } from "lucide-react";

export default function ChatView() {
  const {
    activeId,
    messages,
    isStreaming,
    mediaItems,
    activeMediaId,
    sendMessage,
    abortStream,
    openMedia,
    closeMedia,
    setActiveMedia,
  } = useChatStore();

  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  return (
    <Group orientation="horizontal" className="h-full">
      {/* Left panel: Media (with camera tab) + Conversations */}
      <Panel defaultSize={35} minSize={20}>
        <Group orientation="vertical" className="h-full">
          {/* Media viewer with camera as first tab */}
          <Panel defaultSize={60} minSize={20}>
            <div className="h-full border-b border-border bg-bg-secondary">
              <MediaTabs
                items={mediaItems}
                activeId={activeMediaId}
                onSelect={setActiveMedia}
                onClose={closeMedia}
                showCamera
              />
            </div>
          </Panel>
          <Separator />

          {/* Conversations list */}
          <Panel defaultSize={40} minSize={15}>
            <div className="h-full bg-bg-secondary">
              <ConversationList />
            </div>
          </Panel>
        </Group>
      </Panel>

      <Separator />

      {/* Right panel: Chat */}
      <Panel defaultSize={65} minSize={30}>
        <div className="flex flex-col h-full">
          {/* Interpreter status bar */}
          <InterpreterBar />

          {/* Messages */}
          <div className="flex-1 overflow-y-auto">
            {!activeId && messages.length === 0 && (
              <div className="h-full flex flex-col items-center justify-center text-text-muted">
                <div className="text-lg font-medium mb-2">LCGP Robot Control</div>
                <div className="text-sm">
                  Start a conversation to control the robot via code
                </div>
              </div>
            )}
            {messages.map((msg, i) => (
              <ChatMessage
                key={i}
                message={msg}
                onOpenMedia={openMedia}
              />
            ))}
            {isStreaming && (
              <div className="flex items-center gap-2 px-4 py-2 text-text-muted text-xs">
                <Loader2 size={12} className="animate-spin" />
                Generating...
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Input */}
          <ChatInput
            onSend={sendMessage}
            onAbort={abortStream}
            isStreaming={isStreaming}
            disabled={false}
          />
        </div>
      </Panel>
    </Group>
  );
}
