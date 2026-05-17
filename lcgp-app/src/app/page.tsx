"use client";

import { useState } from "react";
import {
  MessageSquare,
  Settings,
  Wrench,
  Server,
} from "lucide-react";
import ChatView from "@/components/chat/ChatView";
import PromptingView from "@/components/prompting/PromptingView";
import CalibrationView from "@/components/calibration/CalibrationView";
import MCPView from "@/components/mcp/MCPView";

const TABS = [
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "prompting", label: "Prompting", icon: Settings },
  { id: "calibration", label: "Calibration", icon: Wrench },
  { id: "mcp", label: "MCP", icon: Server },
] as const;

type TabId = (typeof TABS)[number]["id"];

export default function Home() {
  const [activeTab, setActiveTab] = useState<TabId>("chat");

  return (
    <div className="h-full flex flex-col">
      {/* Tab Bar */}
      <header className="flex items-center h-11 bg-bg-secondary border-b border-border shrink-0">
        <div className="flex items-center gap-1 px-3 h-full">
          <span className="text-accent font-semibold text-sm mr-4 tracking-wide">
            LCGP
          </span>
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-medium transition-colors ${
                  isActive
                    ? "bg-accent-bg text-accent"
                    : "text-text-secondary hover:text-text-primary hover:bg-bg-hover"
                }`}
              >
                <Icon size={14} />
                {tab.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Tab Content */}
      <main className="flex-1 min-h-0">
        <div className={activeTab === "chat" ? "h-full" : "hidden"}>
          <ChatView />
        </div>
        <div className={activeTab === "prompting" ? "h-full" : "hidden"}>
          <PromptingView />
        </div>
        <div className={activeTab === "calibration" ? "h-full" : "hidden"}>
          <CalibrationView />
        </div>
        <div className={activeTab === "mcp" ? "h-full" : "hidden"}>
          <MCPView />
        </div>
      </main>
    </div>
  );
}
