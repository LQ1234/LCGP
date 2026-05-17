"use client";

import { useEffect, useState, useCallback } from "react";
import { RotateCcw, Terminal, Circle, Loader2 } from "lucide-react";
import { chatAPI } from "@/lib/api";
import { useChatStore } from "@/lib/store/chatStore";

export default function InterpreterBar() {
  const { activeId, isStreaming } = useChatStore();
  const [interpRunning, setInterpRunning] = useState(false);
  const [restarting, setRestarting] = useState(false);

  const pollStatus = useCallback(async () => {
    if (!activeId) {
      setInterpRunning(false);
      return;
    }
    try {
      const status = await chatAPI.interpreterStatus(activeId);
      setInterpRunning(status.running);
    } catch {
      setInterpRunning(false);
    }
  }, [activeId]);

  useEffect(() => {
    pollStatus();
    const interval = setInterval(pollStatus, 3000);
    return () => clearInterval(interval);
  }, [pollStatus]);

  // Also refresh after streaming ends
  useEffect(() => {
    if (!isStreaming) {
      pollStatus();
    }
  }, [isStreaming, pollStatus]);

  const handleRestart = async () => {
    if (!activeId) return;
    setRestarting(true);
    try {
      await chatAPI.restartInterpreter(activeId);
      setInterpRunning(false);
    } catch {
      // ignore
    } finally {
      setRestarting(false);
    }
  };

  return (
    <div className="flex items-center justify-between px-3 py-1.5 bg-bg-secondary border-b border-border shrink-0">
      <div className="flex items-center gap-2">
        <Terminal size={12} className="text-text-muted" />
        <span className="text-[11px] text-text-secondary">Python</span>
        <div className="flex items-center gap-1">
          {isStreaming ? (
            <>
              <Loader2 size={10} className="text-accent animate-spin" />
              <span className="text-[10px] text-accent">executing</span>
            </>
          ) : interpRunning ? (
            <>
              <Circle size={8} className="text-success fill-success" />
              <span className="text-[10px] text-success">active</span>
            </>
          ) : (
            <>
              <Circle size={8} className="text-text-muted" />
              <span className="text-[10px] text-text-muted">idle</span>
            </>
          )}
        </div>
      </div>
      <button
        onClick={handleRestart}
        disabled={restarting || isStreaming}
        title={interpRunning ? "Restart interpreter" : "No active interpreter"}
        className="flex items-center gap-1 px-1.5 py-0.5 text-[10px] text-text-secondary hover:text-warning rounded hover:bg-bg-hover disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
      >
        <RotateCcw size={10} className={restarting ? "animate-spin" : ""} />
        Restart
      </button>
    </div>
  );
}
