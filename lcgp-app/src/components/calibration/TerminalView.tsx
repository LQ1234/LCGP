"use client";

import { useEffect, useRef } from "react";
import { useCalibrationStore } from "@/lib/store/calibrationStore";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const WS_BASE = API_BASE.replace("http", "ws");

export default function TerminalView() {
  const containerRef = useRef<HTMLDivElement>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const termRef = useRef<any>(null);
  const wsRef = useRef<WebSocket | null>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const fitAddonRef = useRef<any>(null);
  const { openMedia } = useCalibrationStore();

  useEffect(() => {
    if (!containerRef.current) return;

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    let terminal: any;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    let fitAddon: any;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    let dataDisposable: any;

    async function init() {
      const { Terminal } = await import("@xterm/xterm");
      const { FitAddon } = await import("@xterm/addon-fit");
      await import("@xterm/xterm/css/xterm.css");

      terminal = new Terminal({
        cursorBlink: true,
        fontSize: 13,
        fontFamily: "var(--font-geist-mono), monospace",
        theme: {
          background: "#0d1117",
          foreground: "#e6edf3",
          cursor: "#58a6ff",
          selectionBackground: "#264f78",
          black: "#0d1117",
          red: "#f85149",
          green: "#3fb950",
          yellow: "#d29922",
          blue: "#58a6ff",
          magenta: "#bc8cff",
          cyan: "#76e3ea",
          white: "#e6edf3",
        },
      });

      fitAddon = new FitAddon();
      terminal.loadAddon(fitAddon);
      terminal.open(containerRef.current!);
      fitAddon.fit();

      termRef.current = terminal;
      fitAddonRef.current = fitAddon;

      // Connect WebSocket
      connectWS(terminal);

      // Handle user input
      dataDisposable = terminal.onData((data: string) => {
        if (wsRef.current?.readyState === WebSocket.OPEN) {
          wsRef.current.send(data);
        }
      });
    }

    function connectWS(term: typeof terminal) {
      const ws = new WebSocket(`${WS_BASE}/api/calibration/terminal`);
      wsRef.current = ws;

      ws.onopen = () => {
        term.write("\x1b[90m[Connected to terminal]\x1b[0m\r\n");
      };

      ws.onmessage = (event) => {
        term.write(event.data);

        // Detect file path links like <path/to/file.ext>
        const pathPattern = /<([^>]+\.(?:png|jpg|jpeg|ply))>/gi;
        let match;
        while ((match = pathPattern.exec(event.data)) !== null) {
          const path = match[1];
          const isPly = path.endsWith(".ply");
          openMedia({
            id: path,
            type: isPly ? "pointcloud" : "image",
            path,
            title: path.split("/").pop() || "File",
          });
        }
      };

      ws.onclose = () => {
        term.write("\x1b[90m[Disconnected]\x1b[0m\r\n");
        // Reconnect after delay
        setTimeout(() => {
          if (termRef.current) {
            connectWS(term);
          }
        }, 2000);
      };

      ws.onerror = () => {
        // Will trigger onclose
      };
    }

    init();

    // Handle resize
    const observer = new ResizeObserver(() => {
      if (fitAddonRef.current) {
        (fitAddonRef.current as { fit: () => void }).fit();
      }
    });
    if (containerRef.current) {
      observer.observe(containerRef.current);
    }

    return () => {
      observer.disconnect();
      dataDisposable?.dispose();
      wsRef.current?.close();
      if (termRef.current) {
        (termRef.current as { dispose: () => void }).dispose();
        termRef.current = null;
      }
    };
  }, [openMedia]);

  return (
    <div
      ref={containerRef}
      className="w-full h-full"
      style={{ padding: 4 }}
    />
  );
}
