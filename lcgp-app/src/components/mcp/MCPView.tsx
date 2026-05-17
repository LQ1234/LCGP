"use client";

import { useEffect, useState } from "react";
import { Check, Copy, X, Server, Wrench } from "lucide-react";
import { mcpAPI } from "@/lib/api";

type Status = Awaited<ReturnType<typeof mcpAPI.status>>;

export default function MCPView() {
  const [status, setStatus] = useState<Status | null>(null);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    mcpAPI
      .status()
      .then((s) => setStatus(s))
      .catch((e: Error) => setError(String(e.message || e)));
  }, []);

  const copyConfig = async () => {
    if (!status) return;
    const text = JSON.stringify(status.config_snippet, null, 2);
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  if (error) {
    return (
      <div className="h-full flex items-center justify-center text-text-muted text-sm">
        {error}
      </div>
    );
  }

  if (!status) {
    return (
      <div className="h-full flex items-center justify-center text-text-muted text-sm">
        Loading MCP status...
      </div>
    );
  }

  const configText = JSON.stringify(status.config_snippet, null, 2);

  return (
    <div className="h-full overflow-y-auto p-6 max-w-4xl mx-auto">
      <div className="flex items-center gap-2 mb-6">
        <Server size={20} className="text-accent" />
        <h1 className="text-lg font-semibold">MCP Server</h1>
      </div>

      <p className="text-sm text-text-secondary mb-6">
        The LCGP MCP server exposes the same tools as the integrated agent
        (python interpreter, robot/camera control, etc.) over the
        Model Context Protocol. Connect it to Claude Desktop, Claude Code,
        or any other MCP-compatible client to control the robot from there.
      </p>

      {/* Status checks */}
      <div className="bg-bg-secondary border border-border rounded p-4 mb-6">
        <h2 className="text-xs font-medium uppercase tracking-wider text-text-secondary mb-3">
          Status
        </h2>
        <div className="space-y-2 text-sm">
          <StatusRow ok={status.mcp_installed} label="MCP package installed" />
          <StatusRow
            ok={true}
            label={
              <>
                Python: <code className="text-accent">{status.python_path}</code>
              </>
            }
          />
          <StatusRow
            ok={true}
            label={
              <>
                Project root: <code className="text-accent">{status.project_root}</code>
              </>
            }
          />
        </div>
      </div>

      {/* Tools exposed */}
      <div className="bg-bg-secondary border border-border rounded p-4 mb-6">
        <h2 className="text-xs font-medium uppercase tracking-wider text-text-secondary mb-3 flex items-center gap-1">
          <Wrench size={12} />
          Exposed tools ({status.tools.length})
        </h2>
        <div className="space-y-2 text-sm">
          {status.tools.map((t) => (
            <div key={t.name} className="flex items-start gap-3 py-1">
              <code className="text-accent shrink-0 text-xs">{t.name}</code>
              <span className="text-text-secondary text-xs">{t.description}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Add to client */}
      <div className="bg-bg-secondary border border-border rounded p-4 mb-6">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-xs font-medium uppercase tracking-wider text-text-secondary">
            Add to MCP client
          </h2>
          <button
            onClick={copyConfig}
            className="flex items-center gap-1 px-2 py-1 text-xs text-text-secondary hover:text-accent rounded hover:bg-bg-hover transition-colors"
          >
            {copied ? <Check size={12} /> : <Copy size={12} />}
            {copied ? "Copied" : "Copy config"}
          </button>
        </div>
        <p className="text-xs text-text-secondary mb-2">
          Paste this into your MCP client config:
        </p>
        <pre className="text-xs font-mono bg-bg-primary p-3 rounded overflow-x-auto border border-border">
{configText}
        </pre>
        <div className="mt-3 text-xs text-text-secondary space-y-1">
          <p>
            <strong>Claude Desktop (macOS):</strong>{" "}
            <code>{status.claude_desktop_config_path_macos}</code>
          </p>
          <p>
            <strong>Claude Code:</strong>{" "}
            <code>{status.claude_code_config_path}</code>{" "}
            (or run{" "}
            <code>claude mcp add lcgp -- {status.command.join(" ")}</code>)
          </p>
        </div>
      </div>

      {/* Run manually */}
      <div className="bg-bg-secondary border border-border rounded p-4">
        <h2 className="text-xs font-medium uppercase tracking-wider text-text-secondary mb-3">
          Run manually
        </h2>
        <p className="text-xs text-text-secondary mb-2">
          The server uses stdio transport. MCP clients launch it automatically;
          to test by hand:
        </p>
        <pre className="text-xs font-mono bg-bg-primary p-3 rounded overflow-x-auto border border-border">
PYTHONPATH={status.project_root} {status.command.join(" ")}
        </pre>
      </div>
    </div>
  );
}

function StatusRow({
  ok,
  label,
}: {
  ok: boolean;
  label: React.ReactNode;
}) {
  return (
    <div className="flex items-start gap-2">
      {ok ? (
        <Check size={14} className="text-success shrink-0 mt-0.5" />
      ) : (
        <X size={14} className="text-danger shrink-0 mt-0.5" />
      )}
      <div className="text-xs text-text-secondary">{label}</div>
    </div>
  );
}
