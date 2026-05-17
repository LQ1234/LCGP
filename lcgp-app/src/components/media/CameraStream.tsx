"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import { cameraStreamURL } from "@/lib/api";

export default function CameraStream() {
  const imgRef = useRef<HTMLImageElement>(null);
  const [connected, setConnected] = useState(false);
  const retryTimer = useRef<ReturnType<typeof setTimeout>>(undefined);

  const reconnect = useCallback(() => {
    if (retryTimer.current) clearTimeout(retryTimer.current);
    const img = imgRef.current;
    if (!img) return;
    // Force reload by appending a cache-busting param
    img.src = "";
    retryTimer.current = setTimeout(() => {
      img.src = cameraStreamURL + "?t=" + Date.now();
    }, 2000);
  }, []);

  useEffect(() => {
    return () => {
      if (retryTimer.current) clearTimeout(retryTimer.current);
    };
  }, []);

  return (
    <div className="relative w-full h-full bg-black flex items-center justify-center">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        ref={imgRef}
        src={cameraStreamURL}
        alt="Camera Stream"
        className="max-w-full max-h-full object-contain"
        onLoad={() => setConnected(true)}
        onError={() => {
          setConnected(false);
          reconnect();
        }}
      />
      {!connected && (
        <div className="absolute inset-0 flex items-center justify-center text-text-muted text-xs">
          Connecting to camera...
        </div>
      )}
      <div
        className={`absolute top-2 left-2 text-xs px-2 py-0.5 rounded font-mono ${
          connected
            ? "bg-black/60 text-green-400"
            : "bg-black/60 text-yellow-400"
        }`}
      >
        {connected ? "LIVE" : "RECONNECTING"}
      </div>
    </div>
  );
}
