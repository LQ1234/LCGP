"use client";

import { X, Image as ImageIcon, Box, Video } from "lucide-react";
import type { MediaItem } from "@/lib/types";
import CameraStream from "./CameraStream";
import WristCameraStream from "./WristCameraStream";
import ImageViewer from "./ImageViewer";
import dynamic from "next/dynamic";

const PointCloudViewer = dynamic(() => import("./PointCloudViewer"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-full flex items-center justify-center text-text-muted text-sm">
      Loading 3D viewer...
    </div>
  ),
});

const CAMERA_TAB_ID = "__camera__";
const WRIST_TAB_ID = "__wrist__";

interface Props {
  items: MediaItem[];
  activeId: string | null;
  onSelect: (id: string) => void;
  onClose: (id: string) => void;
  showCamera?: boolean;
}

export default function MediaTabs({
  items,
  activeId,
  onSelect,
  onClose,
  showCamera = false,
}: Props) {
  // Default to camera tab if nothing else is selected
  const effectiveActiveId = activeId ?? (showCamera ? CAMERA_TAB_ID : items[0]?.id ?? null);
  const activeItem = items.find((m) => m.id === effectiveActiveId);
  const isCameraActive = effectiveActiveId === CAMERA_TAB_ID;
  const isWristActive = effectiveActiveId === WRIST_TAB_ID;

  return (
    <div className="flex flex-col h-full">
      {/* Tab bar */}
      <div className="flex items-center gap-0.5 bg-bg-primary border-b border-border px-1 py-0.5 overflow-x-auto shrink-0">
        {/* Camera tab (non-closable) */}
        {showCamera && (
          <div
            className={`flex items-center gap-1 px-2 py-1 rounded text-xs cursor-pointer transition-colors ${
              isCameraActive
                ? "bg-bg-tertiary text-text-primary"
                : "text-text-secondary hover:text-text-primary hover:bg-bg-hover"
            }`}
            onClick={() => onSelect(CAMERA_TAB_ID)}
          >
            <Video size={12} />
            <span>Stereo</span>
          </div>
        )}
        {showCamera && (
          <div
            className={`flex items-center gap-1 px-2 py-1 rounded text-xs cursor-pointer transition-colors ${
              isWristActive
                ? "bg-bg-tertiary text-text-primary"
                : "text-text-secondary hover:text-text-primary hover:bg-bg-hover"
            }`}
            onClick={() => onSelect(WRIST_TAB_ID)}
          >
            <Video size={12} />
            <span>Wrist</span>
          </div>
        )}

        {/* Media item tabs */}
        {items.map((item) => {
          const Icon = item.type === "pointcloud" ? Box : ImageIcon;
          const isActive = item.id === effectiveActiveId;
          return (
            <div
              key={item.id}
              className={`flex items-center gap-1 px-2 py-1 rounded text-xs cursor-pointer group transition-colors ${
                isActive
                  ? "bg-bg-tertiary text-text-primary"
                  : "text-text-secondary hover:text-text-primary hover:bg-bg-hover"
              }`}
              onClick={() => onSelect(item.id)}
            >
              <Icon size={12} />
              <span className="max-w-[120px] truncate">{item.title}</span>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  onClose(item.id);
                }}
                className="ml-1 opacity-0 group-hover:opacity-100 hover:text-danger transition-opacity"
              >
                <X size={12} />
              </button>
            </div>
          );
        })}
      </div>

      {/* Content */}
      <div className="flex-1 min-h-0">
        {isCameraActive && <CameraStream />}
        {isWristActive && <WristCameraStream />}
        {activeItem?.type === "image" && <ImageViewer path={activeItem.path} />}
        {activeItem?.type === "pointcloud" && (
          <PointCloudViewer path={activeItem.path} />
        )}
      </div>
    </div>
  );
}
