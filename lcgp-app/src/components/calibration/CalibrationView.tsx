"use client";

import { useEffect } from "react";
import {
  Panel,
  Group,
  Separator,
} from "react-resizable-panels";
import { useCalibrationStore } from "@/lib/store/calibrationStore";
import RoutineList from "./RoutineList";
import TerminalView from "./TerminalView";
import MediaTabs from "@/components/media/MediaTabs";

export default function CalibrationView() {
  const {
    loadRoutines,
    checkStatus,
    mediaItems,
    activeMediaId,
    setActiveMedia,
    closeMedia,
  } = useCalibrationStore();

  useEffect(() => {
    loadRoutines().catch(() => {});
    checkStatus().catch(() => {});
  }, [loadRoutines, checkStatus]);

  return (
    <Group orientation="horizontal" className="h-full">
      {/* Left: Routine list */}
      <Panel defaultSize={25} minSize={15}>
        <div className="h-full bg-bg-secondary border-r border-border overflow-y-auto">
          <RoutineList />
        </div>
      </Panel>

      <Separator />

      {/* Right: Media + Terminal */}
      <Panel defaultSize={75} minSize={40}>
        <Group orientation="vertical" className="h-full">
          {/* Top: Media viewer */}
          <Panel defaultSize={40} minSize={15}>
            <div className="h-full bg-bg-secondary border-b border-border">
              <MediaTabs
                items={mediaItems}
                activeId={activeMediaId}
                onSelect={setActiveMedia}
                onClose={closeMedia}
              />
            </div>
          </Panel>

          <Separator />

          {/* Bottom: Terminal */}
          <Panel defaultSize={60} minSize={20}>
            <div className="h-full bg-black">
              <TerminalView />
            </div>
          </Panel>
        </Group>
      </Panel>
    </Group>
  );
}
