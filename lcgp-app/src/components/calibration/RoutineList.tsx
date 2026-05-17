"use client";

import { Play, Square } from "lucide-react";
import { useCalibrationStore } from "@/lib/store/calibrationStore";

export default function RoutineList() {
  const {
    routines,
    isRunning,
    runningRoutineId,
    params,
    setParam,
    runRoutine,
    abortRoutine,
  } = useCalibrationStore();

  return (
    <div className="flex flex-col h-full">
      <div className="px-3 py-2 border-b border-border">
        <span className="text-xs font-medium text-text-secondary uppercase tracking-wider">
          Calibration Routines
        </span>
      </div>
      <div className="flex-1 overflow-y-auto">
        {routines.map((routine) => {
          const isActive = runningRoutineId === routine.id;
          const routineParams = params[routine.id] || {};

          return (
            <div
              key={routine.id}
              className={`border-b border-border/50 p-3 ${
                isActive ? "bg-accent-bg/30" : ""
              }`}
            >
              <div className="flex items-center justify-between mb-1">
                <h3 className="text-xs font-semibold text-text-primary">
                  {routine.name}
                </h3>
                <div className="flex items-center gap-1">
                  {isActive && isRunning ? (
                    <button
                      onClick={() => abortRoutine()}
                      className="flex items-center gap-1 px-2 py-0.5 text-[10px] bg-danger/20 text-danger rounded hover:bg-danger/30 transition-colors"
                    >
                      <Square size={10} />
                      Abort
                    </button>
                  ) : (
                    <button
                      onClick={() => runRoutine(routine.id)}
                      disabled={isRunning}
                      className="flex items-center gap-1 px-2 py-0.5 text-[10px] bg-success/20 text-success rounded hover:bg-success/30 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
                    >
                      <Play size={10} />
                      Run
                    </button>
                  )}
                </div>
              </div>
              <p className="text-[10px] text-text-muted mb-2">
                {routine.description}
              </p>

              {/* Parameters */}
              <div className="space-y-1.5">
                {routine.params.map((p) => (
                  <div key={p.name}>
                    <label className="block text-[10px] text-text-secondary mb-0.5">
                      {p.label}
                    </label>
                    {p.type === "checkbox" ? (
                      <label className="flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={routineParams[p.name] === "true"}
                          onChange={(e) =>
                            setParam(
                              routine.id,
                              p.name,
                              e.target.checked ? "true" : "false"
                            )
                          }
                          className="accent-accent"
                        />
                        <span className="text-[10px] text-text-secondary">
                          Enable
                        </span>
                      </label>
                    ) : p.type === "select" ? (
                      <select
                        value={routineParams[p.name] || p.default}
                        onChange={(e) =>
                          setParam(routine.id, p.name, e.target.value)
                        }
                        className="w-full bg-bg-tertiary border border-border rounded px-2 py-1 text-[11px] text-text-primary focus:outline-none focus:border-accent"
                      >
                        {p.name === "type" && (
                          <>
                            <option value="rigid">Rigid</option>
                            <option value="affine">Affine</option>
                          </>
                        )}
                      </select>
                    ) : (
                      <input
                        type="text"
                        value={routineParams[p.name] || ""}
                        onChange={(e) =>
                          setParam(routine.id, p.name, e.target.value)
                        }
                        placeholder={p.default}
                        className="w-full bg-bg-tertiary border border-border rounded px-2 py-1 text-[11px] text-text-primary placeholder:text-text-muted focus:outline-none focus:border-accent"
                      />
                    )}
                  </div>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
