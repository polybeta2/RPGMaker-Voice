import { Ban, CheckCircle2, Loader2, Terminal, X, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api";
import type { JobRecord } from "../types";

interface JobDrawerProps {
  open: boolean;
  jobs: JobRecord[];
  logsByJob: Record<string, string[]>;
  onClose: () => void;
}

export function JobDrawer({ open, jobs, logsByJob, onClose }: JobDrawerProps) {
  const [selectedId, setSelectedId] = useState<string>("");
  const [fetchedLogs, setFetchedLogs] = useState<string[]>([]);

  const activeJob = jobs.find((j) => j.job_id === selectedId) || jobs[0] || null;

  useEffect(() => {
    if (!open || !activeJob) return;
    api
      .getJob(activeJob.job_id)
      .then((res) => setFetchedLogs(res.job.logs || []))
      .catch(() => {});
  }, [open, activeJob?.job_id]);

  if (!open) return null;

  const liveLogs = activeJob ? logsByJob[activeJob.job_id] || [] : [];
  const mergedLogs = Array.from(new Set([...fetchedLogs, ...liveLogs])).slice(-200);

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-[2px]">
      <div className="flex h-full w-full max-w-2xl flex-col border-l border-zinc-800 bg-[#12151d] shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
          <div className="flex items-center gap-2">
            <Terminal className="h-4 w-4 text-amber-400" />
            <h3 className="text-sm font-semibold text-zinc-100">后台任务与实时日志</h3>
          </div>
          <button onClick={onClose} className="rounded p-1 text-zinc-400 hover:bg-zinc-800">
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="grid min-h-0 flex-1 grid-cols-1 md:grid-cols-5">
          <div className="overflow-y-auto border-b border-zinc-800 p-2 md:col-span-2 md:border-r md:border-b-0">
            {jobs.length === 0 ? (
              <div className="py-10 text-center text-xs text-zinc-500">暂无后台任务</div>
            ) : (
              <div className="space-y-1.5">
                {jobs.map((j) => (
                  <button
                    key={j.job_id}
                    type="button"
                    onClick={() => setSelectedId(j.job_id)}
                    className={`w-full rounded-lg border p-2.5 text-left transition ${
                      activeJob?.job_id === j.job_id
                        ? "border-amber-500/50 bg-amber-500/10"
                        : "border-zinc-800/80 bg-zinc-900/50 hover:border-zinc-700"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs font-semibold text-zinc-200">{j.kind}</span>
                      {j.status === "running" && <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />}
                      {j.status === "completed" && <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />}
                      {j.status === "failed" && <XCircle className="h-3.5 w-3.5 text-rose-400" />}
                      {j.status === "cancelled" && <Ban className="h-3.5 w-3.5 text-zinc-400" />}
                    </div>
                    <div className="mt-1 flex items-center justify-between text-[11px] text-zinc-400">
                      <span className="truncate">{j.slug || "global"}</span>
                      {j.total > 0 && (
                        <span className="font-mono">
                          {j.done}/{j.total}
                        </span>
                      )}
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="flex min-h-0 flex-col md:col-span-3">
            {activeJob ? (
              <>
                <div className="flex items-center justify-between border-b border-zinc-800 px-3.5 py-2.5 text-xs">
                  <div>
                    <span className="font-semibold text-zinc-200">{activeJob.kind}</span>
                    <span className="ml-2 font-mono text-zinc-500">#{activeJob.job_id}</span>
                  </div>
                  {activeJob.status === "running" && (
                    <button
                      type="button"
                      onClick={() => void api.cancelJob(activeJob.job_id)}
                      className="rounded-md bg-rose-500/15 px-2.5 py-1 text-xs font-medium text-rose-300 hover:bg-rose-500/25"
                    >
                      中止任务
                    </button>
                  )}
                </div>
                {activeJob.error && (
                  <div className="border-b border-rose-500/20 bg-rose-500/10 px-3.5 py-2 font-mono text-xs text-rose-300">
                    {activeJob.error}
                  </div>
                )}
                <div className="flex-1 overflow-y-auto bg-zinc-950 p-3 font-mono text-[11px] leading-relaxed text-zinc-300">
                  {mergedLogs.length === 0 ? (
                    <div className="text-zinc-600">等待日志输出...</div>
                  ) : (
                    mergedLogs.map((ln, idx) => (
                      <div key={idx} className="whitespace-pre-wrap break-all">
                        {ln}
                      </div>
                    ))
                  )}
                </div>
              </>
            ) : (
              <div className="flex flex-1 items-center justify-center text-xs text-zinc-500">选择任务查看日志</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
