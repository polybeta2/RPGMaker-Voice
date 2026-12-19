import { Ban, CheckCircle2, Loader2, Terminal, X, XCircle } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { api } from "../api";
import type { JobRecord } from "../types";
import { Modal } from "./Modal";

interface JobDrawerProps {
  open: boolean;
  jobs: JobRecord[];
  logsByJob: Record<string, string[]>;
  onClose: () => void;
}

/**
 * Merge a fetched log tail snapshot with live SSE lines while preserving
 * legitimate repeated identical lines via suffix/prefix overlap matching.
 */
function mergeLogLines(fetched: string[], live: string[]): string[] {
  if (fetched.length === 0) return live.slice(-200);
  if (live.length === 0) return fetched.slice(-200);

  const maxOverlap = Math.min(fetched.length, live.length);
  let overlap = 0;
  for (let k = maxOverlap; k > 0; k--) {
    let matched = true;
    for (let i = 0; i < k; i++) {
      if (fetched[fetched.length - k + i] !== live[i]) {
        matched = false;
        break;
      }
    }
    if (matched) {
      overlap = k;
      break;
    }
  }
  if (overlap > 0) {
    return [...fetched, ...live.slice(overlap)].slice(-200);
  }
  // If fetched contains all live lines as a contiguous block, keep fetched.
  if (live.length <= fetched.length) {
    for (let start = fetched.length - live.length; start >= 0; start--) {
      let matched = true;
      for (let i = 0; i < live.length; i++) {
        if (fetched[start + i] !== live[i]) {
          matched = false;
          break;
        }
      }
      if (matched) return fetched.slice(-200);
    }
  }
  // If live contains all fetched lines as a contiguous block, keep live.
  if (fetched.length <= live.length) {
    for (let start = live.length - fetched.length; start >= 0; start--) {
      let matched = true;
      for (let i = 0; i < fetched.length; i++) {
        if (live[start + i] !== fetched[i]) {
          matched = false;
          break;
        }
      }
      if (matched) return live.slice(-200);
    }
  }
  return [...fetched, ...live].slice(-200);
}

export function JobDrawer({ open, jobs, logsByJob, onClose }: JobDrawerProps) {
  const titleId = useId();
  const [selectedId, setSelectedId] = useState<string>("");
  const [fetchedLogsByJob, setFetchedLogsByJob] = useState<Record<string, string[]>>({});
  const [logError, setLogError] = useState("");
  const [cancelError, setCancelError] = useState("");
  const [cancellingId, setCancellingId] = useState<string>("");
  const reqSeqRef = useRef(0);

  const activeJob = jobs.find((j) => j.job_id === selectedId) || jobs[0] || null;
  const activeJobId = activeJob?.job_id || "";

  useEffect(() => {
    setCancelError("");
    setLogError("");
    if (!open || !activeJobId) {
      reqSeqRef.current += 1;
      return;
    }

    const controller = new AbortController();
    const seq = ++reqSeqRef.current;
    const targetId = activeJobId;

    // Clear stale fetched logs for this job before loading fresh snapshot.
    setFetchedLogsByJob((prev) => {
      if (!(targetId in prev)) return prev;
      const next = { ...prev };
      delete next[targetId];
      return next;
    });

    api
      .getJob(targetId, controller.signal)
      .then((res) => {
        if (controller.signal.aborted || seq !== reqSeqRef.current) return;
        setFetchedLogsByJob((prev) => ({
          ...prev,
          [targetId]: res.job.logs || [],
        }));
      })
      .catch((err) => {
        if (controller.signal.aborted || seq !== reqSeqRef.current) return;
        setLogError(err instanceof Error ? err.message : String(err));
      });

    return () => {
      controller.abort();
    };
  }, [open, activeJobId]);

  const mergedLogs = useMemo(() => {
    if (!activeJobId) return [];
    const fetched = fetchedLogsByJob[activeJobId] || [];
    const live = logsByJob[activeJobId] || [];
    return mergeLogLines(fetched, live);
  }, [activeJobId, fetchedLogsByJob, logsByJob]);

  const handleCancelJob = async (jobId: string) => {
    if (cancellingId === jobId) return;
    setCancellingId(jobId);
    setCancelError("");
    try {
      await api.cancelJob(jobId);
    } catch (err) {
      setCancelError(err instanceof Error ? err.message : String(err));
    } finally {
      setCancellingId("");
    }
  };

  return (
    <Modal
      open={open}
      onClose={onClose}
      titleId={titleId}
      variant="drawer"
      panelClassName="flex h-full w-full max-w-2xl flex-col border-l border-zinc-800 bg-[#12151d] shadow-2xl"
    >
      <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
        <div className="flex items-center gap-2">
          <Terminal className="h-4 w-4 text-amber-400" />
          <h3 id={titleId} className="text-sm font-semibold text-zinc-100">
            后台任务与实时日志
          </h3>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="关闭任务抽屉"
          className="rounded p-1 text-zinc-400 hover:bg-zinc-800"
        >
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
                    {(j.status === "running" || j.status === "cancelling") && (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
                    )}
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
                  <span className="ml-2 font-mono text-[10px] text-zinc-400 uppercase">{activeJob.status}</span>
                </div>
                {(activeJob.status === "running" || activeJob.status === "cancelling") && (
                  <button
                    type="button"
                    disabled={cancellingId === activeJob.job_id || activeJob.status === "cancelling"}
                    onClick={() => void handleCancelJob(activeJob.job_id)}
                    className="rounded-md bg-rose-500/15 px-2.5 py-1 text-xs font-medium text-rose-300 hover:bg-rose-500/25 disabled:opacity-50"
                  >
                    {activeJob.status === "cancelling" || cancellingId === activeJob.job_id
                      ? "中止中..."
                      : "中止任务"}
                  </button>
                )}
              </div>
              {cancelError && (
                <div className="border-b border-rose-500/25 bg-rose-500/10 px-3.5 py-2 text-xs text-rose-300">
                  中止失败：{cancelError}
                </div>
              )}
              {logError && (
                <div className="border-b border-amber-500/25 bg-amber-500/10 px-3.5 py-2 text-xs text-amber-300">
                  拉取历史日志失败：{logError}
                </div>
              )}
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
    </Modal>
  );
}
