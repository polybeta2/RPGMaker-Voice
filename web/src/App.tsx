import { FolderPlus, Mic2, RefreshCw, WifiOff, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { JobDrawer } from "./components/JobDrawer";
import { NewProjectModal } from "./components/NewProjectModal";
import { SettingsModal } from "./components/SettingsModal";
import { TopBar } from "./components/TopBar";
import { useStudioEvents } from "./hooks/useStudioEvents";
import type {
  CloudStatus,
  ColabWebStatusResponse,
  JobRecord,
  Speaker,
  StageKey,
  WorkspaceListItem,
  WorkspaceOverview,
} from "./types";
import { AnalyzeView } from "./views/AnalyzeView";
import { AuditionView } from "./views/AuditionView";
import { CastRosterView } from "./views/CastRosterView";
import { SynthInjectView } from "./views/SynthInjectView";
import { UnpackView } from "./views/UnpackView";

export function App() {
  const [workspaces, setWorkspaces] = useState<WorkspaceListItem[]>([]);
  const [activeSlug, setActiveSlug] = useState<string>("");
  const [stage, setStage] = useState<StageKey>("unpack");
  const [overview, setOverview] = useState<WorkspaceOverview | null>(null);
  const [speakers, setSpeakers] = useState<Speaker[]>([]);
  const [workspaceError, setWorkspaceError] = useState<string>("");
  const [actionError, setActionError] = useState<string>("");
  const [stoppingCloud, setStoppingCloud] = useState(false);
  const [cloud, setCloud] = useState<CloudStatus>({ active: false, state: null });
  const [cwLiveJob, setCwLiveJob] = useState<ColabWebStatusResponse["job"]>(null);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [logsByJob, setLogsByJob] = useState<Record<string, string[]>>({});
  const [showNewModal, setShowNewModal] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [showJobs, setShowJobs] = useState(false);

  const activeSlugRef = useRef<string>(activeSlug);
  activeSlugRef.current = activeSlug;

  const wsListSeqRef = useRef(0);
  const wsListAbortRef = useRef<AbortController | null>(null);
  const wsDetailSeqRef = useRef(0);
  const wsDetailAbortRef = useRef<AbortController | null>(null);
  const wsOverviewSeqRef = useRef(0);
  const wsOverviewAbortRef = useRef<AbortController | null>(null);
  const jobsSeqRef = useRef(0);
  const jobsAbortRef = useRef<AbortController | null>(null);
  const cloudSeqRef = useRef(0);
  const cloudAbortRef = useRef<AbortController | null>(null);

  const loadWorkspaces = useCallback(async () => {
    wsListAbortRef.current?.abort();
    const controller = new AbortController();
    wsListAbortRef.current = controller;
    const seq = ++wsListSeqRef.current;

    try {
      const res = await api.listWorkspaces(controller.signal);
      if (controller.signal.aborted || seq !== wsListSeqRef.current) return;
      setWorkspaces(res.workspaces);
      setActiveSlug((prev) => {
        if (prev && res.workspaces.some((w) => w.slug === prev)) return prev;
        return res.workspaces[0]?.slug || "";
      });
    } catch (err) {
      if (controller.signal.aborted || seq !== wsListSeqRef.current) return;
      setWorkspaceError(`加载项目列表失败：${err instanceof Error ? err.message : String(err)}`);
    }
  }, []);

  const loadWorkspaceDetail = useCallback(
    async (slug: string, opts?: { clearOnStart?: boolean }) => {
      wsDetailAbortRef.current?.abort();
      wsOverviewAbortRef.current?.abort();
      wsOverviewSeqRef.current += 1;
      const clearOnStart = opts?.clearOnStart ?? false;

      if (!slug) {
        wsDetailSeqRef.current += 1;
        setOverview(null);
        setSpeakers([]);
        setWorkspaceError("");
        return;
      }

      if (clearOnStart) {
        setOverview(null);
        setSpeakers([]);
        setWorkspaceError("");
      }

      const controller = new AbortController();
      wsDetailAbortRef.current = controller;
      const seq = ++wsDetailSeqRef.current;

      try {
        const [ov, sp] = await Promise.all([
          api.getWorkspace(slug, controller.signal),
          api.listSpeakers(slug, {}, controller.signal),
        ]);
        if (controller.signal.aborted || seq !== wsDetailSeqRef.current || slug !== activeSlugRef.current) {
          return;
        }
        setOverview(ov);
        setSpeakers(sp.speakers);
        setWorkspaceError("");
      } catch (err) {
        if (controller.signal.aborted || seq !== wsDetailSeqRef.current || slug !== activeSlugRef.current) {
          return;
        }
        setWorkspaceError(
          `加载项目「${slug}」详情失败：${err instanceof Error ? err.message : String(err)}`
        );
      }
    },
    []
  );

  const refreshActiveOverview = useCallback(async (slug: string) => {
    if (!slug || slug !== activeSlugRef.current) return;
    wsOverviewAbortRef.current?.abort();
    const controller = new AbortController();
    wsOverviewAbortRef.current = controller;
    const seq = ++wsOverviewSeqRef.current;
    try {
      const ov = await api.getWorkspace(slug, controller.signal);
      if (controller.signal.aborted || seq !== wsOverviewSeqRef.current || slug !== activeSlugRef.current) {
        return;
      }
      setOverview(ov);
    } catch {
      // background overview sync failure will be surfaced on next full detail load
    }
  }, []);

  const loadCloudStatus = useCallback(async () => {
    cloudAbortRef.current?.abort();
    const controller = new AbortController();
    cloudAbortRef.current = controller;
    const seq = ++cloudSeqRef.current;
    try {
      const st = await api.getCloudStatus(controller.signal);
      if (controller.signal.aborted || seq !== cloudSeqRef.current) return;
      setCloud(st);
    } catch {
      // ignore transient cloud status poll error
    }
  }, []);

  const loadJobs = useCallback(async () => {
    jobsAbortRef.current?.abort();
    const controller = new AbortController();
    jobsAbortRef.current = controller;
    const seq = ++jobsSeqRef.current;
    try {
      const r = await api.listJobs(controller.signal);
      if (controller.signal.aborted || seq !== jobsSeqRef.current) return;
      setJobs(r.jobs);
    } catch {
      // ignore transient job list poll error
    }
  }, []);

  const fullResync = useCallback(() => {
    void loadWorkspaces();
    void loadCloudStatus();
    void loadJobs();
    if (activeSlugRef.current) {
      void loadWorkspaceDetail(activeSlugRef.current, { clearOnStart: false });
    }
  }, [loadWorkspaces, loadCloudStatus, loadJobs, loadWorkspaceDetail]);

  useEffect(() => {
    void loadWorkspaces();
    void loadCloudStatus();
    void loadJobs();
    return () => {
      wsListAbortRef.current?.abort();
      wsDetailAbortRef.current?.abort();
      wsOverviewAbortRef.current?.abort();
      jobsAbortRef.current?.abort();
      cloudAbortRef.current?.abort();
    };
  }, [loadWorkspaces, loadCloudStatus, loadJobs]);

  useEffect(() => {
    void loadWorkspaceDetail(activeSlug, { clearOnStart: true });
  }, [activeSlug, loadWorkspaceDetail]);

  const lastSseRefreshRef = useRef<number>(0);
  const sseTimerRef = useRef<number | null>(null);
  const pendingSlugsRef = useRef<Set<string>>(new Set());
  const pendingWsListRef = useRef(false);

  const flushSseRefreshes = useCallback(() => {
    lastSseRefreshRef.current = Date.now();
    const pendingSlugs = new Set(pendingSlugsRef.current);
    const needList = pendingWsListRef.current || pendingSlugs.size > 0;
    pendingSlugsRef.current.clear();
    pendingWsListRef.current = false;

    if (needList) {
      void loadWorkspaces();
    }
    const curSlug = activeSlugRef.current;
    if (curSlug && pendingSlugs.has(curSlug)) {
      void loadWorkspaceDetail(curSlug, { clearOnStart: false });
    }
  }, [loadWorkspaces, loadWorkspaceDetail]);

  useEffect(() => {
    return () => {
      if (sseTimerRef.current !== null) window.clearTimeout(sseTimerRef.current);
    };
  }, []);

  const sseStatus = useStudioEvents({
    onWorkspaceChanged: (ev) => {
      pendingWsListRef.current = true;
      if (ev.slug) {
        pendingSlugsRef.current.add(ev.slug);
      }
      const elapsed = Date.now() - lastSseRefreshRef.current;
      if (elapsed >= 4000) {
        if (sseTimerRef.current !== null) {
          window.clearTimeout(sseTimerRef.current);
          sseTimerRef.current = null;
        }
        flushSseRefreshes();
      } else if (sseTimerRef.current === null) {
        sseTimerRef.current = window.setTimeout(() => {
          sseTimerRef.current = null;
          flushSseRefreshes();
        }, 4000 - elapsed);
      }
    },
    onJobUpdate: (job) => {
      setJobs((prev) => {
        const idx = prev.findIndex((j) => j.job_id === job.job_id);
        if (idx === -1) return [job, ...prev].slice(0, 60);
        const copy = [...prev];
        copy[idx] = job;
        return copy;
      });
      const isTerminal = job.status !== "running" && job.status !== "cancelling";
      if (isTerminal && job.slug && job.slug === activeSlugRef.current) {
        void loadWorkspaceDetail(activeSlugRef.current, { clearOnStart: false });
      }
      if (isTerminal && job.kind === "unpack") {
        void loadWorkspaces();
      }
    },
    onJobLog: ({ job_id, line }) => {
      setLogsByJob((prev) => ({
        ...prev,
        [job_id]: [...(prev[job_id] || []), line].slice(-200),
      }));
    },
    onCloudStatus: (st) => setCloud(st),
    onReconnect: () => {
      fullResync();
    },
  });

  const runningJobsCount = jobs.filter((j) => j.status === "running" || j.status === "cancelling").length;

  // Lightweight cross-stage Colab Web live status sync so TopBar displays CLI/Agent/UI progress on any stage.
  useEffect(() => {
    if (!activeSlug) {
      setCwLiveJob(null);
      return;
    }
    let cancelled = false;
    const pollCw = () => {
      api
        .getColabWebStatus(activeSlug)
        .then((res) => {
          if (!cancelled) setCwLiveJob(res.job);
        })
        .catch(() => {});
    };
    pollCw();
    const id = window.setInterval(pollCw, 6000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [activeSlug]);

  // Polling fallback when SSE is disconnected/reconnecting or while active jobs are running.
  useEffect(() => {
    if (sseStatus === "reconnecting") {
      const id = window.setInterval(() => {
        fullResync();
      }, 5000);
      return () => window.clearInterval(id);
    }
    if (runningJobsCount > 0) {
      const id = window.setInterval(() => {
        void loadJobs();
        void loadCloudStatus();
      }, 10000);
      return () => window.clearInterval(id);
    }
  }, [sseStatus, runningJobsCount, fullResync, loadJobs, loadCloudStatus]);

  const handleSelectWorkspace = useCallback((nextSlug: string) => {
    if (nextSlug === activeSlugRef.current) return;
    setActionError("");
    setWorkspaceError("");
    setOverview(null);
    setSpeakers([]);
    setActiveSlug(nextSlug);
  }, []);

  const handleSpeakerUpdated = useCallback(
    (updated: Speaker) => {
      setSpeakers((prev) => prev.map((s) => (s.speaker_id === updated.speaker_id ? updated : s)));
      if (activeSlugRef.current) {
        void refreshActiveOverview(activeSlugRef.current);
      }
    },
    [refreshActiveOverview]
  );

  const handleJobStarted = useCallback((job: JobRecord) => {
    setJobs((prev) => [job, ...prev.filter((j) => j.job_id !== job.job_id)].slice(0, 60));
    if (
      ["unpack", "extract", "assets", "cloud_start", "cloud_stop", "analyze", "cast_generate", "script"].includes(
        job.kind
      )
    ) {
      setShowJobs(true);
    }
  }, []);

  const handleStopCloud = async () => {
    if (stoppingCloud) return;
    setStoppingCloud(true);
    setActionError("");
    try {
      const res = await api.stopCloud();
      handleJobStarted(res.job);
    } catch (err) {
      setActionError(`停止 TTS/云端服务失败：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setStoppingCloud(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#0d0f14] text-zinc-100">
      <TopBar
        workspaces={workspaces}
        activeSlug={activeSlug}
        overview={overview}
        stage={stage}
        cloud={cloud}
        colabWebJob={cwLiveJob}
        runningJobsCount={runningJobsCount}
        onSelectWorkspace={handleSelectWorkspace}
        onSelectStage={setStage}
        onOpenNewProject={() => setShowNewModal(true)}
        onOpenSettings={() => setShowSettings(true)}
        onOpenJobs={() => setShowJobs(true)}
        onStopCloud={() => void handleStopCloud()}
      />

      {sseStatus === "reconnecting" && (
        <div className="border-b border-amber-500/30 bg-amber-500/10 px-4 py-1.5 text-center text-xs text-amber-200">
          <span className="inline-flex items-center gap-1.5">
            <WifiOff className="h-3.5 w-3.5" />
            实时事件流已断开，正在自动重连并使用轮询同步状态...
          </span>
        </div>
      )}

      {actionError && (
        <div className="mx-auto mt-3 max-w-[1480px] px-4">
          <div className="flex items-center justify-between gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
            <span>{actionError}</span>
            <button
              type="button"
              onClick={() => setActionError("")}
              aria-label="关闭错误提示"
              className="rounded p-0.5 text-rose-200 hover:bg-rose-500/20"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      <main className="mx-auto max-w-[1480px] px-4 py-6">
        {workspaceError && (
          <div className="mb-4 flex items-center justify-between gap-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-300">
            <span>{workspaceError}</span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  if (activeSlug) void loadWorkspaceDetail(activeSlug, { clearOnStart: false });
                  else void loadWorkspaces();
                }}
                className="inline-flex items-center gap-1 rounded border border-rose-400/40 bg-rose-500/15 px-2.5 py-1 text-[11px] text-rose-200 hover:bg-rose-500/25"
              >
                <RefreshCw className="h-3 w-3" /> 重试
              </button>
              <button
                type="button"
                onClick={() => setWorkspaceError("")}
                aria-label="关闭工作区错误提示"
                className="rounded p-0.5 text-rose-200 hover:bg-rose-500/20"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}

        {!activeSlug || !overview ? (
          <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-zinc-800 bg-[#12151d]/60 py-24 text-center">
            <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-amber-500/15 text-amber-400">
              <Mic2 className="h-7 w-7" />
            </div>
            <h2 className="text-lg font-semibold text-zinc-100">
              {activeSlug ? `正在加载项目 ${activeSlug}...` : "欢迎使用 RPGMaker-Voice Studio"}
            </h2>
            <p className="mt-1.5 max-w-md text-xs text-zinc-400">
              选择一款 RPG Maker 游戏目录即可一键解包、提取立绘头像、AI 分析角色语气、在线试听锁定声线并完成全量配音注入。
            </p>
            <button
              type="button"
              onClick={() => setShowNewModal(true)}
              className="mt-5 flex items-center gap-2 rounded-lg bg-amber-500 px-5 py-2.5 text-xs font-semibold text-zinc-950 hover:bg-amber-400"
            >
              <FolderPlus className="h-4 w-4" /> 新建游戏配音项目
            </button>
          </div>
        ) : (
          <>
            {stage === "unpack" && (
              <UnpackView
                key={activeSlug}
                slug={activeSlug}
                overview={overview}
                onJobStarted={handleJobStarted}
                onNextStage={() => setStage("analyze")}
              />
            )}
            {stage === "analyze" && (
              <AnalyzeView
                key={activeSlug}
                slug={activeSlug}
                overview={overview}
                speakers={speakers}
                onJobStarted={handleJobStarted}
                onOpenSettings={() => setShowSettings(true)}
                onNextStage={() => setStage("curate")}
              />
            )}
            {stage === "curate" && (
              <CastRosterView
                key={activeSlug}
                slug={activeSlug}
                speakers={speakers}
                dataRev={overview.data_rev}
                onSpeakerUpdated={handleSpeakerUpdated}
                onRefresh={() => void loadWorkspaceDetail(activeSlug, { clearOnStart: false })}
                onNextStage={() => setStage("audition")}
              />
            )}
            {stage === "audition" && (
              <AuditionView
                key={activeSlug}
                slug={activeSlug}
                speakers={speakers}
                cloud={cloud}
                dataRev={overview.data_rev}
                onJobStarted={handleJobStarted}
                onRefresh={() => void loadWorkspaceDetail(activeSlug, { clearOnStart: false })}
                onNextStage={() => setStage("synth")}
              />
            )}
            {stage === "synth" && (
              <SynthInjectView
                key={activeSlug}
                slug={activeSlug}
                overview={overview}
                speakers={speakers}
                cloud={cloud}
                jobs={jobs}
                dataRev={overview.data_rev}
                onJobStarted={handleJobStarted}
                onRefresh={() => void loadWorkspaceDetail(activeSlug, { clearOnStart: false })}
              />
            )}
          </>
        )}
      </main>

      <NewProjectModal
        open={showNewModal}
        onClose={() => setShowNewModal(false)}
        onCreated={(slug, job) => {
          setActionError("");
          setWorkspaceError("");
          setOverview(null);
          setSpeakers([]);
          setActiveSlug(slug);
          setStage("unpack");
          handleJobStarted(job);
          void loadWorkspaces();
        }}
      />
      <SettingsModal open={showSettings} onClose={() => setShowSettings(false)} />
      <JobDrawer open={showJobs} jobs={jobs} logsByJob={logsByJob} onClose={() => setShowJobs(false)} />
    </div>
  );
}
export default App;
