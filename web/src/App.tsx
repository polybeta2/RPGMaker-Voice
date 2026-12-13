import { FolderPlus, Mic2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { JobDrawer } from "./components/JobDrawer";
import { NewProjectModal } from "./components/NewProjectModal";
import { SettingsModal } from "./components/SettingsModal";
import { TopBar } from "./components/TopBar";
import { useStudioEvents } from "./hooks/useStudioEvents";
import type { CloudStatus, JobRecord, Speaker, StageKey, WorkspaceListItem, WorkspaceOverview } from "./types";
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
  const [cloud, setCloud] = useState<CloudStatus>({ active: false, state: null });
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [logsByJob, setLogsByJob] = useState<Record<string, string[]>>({});
  const [showNewModal, setShowNewModal] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [showJobs, setShowJobs] = useState(false);

  const loadWorkspaces = useCallback(async () => {
    const res = await api.listWorkspaces();
    setWorkspaces(res.workspaces);
    setActiveSlug((prev) => {
      if (prev && res.workspaces.some((w) => w.slug === prev)) return prev;
      return res.workspaces[0]?.slug || "";
    });
  }, []);

  const loadWorkspaceDetail = useCallback(async (slug: string) => {
    if (!slug) {
      setOverview(null);
      setSpeakers([]);
      return;
    }
    try {
      const [ov, sp] = await Promise.all([api.getWorkspace(slug), api.listSpeakers(slug)]);
      setOverview(ov);
      setSpeakers(sp.speakers);
    } catch {
      // workspace may still be initializing during unpack job
    }
  }, []);

  useEffect(() => {
    void loadWorkspaces();
    api.getCloudStatus().then(setCloud).catch(() => {});
    api.listJobs().then((r) => setJobs(r.jobs)).catch(() => {});
  }, [loadWorkspaces]);

  useEffect(() => {
    void loadWorkspaceDetail(activeSlug);
  }, [activeSlug, loadWorkspaceDetail]);

  const lastSseRefreshRef = useRef<number>(0);
  const sseTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (sseTimerRef.current !== null) window.clearTimeout(sseTimerRef.current);
    };
  }, []);

  useStudioEvents({
    onWorkspaceChanged: (ev) => {
      const runRefresh = () => {
        lastSseRefreshRef.current = Date.now();
        void loadWorkspaces();
        if (ev.slug && ev.slug === activeSlug) {
          void loadWorkspaceDetail(activeSlug);
        }
      };
      const elapsed = Date.now() - lastSseRefreshRef.current;
      if (elapsed >= 4000) {
        if (sseTimerRef.current !== null) {
          window.clearTimeout(sseTimerRef.current);
          sseTimerRef.current = null;
        }
        runRefresh();
      } else if (sseTimerRef.current === null) {
        sseTimerRef.current = window.setTimeout(() => {
          sseTimerRef.current = null;
          runRefresh();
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
      if (job.status !== "running" && job.slug && job.slug === activeSlug) {
        void loadWorkspaceDetail(activeSlug);
      }
      if (job.status !== "running" && job.kind === "unpack") {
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
  });

  const handleSpeakerUpdated = useCallback((updated: Speaker) => {
    setSpeakers((prev) => prev.map((s) => (s.speaker_id === updated.speaker_id ? updated : s)));
  }, []);

  const handleJobStarted = (job: JobRecord) => {
    setJobs((prev) => [job, ...prev.filter((j) => j.job_id !== job.job_id)].slice(0, 60));
    if (["unpack", "extract", "assets", "cloud_start", "cloud_stop", "analyze", "cast_generate", "script"].includes(job.kind)) {
      setShowJobs(true);
    }
  };

  const handleStopCloud = async () => {
    const res = await api.stopCloud();
    handleJobStarted(res.job);
  };

  const runningJobsCount = jobs.filter((j) => j.status === "running").length;

  return (
    <div className="min-h-screen bg-[#0d0f14] text-zinc-100">
      <TopBar
        workspaces={workspaces}
        activeSlug={activeSlug}
        overview={overview}
        stage={stage}
        cloud={cloud}
        runningJobsCount={runningJobsCount}
        onSelectWorkspace={setActiveSlug}
        onSelectStage={setStage}
        onOpenNewProject={() => setShowNewModal(true)}
        onOpenSettings={() => setShowSettings(true)}
        onOpenJobs={() => setShowJobs(true)}
        onStopCloud={() => void handleStopCloud()}
      />

      <main className="mx-auto max-w-[1480px] px-4 py-6">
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
                slug={activeSlug}
                overview={overview}
                onJobStarted={handleJobStarted}
                onNextStage={() => setStage("analyze")}
              />
            )}
            {stage === "analyze" && (
              <AnalyzeView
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
                slug={activeSlug}
                speakers={speakers}
                dataRev={overview.data_rev}
                onSpeakerUpdated={handleSpeakerUpdated}
                onRefresh={() => void loadWorkspaceDetail(activeSlug)}
                onNextStage={() => setStage("audition")}
              />
            )}
            {stage === "audition" && (
              <AuditionView
                slug={activeSlug}
                speakers={speakers}
                cloud={cloud}
                dataRev={overview.data_rev}
                onJobStarted={handleJobStarted}
                onRefresh={() => void loadWorkspaceDetail(activeSlug)}
                onNextStage={() => setStage("synth")}
              />
            )}
            {stage === "synth" && (
              <SynthInjectView
                slug={activeSlug}
                overview={overview}
                speakers={speakers}
                cloud={cloud}
                jobs={jobs}
                dataRev={overview.data_rev}
                onJobStarted={handleJobStarted}
                onRefresh={() => void loadWorkspaceDetail(activeSlug)}
              />
            )}
          </>
        )}
      </main>

      <NewProjectModal
        open={showNewModal}
        onClose={() => setShowNewModal(false)}
        onCreated={(slug, job) => {
          setActiveSlug(slug);
          setStage("unpack");
          handleJobStarted(job);
        }}
      />
      <SettingsModal open={showSettings} onClose={() => setShowSettings(false)} />
      <JobDrawer open={showJobs} jobs={jobs} logsByJob={logsByJob} onClose={() => setShowJobs(false)} />
    </div>
  );
}
export default App;
