import {
  Activity,
  Check,
  Cpu,
  FolderPlus,
  Headphones,
  Layers,
  Mic2,
  Power,
  Settings,
  Sparkles,
  Users,
} from "lucide-react";
import { useEffect, useState } from "react";
import type { CloudStatus, ColabWebStatusResponse, StageKey, WorkspaceListItem, WorkspaceOverview } from "../types";

interface TopBarProps {
  workspaces: WorkspaceListItem[];
  activeSlug: string;
  overview: WorkspaceOverview | null;
  stage: StageKey;
  cloud: CloudStatus;
  colabWebJob?: ColabWebStatusResponse["job"];
  runningJobsCount: number;
  onSelectWorkspace: (slug: string) => void;
  onSelectStage: (stage: StageKey) => void;
  onOpenNewProject: () => void;
  onOpenSettings: () => void;
  onOpenJobs: () => void;
  onStopCloud: () => void;
}

const STEPS: { key: StageKey; num: number; label: string; icon: typeof Layers }[] = [
  { key: "unpack", num: 1, label: "解包与资产", icon: Layers },
  { key: "analyze", num: 2, label: "AI 角色分析", icon: Sparkles },
  { key: "curate", num: 3, label: "角色筛选", icon: Users },
  { key: "audition", num: 4, label: "试听锁音色", icon: Headphones },
  { key: "synth", num: 5, label: "全量合成与注入", icon: Mic2 },
];

export function TopBar({
  workspaces,
  activeSlug,
  overview,
  stage,
  cloud,
  colabWebJob,
  runningJobsCount,
  onSelectWorkspace,
  onSelectStage,
  onOpenNewProject,
  onOpenSettings,
  onOpenJobs,
  onStopCloud,
}: TopBarProps) {
  const [elapsedMin, setElapsedMin] = useState(0);

  useEffect(() => {
    if (!cloud.active || !cloud.state?.started_at) {
      setElapsedMin(0);
      return;
    }
    const tick = () => {
      const ms = Date.now() - new Date(cloud.state!.started_at).getTime();
      setElapsedMin(Math.max(0, Math.floor(ms / 60000)));
    };
    tick();
    const id = window.setInterval(tick, 15000);
    return () => window.clearInterval(id);
  }, [cloud.active, cloud.state?.started_at]);

  return (
    <header className="sticky top-0 z-30 border-b border-zinc-800/90 bg-[#0f1219]/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1480px] flex-wrap items-center justify-between gap-3 px-4 py-2.5">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-amber-400 to-orange-500 text-zinc-950 shadow-lg shadow-amber-500/20">
              <Mic2 className="h-4 w-4" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-zinc-100">RPGMaker-Voice</div>
              <div className="text-[10px] tracking-wider text-zinc-500 uppercase">AI Dubbing Studio</div>
            </div>
          </div>

          <div className="h-5 w-px bg-zinc-800" />

          <div className="flex items-center gap-2">
            <select
              value={activeSlug}
              onChange={(e) => onSelectWorkspace(e.target.value)}
              className="rounded-lg border border-zinc-700/80 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-100 focus:border-amber-500/60 focus:outline-none"
            >
              {workspaces.length === 0 && <option value="">暂无项目</option>}
              {workspaces.map((w) => (
                <option key={w.slug} value={w.slug}>
                  {w.slug} ({w.engine.toUpperCase()})
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={onOpenNewProject}
              className="flex items-center gap-1.5 rounded-lg bg-amber-500/15 px-3 py-1.5 text-xs font-medium text-amber-300 ring-1 ring-amber-500/30 transition hover:bg-amber-500/25"
            >
              <FolderPlus className="h-3.5 w-3.5" /> 新建游戏
            </button>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {/* Live Plan E Colab Web progress pill (works even for CLI / Agent launched runs!) */}
          {colabWebJob &&
            (["running", "uploading", "waiting_browser_drop", "awaiting_bundle_import"].includes(colabWebJob.state)) && (
              <button
                type="button"
                onClick={() => onSelectStage("synth")}
                title="点击直达第 5 步实时合成监控仪表盘"
                className={`flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium transition ${
                  colabWebJob.state === "awaiting_bundle_import"
                    ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25"
                    : "border-violet-400/50 bg-violet-500/15 text-violet-200 hover:bg-violet-500/25"
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    colabWebJob.state === "awaiting_bundle_import"
                      ? "bg-emerald-400"
                      : "animate-pulse bg-violet-400"
                  }`}
                />
                {colabWebJob.state === "awaiting_bundle_import" ? (
                  <span>Drive 离线包就绪 · 点击导入</span>
                ) : (
                  <span className="font-mono">
                    Colab Web{" "}
                    {colabWebJob.total > 0
                      ? `${((colabWebJob.done / colabWebJob.total) * 100).toFixed(1)}%`
                      : colabWebJob.state}
                    {colabWebJob.rtf > 0 ? ` · ${colabWebJob.rtf.toFixed(0)}×` : ""}
                  </span>
                )}
              </button>
            )}

          {/* Persistent TTS GPU status pill (Colab / Local GPU / External) */}
          {cloud.active && cloud.state ? (
            <div className="flex items-center gap-2 rounded-full border border-emerald-500/35 bg-emerald-500/10 py-1 pr-1.5 pl-3 text-xs">
              <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-400" />
              <Cpu className="h-3.5 w-3.5 text-emerald-300" />
              <span className="font-medium text-emerald-200">
                {cloud.state.backend === "local"
                  ? "本地"
                  : cloud.state.backend === "external"
                    ? "自建"
                    : "Colab"}{" "}
                {cloud.state.gpu} · {cloud.state.mode.toUpperCase()}
              </span>
              <span className="font-mono text-[11px] text-emerald-300/80">{elapsedMin}m</span>
              <button
                type="button"
                onClick={onStopCloud}
                className="ml-1 flex items-center gap-1 rounded-full bg-rose-500 px-2.5 py-0.5 text-[11px] font-semibold text-white transition hover:bg-rose-400"
                title={cloud.state.backend === "colab" ? "立即释放 Colab GPU 停止计费" : "停止/断开当前 TTS 后端"}
              >
                <Power className="h-3 w-3" /> {cloud.state.backend === "colab" ? "停止计费" : "断开/停止"}
              </button>
            </div>
          ) : (
            <div className="flex items-center gap-1.5 rounded-full border border-zinc-800 bg-zinc-900/80 px-3 py-1 text-xs text-zinc-400">
              <span className="h-2 w-2 rounded-full bg-zinc-600" />
              TTS 引擎未连接
            </div>
          )}

          <button
            type="button"
            onClick={onOpenJobs}
            className="relative flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-300 hover:border-zinc-700 hover:text-zinc-100"
          >
            <Activity className={`h-3.5 w-3.5 ${runningJobsCount > 0 ? "animate-pulse text-amber-400" : ""}`} />
            任务
            {runningJobsCount > 0 && (
              <span className="rounded-full bg-amber-500 px-1.5 text-[10px] font-bold text-zinc-950">
                {runningJobsCount}
              </span>
            )}
          </button>

          <button
            type="button"
            onClick={onOpenSettings}
            className="flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-300 hover:border-zinc-700 hover:text-zinc-100"
          >
            <Settings className="h-3.5 w-3.5" /> AI 设置
          </button>
        </div>
      </div>

      {/* 5-step pipeline navigation bar */}
      {activeSlug && (
        <div className="border-t border-zinc-800/70 bg-[#12151e]">
          <div className="mx-auto flex max-w-[1480px] items-center gap-1 overflow-x-auto px-4 py-1.5">
            {STEPS.map((step) => {
              const Icon = step.icon;
              const isActive = stage === step.key;
              const isDone = Boolean(overview?.stages?.[step.key]);
              return (
                <button
                  key={step.key}
                  type="button"
                  onClick={() => onSelectStage(step.key)}
                  className={`flex shrink-0 items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-medium transition ${
                    isActive
                      ? "bg-amber-500/15 text-amber-200 ring-1 ring-amber-500/40"
                      : "text-zinc-400 hover:bg-zinc-800/70 hover:text-zinc-200"
                  }`}
                >
                  <span
                    className={`flex h-5 w-5 items-center justify-center rounded-full text-[11px] font-bold ${
                      isDone
                        ? "bg-emerald-500/20 text-emerald-300"
                        : isActive
                        ? "bg-amber-500 text-zinc-950"
                        : "bg-zinc-800 text-zinc-400"
                    }`}
                  >
                    {isDone ? <Check className="h-3 w-3" /> : step.num}
                  </span>
                  <Icon className="h-3.5 w-3.5" />
                  <span>{step.label}</span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </header>
  );
}
