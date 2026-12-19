import { ArrowRight, Bot, CheckCircle2, Eye, FileJson, Filter, Settings, Sparkles } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { JobRecord, Speaker, WorkspaceOverview } from "../types";

interface AnalyzeViewProps {
  slug: string;
  overview: WorkspaceOverview;
  speakers: Speaker[];
  onJobStarted: (job: JobRecord) => void;
  onOpenSettings: () => void;
  onNextStage: () => void;
}

export function AnalyzeView({
  slug,
  overview,
  speakers,
  onJobStarted,
  onOpenSettings,
  onNextStage,
}: AnalyzeViewProps) {
  const [minLines, setMinLines] = useState(3);
  const [onlyUnanalyzed, setOnlyUnanalyzed] = useState(true);
  const [withImages, setWithImages] = useState(true);
  const [preScreen, setPreScreen] = useState(true);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [dossierInfo, setDossierInfo] = useState<{ path: string; count: number; pre: number } | null>(null);
  const slugRef = useRef(slug);
  slugRef.current = slug;

  useEffect(() => {
    setBusy("");
    setError("");
    setDossierInfo(null);
  }, [slug]);

  const analyzed = overview.summary.analyzed_speakers;
  const total = overview.summary.speaker_count;
  const recentAnalyzed = speakers.filter((s) => s.analysis_status === "done").slice(0, 8);

  const runApiAnalysis = async () => {
    const targetSlug = slug;
    setBusy("api");
    setError("");
    try {
      const res = await api.analyzeSpeakers(targetSlug, {
        mode: "api",
        min_lines: minLines,
        only_unanalyzed: onlyUnanalyzed,
        with_images: withImages,
        pre_screen_minor: preScreen,
      });
      if (slugRef.current !== targetSlug) return;
      if (res.job) onJobStarted(res.job as JobRecord);
    } catch (err) {
      if (slugRef.current !== targetSlug) return;
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (slugRef.current === targetSlug) setBusy("");
    }
  };

  const runDossierExport = async () => {
    const targetSlug = slug;
    setBusy("dossier");
    setError("");
    try {
      const res = await api.analyzeSpeakers(targetSlug, {
        mode: "dossier",
        min_lines: minLines,
        only_unanalyzed: onlyUnanalyzed,
        pre_screen_minor: preScreen,
      });
      if (slugRef.current !== targetSlug) return;
      setDossierInfo({
        path: String(res.dossier_path || ""),
        count: Number(res.count || 0),
        pre: Number(res.pre_screened || 0),
      });
    } catch (err) {
      if (slugRef.current !== targetSlug) return;
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (slugRef.current === targetSlug) setBusy("");
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-zinc-100">② AI 分析角色语言与立绘</h2>
          <p className="text-xs text-zinc-400">
            双模支持：可用配置的 VLM/LLM API 一键批量分析，也可让当前 AI Agent 通过 MCP/资料包直接看图并写回（页面实时同步）
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span className="rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300">
            已分析 <strong className="text-amber-300">{analyzed}</strong> / {total} 位角色
          </span>
          <button
            type="button"
            onClick={onNextStage}
            className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400"
          >
            进入第 3 步：角色筛选 <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {error && <div className="rounded-lg bg-rose-500/10 p-3 text-xs text-rose-300">{error}</div>}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Mode A: Built-in LLM/VLM API */}
        <div className="flex flex-col justify-between rounded-xl border border-amber-500/25 bg-[#141822] p-5">
          <div>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-amber-400" />
                <h3 className="text-sm font-semibold text-zinc-100">模式 A：内置 VLM / LLM API 一键自动分析</h3>
              </div>
              <button
                type="button"
                onClick={onOpenSettings}
                className="flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-[11px] text-zinc-300 hover:bg-zinc-700"
              >
                <Settings className="h-3 w-3" /> 配置 API
              </button>
            </div>
            <p className="mt-1.5 text-xs text-zinc-400">
              自动抽样每个角色 8–15 句代表台词 + 头像/候选立绘，推断角色层级（主角/配角/路人）、是否建议配音、日语声线描述和试听台词。
            </p>

            <div className="mt-4 space-y-3 rounded-lg border border-zinc-800/80 bg-zinc-900/50 p-3.5 text-xs">
              <div className="flex items-center justify-between gap-3">
                <label className="text-zinc-300">仅分析台词数 ≥ N 的角色（节省 Token）</label>
                <input
                  type="number"
                  min={1}
                  max={500}
                  value={minLines}
                  onChange={(e) => setMinLines(Math.max(1, Number(e.target.value) || 1))}
                  className="w-20 rounded-md border border-zinc-700 bg-zinc-950 px-2 py-1 text-center font-mono text-zinc-100"
                />
              </div>
              <label className="flex cursor-pointer items-center gap-2 text-zinc-300">
                <input
                  type="checkbox"
                  checked={preScreen}
                  onChange={(e) => setPreScreen(e.target.checked)}
                  className="accent-amber-500"
                />
                <Filter className="h-3.5 w-3.5 text-emerald-400" />
                先用 0-Token 规则预筛「村民/士兵/旁白/低台词无图路人」为 minor 并默认关闭
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-zinc-300">
                <input
                  type="checkbox"
                  checked={withImages}
                  onChange={(e) => setWithImages(e.target.checked)}
                  className="accent-amber-500"
                />
                <Eye className="h-3.5 w-3.5 text-violet-400" />
                附带裁剪头像与主立绘图片给多模态模型（VLM）参考外观年龄感
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-zinc-300">
                <input
                  type="checkbox"
                  checked={onlyUnanalyzed}
                  onChange={(e) => setOnlyUnanalyzed(e.target.checked)}
                  className="accent-amber-500"
                />
                仅分析尚未完成分析的角色（跳过已有结果）
              </label>
            </div>
          </div>

          <button
            type="button"
            disabled={busy !== ""}
            onClick={() => void runApiAnalysis()}
            className="mt-5 flex w-full items-center justify-center gap-2 rounded-lg bg-amber-500 px-4 py-2.5 text-xs font-semibold text-zinc-950 hover:bg-amber-400 disabled:opacity-50"
          >
            <Sparkles className="h-4 w-4" />
            {busy === "api" ? "正在启动分析任务..." : "开始调用 API 批量分析角色"}
          </button>
        </div>

        {/* Mode B: Agent / MCP Collaboration */}
        <div className="flex flex-col justify-between rounded-xl border border-sky-500/25 bg-[#141822] p-5">
          <div>
            <div className="flex items-center gap-2">
              <Bot className="h-4 w-4 text-sky-400" />
              <h3 className="text-sm font-semibold text-zinc-100">模式 B：AI Agent + MCP 实时协作</h3>
            </div>
            <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">
              无需单独购买外部 API Key！直接让 Antigravity / Claude Code 通过内置轻量 MCP 服务（<code className="text-sky-300">rpgv mcp</code>）调用{" "}
              <code className="text-sky-300">speaker_inspect</code> 读取裁剪好的头像/立绘绝对路径与样例台词，再用{" "}
              <code className="text-sky-300">speaker_update</code> 写回，本页面会在 0.5 秒内自动同步刷新。
            </p>

            <div className="mt-4 rounded-lg border border-zinc-800 bg-zinc-950 p-3 font-mono text-[11px] text-zinc-300">
              <div className="mb-1 text-zinc-500"># MCP Server 配置（Stdio）</div>
              {`{"command": "python", "args": ["-m", "rpgv", "mcp"], "cwd": "<path-to-RPGMaker-Voice>"}`}
            </div>

            {dossierInfo && (
              <div className="mt-3 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-200">
                <div className="flex items-center gap-1.5 font-medium">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  已导出 {dossierInfo.count} 位角色资料包（规则预筛路人 {dossierInfo.pre} 位）
                </div>
                <div className="mt-1 truncate font-mono text-[11px] text-emerald-300/80" title={dossierInfo.path}>
                  {dossierInfo.path}
                </div>
              </div>
            )}
          </div>

          <button
            type="button"
            disabled={busy !== ""}
            onClick={() => void runDossierExport()}
            className="mt-5 flex w-full items-center justify-center gap-2 rounded-lg border border-sky-500/40 bg-sky-500/15 px-4 py-2.5 text-xs font-semibold text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
          >
            <FileJson className="h-4 w-4" />
            {busy === "dossier" ? "导出中..." : "导出角色资料包（profiles/dossier.json）"}
          </button>
        </div>
      </div>

      {/* Live preview of analyzed speakers */}
      {recentAnalyzed.length > 0 && (
        <div className="rounded-xl border border-zinc-800/90 bg-[#141822] p-4">
          <h3 className="mb-3 text-xs font-semibold tracking-wide text-zinc-400 uppercase">
            最近已完成分析的角色预览（实时同步）
          </h3>
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
            {recentAnalyzed.map((sp) => (
              <div key={sp.speaker_id} className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-3 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-zinc-100">{sp.display_name}</span>
                  <div className="flex items-center gap-1.5">
                    <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
                      {sp.role_tier}
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                        sp.enabled ? "bg-emerald-500/15 text-emerald-300" : "bg-zinc-800 text-zinc-500"
                      }`}
                    >
                      {sp.enabled ? "建议配音" : "建议跳过"}
                    </span>
                  </div>
                </div>
                {sp.persona_summary && <p className="mt-1 text-zinc-400">{sp.persona_summary}</p>}
                {sp.voice_caption && (
                  <p className="mt-1 rounded bg-zinc-950/70 px-2 py-1 text-[11px] text-amber-200/90">
                    {sp.voice_caption}
                  </p>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
