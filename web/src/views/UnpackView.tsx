import { ArrowRight, Database, Image as ImageIcon, Languages, RefreshCw } from "lucide-react";
import { useState } from "react";
import { api } from "../api";
import type { JobRecord, WorkspaceOverview } from "../types";

interface UnpackViewProps {
  slug: string;
  overview: WorkspaceOverview;
  onJobStarted: (job: JobRecord) => void;
  onNextStage: () => void;
}

export function UnpackView({ slug, overview, onJobStarted, onNextStage }: UnpackViewProps) {
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [includeTroops, setIncludeTroops] = useState(false);

  const s = overview.summary;
  const activeLines = Math.max(1, s.total_lines - (s.by_status.skipped || 0));
  const jpResolved = activeLines - (s.by_jp_source.none || 0);
  const jpPct = Math.min(100, Math.round((jpResolved / activeLines) * 100));

  const runAction = async (kind: "assets" | "extract") => {
    setBusy(kind);
    setError("");
    try {
      const res =
        kind === "assets"
          ? await api.refreshAssets(slug)
          : await api.reextractWorkspace(slug, includeTroops);
      onJobStarted(res.job);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy("");
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-zinc-100">① 解包、台词提取与视觉资产</h2>
          <p className="text-xs text-zinc-400">
            只读解析游戏数据，自动还原原生/镜像/MTool 日文，并裁剪 4×2 头像与 Show Picture (231) 候选立绘
          </p>
        </div>
        <button
          type="button"
          onClick={onNextStage}
          className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400"
        >
          进入第 2 步：AI 角色分析 <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </div>

      {error && <div className="rounded-lg bg-rose-500/10 p-3 text-xs text-rose-300">{error}</div>}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-zinc-800/90 bg-[#141822] p-4">
          <div className="flex items-center justify-between text-xs text-zinc-400">
            <span>引擎 & 目录</span>
            <span className="rounded bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-300 uppercase">
              {overview.config.engine}
            </span>
          </div>
          <div className="mt-2 truncate font-mono text-xs text-zinc-200" title={overview.config.game_dir}>
            {overview.config.game_dir}
          </div>
          <div className="mt-1 truncate font-mono text-[11px] text-zinc-500" title={overview.config.data_dir}>
            data: {overview.config.data_dir}
          </div>
        </div>

        <div className="rounded-xl border border-zinc-800/90 bg-[#141822] p-4">
          <div className="flex items-center justify-between text-xs text-zinc-400">
            <span>有效对话块</span>
            <Database className="h-4 w-4 text-sky-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-zinc-100">{activeLines.toLocaleString()}</div>
          <div className="mt-1 text-[11px] text-zinc-500">
            总块 {s.total_lines.toLocaleString()} · 角色 {s.speaker_count} 位
          </div>
        </div>

        <div className="rounded-xl border border-zinc-800/90 bg-[#141822] p-4">
          <div className="flex items-center justify-between text-xs text-zinc-400">
            <span>日文覆盖率（0 Token）</span>
            <Languages className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-emerald-300">{jpPct}%</div>
          <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-zinc-800">
            <div className="h-full rounded-full bg-emerald-500 transition-all" style={{ width: `${jpPct}%` }} />
          </div>
        </div>

        <div className="rounded-xl border border-zinc-800/90 bg-[#141822] p-4">
          <div className="flex items-center justify-between text-xs text-zinc-400">
            <span>已提取视觉资产</span>
            <ImageIcon className="h-4 w-4 text-violet-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-zinc-100">
            {overview.assets.faces_count + overview.assets.portraits_count}
          </div>
          <div className="mt-1 text-[11px] text-zinc-500">
            头像 {overview.assets.faces_count} 张 · 候选立绘 {overview.assets.portraits_count} 张
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-zinc-800/90 bg-[#141822] p-5">
          <h3 className="text-sm font-semibold text-zinc-100">日文来源分布</h3>
          <div className="mt-3 space-y-2.5 text-xs">
            {Object.entries(s.by_jp_source).map(([src, cnt]) => {
              const pct = Math.round((cnt / activeLines) * 100);
              return (
                <div key={src}>
                  <div className="mb-1 flex justify-between text-zinc-300">
                    <span className="font-mono">{src}</span>
                    <span className="text-zinc-400">
                      {cnt.toLocaleString()} ({pct}%)
                    </span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-zinc-800">
                    <div
                      className={`h-full rounded-full ${src === "none" ? "bg-amber-500/70" : "bg-sky-500"}`}
                      style={{ width: `${Math.max(1, pct)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="flex flex-col justify-between rounded-xl border border-zinc-800/90 bg-[#141822] p-5">
          <div>
            <h3 className="text-sm font-semibold text-zinc-100">资产补提与重新提取</h3>
            <p className="mt-1 text-xs leading-relaxed text-zinc-400">
              如果是早先用 CLI 创建的旧项目，点击「补提取头像与立绘」即可直接把 4×2 头像与 231 立绘切入工作区；
              若更新了 MTool 译文或需要补入战斗敌群对话，可重新执行提取（不会覆盖你已编辑的角色人设与已合成语音）。
            </p>
            <label className="mt-4 flex cursor-pointer items-center gap-2 text-xs text-zinc-300">
              <input
                type="checkbox"
                checked={includeTroops}
                onChange={(e) => setIncludeTroops(e.target.checked)}
                className="accent-amber-500"
              />
              重新提取时包含战斗敌群对话（Troops）
            </label>
          </div>
          <div className="mt-5 flex flex-wrap gap-2.5">
            <button
              type="button"
              disabled={busy !== ""}
              onClick={() => void runAction("assets")}
              className="flex items-center gap-1.5 rounded-lg border border-violet-500/40 bg-violet-500/15 px-3.5 py-2 text-xs font-medium text-violet-200 hover:bg-violet-500/25 disabled:opacity-50"
            >
              <ImageIcon className="h-3.5 w-3.5" />
              {busy === "assets" ? "提取中..." : "补提取头像与立绘"}
            </button>
            <button
              type="button"
              disabled={busy !== ""}
              onClick={() => void runAction("extract")}
              className="flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 px-3.5 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-700 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${busy === "extract" ? "animate-spin" : ""}`} />
              {busy === "extract" ? "重新提取中..." : "重新提取台词 & 日文"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
