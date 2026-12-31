import { Activity, CheckCircle2, Clock, Cpu, HardDrive, Radio, RotateCcw, Sparkles, TrendingUp, AlertTriangle } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type {
  AutoDLStatusResponse,
  ColabWebStatusResponse,
  JobRecord,
  KaggleStatusResponse,
} from "../types";

interface LiveSynthMonitorProps {
  slug: string;
  cwStatus: ColabWebStatusResponse | null;
  autodlStatus: AutoDLStatusResponse | null;
  kaggleStatus: KaggleStatusResponse | null;
  activeSynthJob: JobRecord | null;
  lastSynthJob: JobRecord | null;
  onRefresh: () => void;
}

interface TelemetryPoint {
  ts: number;
  rate: number;
  rtf: number;
  done: number;
}

function formatDuration(sec: number | null | undefined): string {
  if (sec == null || !Number.isFinite(sec) || sec < 0) return "--";
  const s = Math.round(sec);
  if (s < 60) return `${s}s`;
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
  return `${m}m ${String(rem).padStart(2, "0")}s`;
}

function formatRelativeAgo(iso: string | undefined, nowMs: number): string {
  if (!iso) return "";
  const t = Date.parse(iso);
  if (!Number.isFinite(t)) return "";
  const diffSec = Math.max(0, Math.round((nowMs - t) / 1000));
  if (diffSec < 5) return "刚刚更新";
  if (diffSec < 60) return `${diffSec} 秒前更新`;
  const min = Math.floor(diffSec / 60);
  if (min < 60) return `${min} 分钟前更新`;
  return `${Math.floor(min / 60)} 小时前更新`;
}

function ThroughputSparkline({ points }: { points: TelemetryPoint[] }) {
  if (points.length < 2) return null;
  const w = 320;
  const h = 48;
  const padX = 4;
  const padY = 6;
  const rates = points.map((p) => p.rate);
  const minR = Math.min(...rates);
  const maxR = Math.max(...rates);
  const span = Math.max(0.5, maxR - minR);
  const coords = points.map((p, i) => {
    const x = padX + (i / (points.length - 1)) * (w - padX * 2);
    const y = h - padY - ((p.rate - minR) / span) * (h - padY * 2);
    return { x, y };
  });
  const lineD = coords.map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const areaD = `${lineD} L${coords[coords.length - 1].x.toFixed(1)},${h - 2} L${coords[0].x.toFixed(1)},${h - 2} Z`;
  const peakRtf = Math.max(...points.map((p) => p.rtf));

  return (
    <div className="rounded-lg border border-zinc-800/80 bg-zinc-950/70 px-3 py-2">
      <div className="mb-1 flex items-center justify-between text-[10px] text-zinc-400">
        <span className="flex items-center gap-1 font-medium text-violet-300">
          <TrendingUp className="h-3 w-3" /> 实时吞吐趋势（近 {points.length} 次采样）
        </span>
        <span className="font-mono text-zinc-400">
          范围 {minR.toFixed(1)}–{maxR.toFixed(1)} 句/秒 · 峰值 {peakRtf.toFixed(1)}× RTF
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="h-12 w-full overflow-visible" role="img" aria-label="实时合成吞吐曲线">
        <defs>
          <linearGradient id="rpgvSparkFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#a78bfa" stopOpacity="0.35" />
            <stop offset="100%" stopColor="#a78bfa" stopOpacity="0.02" />
          </linearGradient>
        </defs>
        <path d={areaD} fill="url(#rpgvSparkFill)" />
        <path d={lineD} fill="none" stroke="#c4b5fd" strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round" />
        <circle
          cx={coords[coords.length - 1].x}
          cy={coords[coords.length - 1].y}
          r="2.8"
          fill="#34d399"
          stroke="#09090b"
          strokeWidth="1.2"
        />
      </svg>
    </div>
  );
}

export function LiveSynthMonitor({
  slug,
  cwStatus,
  autodlStatus,
  kaggleStatus,
  activeSynthJob,
  lastSynthJob,
  onRefresh,
}: LiveSynthMonitorProps) {
  const [history, setHistory] = useState<TelemetryPoint[]>([]);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const historyKeyRef = useRef("");

  const cwJob = cwStatus?.job || null;
  const cwState = cwJob?.state || "idle";
  const cwActive = ["uploading", "waiting_browser_drop", "running"].includes(cwState);
  const cwAwaitingImport = cwState === "awaiting_bundle_import";
  const cwVisible = Boolean(
    cwJob &&
      cwJob.job_id &&
      (cwActive || cwAwaitingImport || cwState === "failed" || (cwState === "completed" && cwJob.total > 0))
  );

  const autodlActive = Boolean(autodlStatus?.job?.active);
  const kaggleActive = Boolean(kaggleStatus?.job?.active);
  const localActive = Boolean(activeSynthJob && activeSynthJob.kind !== "colab_web_synth" && activeSynthJob.kind !== "autodl_synth");

  // Tick relative-time clock every 5s while monitor is visible
  useEffect(() => {
    if (!cwVisible && !autodlActive && !kaggleActive && !localActive) return;
    const id = window.setInterval(() => setNowMs(Date.now()), 5000);
    return () => window.clearInterval(id);
  }, [cwVisible, autodlActive, kaggleActive, localActive]);

  // Reset sparkline history when workspace or job_id changes
  useEffect(() => {
    const key = `${slug}:${cwJob?.job_id || ""}`;
    if (historyKeyRef.current !== key) {
      historyKeyRef.current = key;
      setHistory([]);
    }
  }, [slug, cwJob?.job_id]);

  // Append live rate/RTF telemetry samples for Colab Web
  useEffect(() => {
    if (!cwJob || !cwJob.job_id || cwJob.rate_lps <= 0) return;
    setHistory((prev) => {
      const last = prev[prev.length - 1];
      if (last && last.done === cwJob.done && Math.abs(last.rate - cwJob.rate_lps) < 0.01) {
        return prev;
      }
      const next = [...prev, { ts: Date.now(), rate: cwJob.rate_lps, rtf: cwJob.rtf, done: cwJob.done }];
      return next.length > 48 ? next.slice(next.length - 48) : next;
    });
  }, [cwJob?.job_id, cwJob?.done, cwJob?.rate_lps, cwJob?.rtf]);

  const cwMetrics = useMemo(() => {
    if (!cwJob) return null;
    const total = Math.max(0, cwJob.total || 0);
    const done = Math.max(0, cwJob.done || 0);
    const pct =
      cwJob.progress_pct != null
        ? Math.min(100, Math.max(0, cwJob.progress_pct))
        : total > 0
          ? Math.min(100, (done / total) * 100)
          : 0;
    const rem = Math.max(0, total - done);
    const etaSec =
      cwJob.eta_s != null
        ? cwJob.eta_s
        : cwJob.rate_lps > 0 && rem > 0 && cwActive
          ? rem / cwJob.rate_lps
          : rem === 0
            ? 0
            : null;
    const partsMb = (cwJob.parts_bytes || 0) / (1024 * 1024);
    const driveMb = (cwJob.drive_export_bytes || 0) / (1024 * 1024);
    return { total, done, pct, rem, etaSec, partsMb, driveMb };
  }, [cwJob, cwActive]);

  if (!cwVisible && !autodlActive && !kaggleActive && !localActive) {
    return null;
  }

  return (
    <div className="space-y-3">
      {/* Plan E: Colab Web Live Progress Dashboard (auto-syncs CLI / Agent / Web Studio jobs!) */}
      {cwVisible && cwJob && cwMetrics && (
        <div
          className={`space-y-3 rounded-xl border p-4 shadow-lg ${
            cwAwaitingImport
              ? "border-emerald-500/45 bg-gradient-to-br from-emerald-950/35 via-zinc-950/90 to-zinc-950/95"
              : cwState === "failed"
                ? "border-rose-500/45 bg-gradient-to-br from-rose-950/30 via-zinc-950/90 to-zinc-950/95"
                : "border-violet-500/40 bg-gradient-to-br from-violet-950/30 via-zinc-950/90 to-zinc-950/95"
          }`}
        >
          {/* Header row */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="relative flex h-2.5 w-2.5">
                {cwActive && (
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-violet-400 opacity-75" />
                )}
                <span
                  className={`relative inline-flex h-2.5 w-2.5 rounded-full ${
                    cwActive
                      ? "bg-violet-400"
                      : cwAwaitingImport || cwState === "completed"
                        ? "bg-emerald-400"
                        : "bg-rose-400"
                  }`}
                />
              </span>
              <span className="text-sm font-semibold text-zinc-100">
                实时合成监控 · Colab Web (方案 E)
              </span>
              {cwJob.gpu && (
                <span className="inline-flex items-center gap-1 rounded-full border border-violet-500/30 bg-violet-500/15 px-2 py-0.5 font-mono text-[10px] font-medium text-violet-200">
                  <Cpu className="h-3 w-3" /> {cwJob.gpu}
                </span>
              )}
              <span className="rounded-full bg-zinc-800/90 px-2 py-0.5 text-[10px] text-zinc-300">
                {cwJob.download_mode === "drive" ? "Drive 算传解耦" : "多路 HTTP/2 流式"}
              </span>
              {cwActive && !activeSynthJob && (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] text-emerald-300">
                  <Radio className="h-3 w-3" /> 已自动同步 CLI / Agent 后台任务
                </span>
              )}
            </div>

            <div className="flex items-center gap-2 text-[11px] text-zinc-400">
              <code className="rounded bg-zinc-900 px-1.5 py-0.5 text-[10px] text-zinc-300">{cwJob.job_id}</code>
              {cwJob.updated_at && <span>{formatRelativeAgo(cwJob.updated_at, nowMs)}</span>}
              <button
                type="button"
                onClick={onRefresh}
                className="flex items-center gap-1 rounded-md border border-zinc-700/80 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-200 transition hover:border-violet-500/50 hover:bg-zinc-800"
              >
                <RotateCcw className="h-3 w-3" /> 刷新
              </button>
            </div>
          </div>

          {/* Main animated progress bar */}
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs">
              <div className="flex items-baseline gap-2">
                <span className="font-mono text-lg font-bold text-zinc-100">{cwMetrics.pct.toFixed(1)}%</span>
                <span className="font-mono text-zinc-300">
                  {cwMetrics.done.toLocaleString()} / {cwMetrics.total.toLocaleString()} 句
                </span>
                {cwMetrics.rem > 0 && cwActive && (
                  <span className="text-[11px] text-zinc-500">（剩余 {cwMetrics.rem.toLocaleString()} 句）</span>
                )}
              </div>
              <span
                className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                  cwActive
                    ? "bg-violet-500/20 text-violet-200"
                    : cwAwaitingImport
                      ? "bg-emerald-500/20 text-emerald-200"
                      : cwState === "completed"
                        ? "bg-emerald-500/15 text-emerald-300"
                        : "bg-rose-500/20 text-rose-300"
                }`}
              >
                {cwState === "running"
                  ? "GPU 满速合成中"
                  : cwState === "uploading"
                    ? "上传分片中"
                    : cwState === "waiting_browser_drop"
                      ? "等待浏览器拖入"
                      : cwAwaitingImport
                        ? "Drive 离线包就绪"
                        : cwState === "completed"
                          ? "已全部入库"
                          : cwState}
              </span>
            </div>
            <div className="h-3 w-full overflow-hidden rounded-full bg-zinc-900 ring-1 ring-zinc-800">
              <div
                className={`h-full rounded-full transition-all duration-500 ${
                  cwAwaitingImport || cwState === "completed"
                    ? "bg-gradient-to-r from-emerald-500 to-teal-400"
                    : cwState === "failed"
                      ? "bg-rose-500"
                      : "bg-gradient-to-r from-violet-500 via-fuchsia-500 to-amber-400"
                }`}
                style={{ width: `${Math.max(cwActive && cwMetrics.pct < 1 ? 1.5 : 0, cwMetrics.pct)}%` }}
              />
            </div>
          </div>

          {/* 5 KPI telemetry tiles */}
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
            <div className="rounded-lg border border-zinc-800/80 bg-zinc-900/60 px-3 py-2">
              <div className="text-[10px] text-zinc-500">
                {cwJob.download_mode === "drive" && cwState !== "completed" ? "远端已合成" : "已成功入库"}
              </div>
              <div className="mt-0.5 flex items-baseline gap-1.5 font-mono text-sm font-bold text-emerald-300">
                {cwJob.ok.toLocaleString()}
                {cwJob.fail > 0 && (
                  <span className="text-[11px] font-medium text-rose-400">/ {cwJob.fail} 失败</span>
                )}
              </div>
            </div>

            <div className="rounded-lg border border-zinc-800/80 bg-zinc-900/60 px-3 py-2">
              <div className="flex items-center gap-1 text-[10px] text-zinc-500">
                <Activity className="h-3 w-3 text-violet-400" /> 实时速率
              </div>
              <div className="mt-0.5 font-mono text-sm font-bold text-violet-200">
                {cwJob.rate_lps > 0 ? `${cwJob.rate_lps.toFixed(2)} 句/秒` : "--"}
              </div>
            </div>

            <div className="rounded-lg border border-zinc-800/80 bg-zinc-900/60 px-3 py-2">
              <div className="flex items-center gap-1 text-[10px] text-zinc-500">
                <Sparkles className="h-3 w-3 text-amber-400" /> 实时倍率 (RTF)
              </div>
              <div className="mt-0.5 font-mono text-sm font-bold text-amber-300">
                {cwJob.rtf > 0 ? `${cwJob.rtf.toFixed(1)}×` : "--"}
              </div>
            </div>

            <div className="rounded-lg border border-zinc-800/80 bg-zinc-900/60 px-3 py-2">
              <div className="flex items-center gap-1 text-[10px] text-zinc-500">
                <Clock className="h-3 w-3 text-sky-400" /> 预计剩余 (ETA)
              </div>
              <div className="mt-0.5 font-mono text-sm font-bold text-sky-200">
                {cwActive ? formatDuration(cwMetrics.etaSec) : cwAwaitingImport || cwState === "completed" ? "已完成" : "--"}
              </div>
            </div>

            <div className="rounded-lg border border-zinc-800/80 bg-zinc-900/60 px-3 py-2">
              <div className="flex items-center gap-1 text-[10px] text-zinc-500">
                <HardDrive className="h-3 w-3 text-zinc-400" />
                {cwJob.parts_ready && cwJob.parts_ready > 0 ? "已产分片 / 体积" : "活跃租约"}
              </div>
              <div className="mt-0.5 font-mono text-sm font-bold text-zinc-200">
                {cwJob.parts_ready && cwJob.parts_ready > 0
                  ? `${cwJob.parts_ready} 片${cwMetrics.partsMb > 0 ? ` · ${cwMetrics.partsMb.toFixed(0)}M` : ""}`
                  : cwJob.active_leases > 0
                    ? `${cwJob.active_leases.toLocaleString()} 句`
                    : "--"}
              </div>
            </div>
          </div>

          {/* Real-time throughput sparkline */}
          <ThroughputSparkline points={history} />

          {/* Actionable status banners */}
          {cwAwaitingImport && cwJob.drive_export_path && (
            <div className="flex items-start gap-2 rounded-lg border border-emerald-400/45 bg-emerald-500/15 px-3 py-2.5 text-xs text-emerald-100">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-300" />
              <div>
                <div className="font-semibold text-emerald-200">
                  全部合成已打包写入 Google Drive！请立即在 Colab Web 点击「断开连接并删除运行时」停计费
                </div>
                <div className="mt-1 text-[11px] text-emerald-100/90">
                  文件路径：<code className="text-amber-200">{cwJob.drive_export_path}</code>
                  {cwMetrics.driveMb > 0 ? ` (${cwMetrics.driveMb.toFixed(1)} MiB)` : ""} — 从浏览器高速下载到本地后，在下方「离线包一键导入」粘贴路径即可秒级入库。
                </div>
              </div>
            </div>
          )}

          {cwState === "failed" && cwJob.error && (
            <div className="flex items-start gap-2 rounded-lg border border-rose-500/45 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-300" />
              <div className="font-mono text-[11px] break-all">{cwJob.error}</div>
            </div>
          )}
        </div>
      )}

      {/* AutoDL SSH Active Live Monitor */}
      {autodlActive && autodlStatus?.job && (
        <div className="space-y-2.5 rounded-xl border border-amber-500/40 bg-amber-950/20 p-3.5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-amber-400" />
              <span className="font-semibold text-amber-200">实时合成监控 · AutoDL / SSH 云端 GPU</span>
              {autodlStatus.job.state?.host && (
                <code className="rounded bg-zinc-900 px-1.5 py-0.5 text-[10px] text-zinc-300">
                  {autodlStatus.job.state.host}:{autodlStatus.job.state.port}
                </code>
              )}
              {autodlStatus.job.state?.phase && (
                <span className="rounded-full bg-amber-500/20 px-2 py-0.5 font-mono text-[10px] text-amber-200 uppercase">
                  {autodlStatus.job.state.phase}
                </span>
              )}
            </div>
            <button
              type="button"
              onClick={onRefresh}
              className="flex items-center gap-1 rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-[11px] text-zinc-300 hover:bg-zinc-800"
            >
              <RotateCcw className="h-3 w-3" /> 刷新
            </button>
          </div>
          {(() => {
            const st = autodlStatus.job.state;
            const ok = st?.imported_ok || 0;
            const fail = st?.imported_fail || 0;
            const total = st?.shard_size || ok + fail;
            const pct = total > 0 ? Math.min(100, ((ok + fail) / total) * 100) : 0;
            return (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between font-mono text-[11px] text-zinc-300">
                  <span>
                    已入库 <strong className="text-emerald-300">{ok.toLocaleString()}</strong>
                    {fail > 0 ? <span className="text-rose-400"> / {fail} 失败</span> : ""}
                    {total > 0 ? ` / ${total.toLocaleString()} 句 (${pct.toFixed(1)}%)` : ""}
                  </span>
                  {st?.updated_at && <span className="text-zinc-500">{formatRelativeAgo(st.updated_at, nowMs)}</span>}
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-zinc-900">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-amber-500 to-orange-400 transition-all duration-500"
                    style={{ width: `${Math.max(2, pct)}%` }}
                  />
                </div>
              </div>
            );
          })()}
        </div>
      )}

      {/* Kaggle T4x2 Active Live Monitor */}
      {kaggleActive && kaggleStatus?.job && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-cyan-500/40 bg-cyan-950/20 p-3.5 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-cyan-400" />
            <span className="font-semibold text-cyan-200">实时合成监控 · Kaggle 免费 T4×2</span>
            {kaggleStatus.job.kernel_ref && (
              <code className="rounded bg-zinc-900 px-1.5 py-0.5 text-[10px] text-cyan-300">
                {kaggleStatus.job.kernel_ref}
              </code>
            )}
            <span className="rounded-full bg-cyan-500/20 px-2 py-0.5 font-mono text-[10px] text-cyan-200 uppercase">
              {kaggleStatus.job.remote_status || "running"}
            </span>
          </div>
          <button
            type="button"
            onClick={onRefresh}
            className="flex items-center gap-1 rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-[11px] text-zinc-300 hover:bg-zinc-800"
          >
            <RotateCcw className="h-3 w-3" /> 刷新
          </button>
        </div>
      )}

      {/* Local / Colab CLI In-Process Synth Live Monitor */}
      {localActive && lastSynthJob && (
        <div className="space-y-2 rounded-xl border border-amber-500/35 bg-zinc-950/80 p-3.5 text-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-2 font-semibold text-amber-200">
              <span className="h-2 w-2 animate-pulse rounded-full bg-amber-400" />
              实时合成监控 · #{lastSynthJob.job_id} ({lastSynthJob.kind})
            </span>
            <span className="font-mono text-zinc-300">
              {lastSynthJob.done.toLocaleString()} / {lastSynthJob.total.toLocaleString()}
            </span>
          </div>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-zinc-900">
            <div
              className="h-full rounded-full bg-gradient-to-r from-amber-500 to-orange-400 transition-all duration-300"
              style={{
                width: `${lastSynthJob.total > 0 ? Math.min(100, (lastSynthJob.done / lastSynthJob.total) * 100) : 0}%`,
              }}
            />
          </div>
          {lastSynthJob.current_label && (
            <div className="font-mono text-[11px] text-zinc-400">{lastSynthJob.current_label}</div>
          )}
        </div>
      )}
    </div>
  );
}
