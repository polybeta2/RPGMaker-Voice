import {
  ArrowRight,
  Check,
  Cpu,
  Lock,
  RefreshCw,
  Upload,
  User,
  Wand2,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api, mediaUrl } from "../api";
import { AudioPlayer } from "../components/AudioPlayer";
import type { CloudStatus, JobRecord, LocalGpuHardware, Speaker } from "../types";

interface AuditionViewProps {
  slug: string;
  speakers: Speaker[];
  cloud: CloudStatus;
  dataRev: number;
  onJobStarted: (job: JobRecord) => void;
  onRefresh: () => void;
  onNextStage: () => void;
}

export function AuditionView({
  slug,
  speakers,
  cloud,
  dataRev,
  onJobStarted,
  onRefresh,
  onNextStage,
}: AuditionViewProps) {
  const [candidatesCount, setCandidatesCount] = useState(2);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [audioNonce, setAudioNonce] = useState(0);
  const [filterMode, setFilterMode] = useState<"ready" | "main" | "supporting" | "all">("ready");
  const [searchQuery, setSearchQuery] = useState("");
  const [page, setPage] = useState(1);
  const pageSize = 24;
  const [editingCaptions, setEditingCaptions] = useState<Record<string, { voice_caption: string; sample_text: string }>>({});
  const [localHw, setLocalHw] = useState<LocalGpuHardware | null>(null);

  useEffect(() => {
    api
      .detectLocalTts()
      .then((res) => setLocalHw(res.hardware))
      .catch(() => {});
  }, []);

  const enabledSpeakers = useMemo(() => speakers.filter((s) => s.enabled), [speakers]);
  const lockedCount = useMemo(() => enabledSpeakers.filter((s) => s.has_locked_voice).length, [enabledSpeakers]);
  const readyForCast = cloud.active && cloud.state?.mode === "cast";

  const filteredSpeakers = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return enabledSpeakers.filter((s) => {
      if (filterMode === "ready" && s.role_tier !== "main" && s.candidates.length === 0 && !s.has_locked_voice) {
        return false;
      }
      if (filterMode === "main" && s.role_tier !== "main") return false;
      if (filterMode === "supporting" && s.role_tier !== "supporting") return false;
      if (q && !s.display_name.toLowerCase().includes(q) && !s.speaker_id.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [enabledSpeakers, filterMode, searchQuery]);

  const totalPages = Math.max(1, Math.ceil(filteredSpeakers.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pagedSpeakers = useMemo(
    () => filteredSpeakers.slice((safePage - 1) * pageSize, safePage * pageSize),
    [filteredSpeakers, safePage, pageSize],
  );

  const startColabCast = async (reuse = false) => {
    setBusy("cloud");
    setError("");
    try {
      const res = await api.startCloud({ mode: "cast", gpu: "L4", reuse });
      onJobStarted(res.job);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy("");
    }
  };

  const startLocalCast = async () => {
    setBusy("local_cast");
    setError("");
    try {
      const res = await api.startLocalTts({ mode: "cast" });
      onJobStarted(res.job);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy("");
    }
  };

  const generateAll = async () => {
    setBusy("gen_all");
    setError("");
    try {
      const res = await api.castGenerate(slug, { candidates: candidatesCount, force: false });
      setAudioNonce((n) => n + 1);
      onJobStarted(res.job);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy("");
    }
  };

  const rerollSpeaker = async (sp: Speaker) => {
    setBusy(`gen_${sp.speaker_id}`);
    setError("");
    try {
      const edit = editingCaptions[sp.speaker_id];
      if (edit) {
        await api.patchSpeaker(slug, sp.speaker_id, {
          voice_caption: edit.voice_caption,
          sample_text: edit.sample_text,
        });
      }
      const res = await api.castGenerate(slug, {
        speaker_id: sp.speaker_id,
        candidates: candidatesCount,
        force: true,
      });
      setAudioNonce((n) => n + 1);
      onJobStarted(res.job);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy("");
    }
  };

  const lockCandidate = async (speakerId: string, candIndex: number) => {
    setError("");
    try {
      await api.castLock(slug, speakerId, candIndex);
      setAudioNonce((n) => n + 1);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const uploadCustomWav = async (speakerId: string, file: File) => {
    setError("");
    try {
      await api.castUploadRef(slug, speakerId, file);
      setAudioNonce((n) => n + 1);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-zinc-100">④ Colab 角色试听与参考音色锁定（人工把关 #2）</h2>
          <p className="text-xs text-zinc-400">
            用 <code className="text-amber-300">v5-Small</code>（40-step）为每个已启用角色生成候选试听，满意后一键锁定作为全量 MeanFlow 合成的音色锚点
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span className="rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300">
            已锁音色 <strong className="text-emerald-300">{lockedCount}</strong> / {enabledSpeakers.length}
          </span>
          <button
            type="button"
            onClick={onNextStage}
            className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400"
          >
            确认无误，进入全量合成 <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {error && <div className="rounded-lg bg-rose-500/10 p-3 text-xs text-rose-300">{error}</div>}

      {/* Colab Cast Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-[#141822] p-4">
        <div className="flex flex-wrap items-center gap-2.5">
          {localHw?.available && localHw.server_installed && (
            <button
              type="button"
              disabled={busy !== ""}
              onClick={() => void startLocalCast()}
              className="flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3.5 py-2 text-xs font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
            >
              <Cpu className="h-3.5 w-3.5" />
              本地 GPU ({localHw.primary_name}) Cast 模式
            </button>
          )}
          <button
            type="button"
            disabled={busy !== ""}
            onClick={() => void startColabCast(false)}
            className="flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3.5 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-50"
          >
            <Cpu className="h-3.5 w-3.5" />
            {cloud.active && cloud.state?.backend === "colab" ? "重新创建 Colab L4 (Cast)" : "启动 Colab L4 (Cast 模式)"}
          </button>
          {cloud.active && cloud.state?.backend === "colab" && !readyForCast && (
            <button
              type="button"
              disabled={busy !== ""}
              onClick={() => void startColabCast(true)}
              className="flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3.5 py-2 text-xs font-medium text-amber-200 hover:bg-amber-500/25"
            >
              复用当前 L4 切回 Cast 模式
            </button>
          )}
          <div className="flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-300">
            <span>每角色生成</span>
            <select
              value={candidatesCount}
              onChange={(e) => setCandidatesCount(Number(e.target.value))}
              className="bg-transparent font-mono text-amber-300 focus:outline-none"
            >
              <option value={1}>1</option>
              <option value={2}>2</option>
              <option value={3}>3</option>
              <option value={4}>4</option>
            </select>
            <span>个候选</span>
          </div>
        </div>

        <button
          type="button"
          disabled={busy !== "" || !cloud.active}
          onClick={() => void generateAll()}
          className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 disabled:opacity-40"
        >
          <Wand2 className="h-3.5 w-3.5" />
          {busy === "gen_all" ? "提交生成中..." : "一键为全部未锁角色生成试听"}
        </button>
      </div>

      {/* Filter, Search & Pagination Bar (keeps DOM crisp at 24 cards/page) */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800/80 bg-[#121620] px-4 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          {(
            [
              ["ready", "主角 / 已有试听"],
              ["main", "仅主角 (main)"],
              ["supporting", "配角 (supporting)"],
              ["all", `全部 (${enabledSpeakers.length})`],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => {
                setFilterMode(key);
                setPage(1);
              }}
              className={`rounded-md px-2.5 py-1 transition ${
                filterMode === key
                  ? "bg-amber-500/20 font-medium text-amber-300 ring-1 ring-amber-500/40"
                  : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => {
              setSearchQuery(e.target.value);
              setPage(1);
            }}
            placeholder="搜索角色名..."
            className="w-44 rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-200 placeholder:text-zinc-600 focus:border-amber-500/50 focus:outline-none"
          />
          <span className="font-mono text-[11px] text-zinc-400">
            共 {filteredSpeakers.length} 位 · 第 {safePage}/{totalPages} 页
          </span>
          <button
            type="button"
            disabled={safePage <= 1}
            onClick={() => setPage((p) => Math.max(1, p - 1))}
            className="rounded-md border border-zinc-800 bg-zinc-900 px-2 py-1 text-zinc-300 hover:bg-zinc-800 disabled:opacity-35"
          >
            上一页
          </button>
          <button
            type="button"
            disabled={safePage >= totalPages}
            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            className="rounded-md border border-zinc-800 bg-zinc-900 px-2 py-1 text-zinc-300 hover:bg-zinc-800 disabled:opacity-35"
          >
            下一页
          </button>
        </div>
      </div>

      {/* Enabled speakers audition rows */}
      <div className="space-y-3">
        {pagedSpeakers.map((sp) => {
          const edit = editingCaptions[sp.speaker_id] || {
            voice_caption: sp.voice_caption,
            sample_text: sp.sample_text,
          };
          return (
            <div
              key={sp.speaker_id}
              className={`rounded-xl border p-4 transition ${
                sp.has_locked_voice
                  ? "border-emerald-500/35 bg-[#131a1d]"
                  : "border-zinc-800/90 bg-[#141822]"
              }`}
            >
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                {/* Character info & inline caption edit */}
                <div className="flex gap-3 lg:col-span-6">
                  <div className="h-16 w-16 shrink-0 overflow-hidden rounded-lg border border-zinc-800 bg-zinc-950">
                    {sp.portrait_path ? (
                      <img
                        src={mediaUrl(slug, sp.portrait_path)}
                        alt={sp.display_name}
                        loading="lazy"
                        decoding="async"
                        className="h-full w-full object-cover object-top"
                      />
                    ) : (
                      <div className="flex h-full w-full items-center justify-center text-zinc-600">
                        <User className="h-6 w-6" />
                      </div>
                    )}
                  </div>

                  <div className="min-w-0 flex-1 space-y-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold text-zinc-100">{sp.display_name}</span>
                      <span className="font-mono text-[11px] text-zinc-500">{sp.line_count} 句</span>
                      {sp.has_locked_voice && (
                        <span className="flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                          <Lock className="h-2.5 w-2.5" /> 已锁音色
                        </span>
                      )}
                    </div>

                    <input
                      value={edit.voice_caption}
                      onChange={(e) =>
                        setEditingCaptions((m) => ({
                          ...m,
                          [sp.speaker_id]: { ...edit, voice_caption: e.target.value },
                        }))
                      }
                      placeholder="填写日语声线描述 voice_caption..."
                      className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-amber-500/60 focus:outline-none"
                    />
                    <div className="flex gap-2">
                      <input
                        value={edit.sample_text}
                        onChange={(e) =>
                          setEditingCaptions((m) => ({
                            ...m,
                            [sp.speaker_id]: { ...edit, sample_text: e.target.value },
                          }))
                        }
                        placeholder="试听日语台词 sample_text..."
                        className="flex-1 rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-300"
                      />
                      <button
                        type="button"
                        disabled={!cloud.active || busy === `gen_${sp.speaker_id}` || !edit.voice_caption.trim()}
                        onClick={() => void rerollSpeaker(sp)}
                        className="flex shrink-0 items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/15 px-2.5 py-1 text-xs font-medium text-amber-200 hover:bg-amber-500/25 disabled:opacity-40"
                      >
                        <RefreshCw className={`h-3 w-3 ${busy === `gen_${sp.speaker_id}` ? "animate-spin" : ""}`} />
                        重抽试听
                      </button>
                      <label className="flex shrink-0 cursor-pointer items-center gap-1 rounded-md border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-xs text-zinc-300 hover:bg-zinc-700">
                        <Upload className="h-3 w-3" /> 上传WAV
                        <input
                          type="file"
                          accept=".wav,audio/wav"
                          className="hidden"
                          onChange={(e) => {
                            const f = e.target.files?.[0];
                            if (f) void uploadCustomWav(sp.speaker_id, f);
                            e.target.value = "";
                          }}
                        />
                      </label>
                    </div>
                  </div>
                </div>

                {/* Audition players & lock buttons */}
                <div className="flex flex-col justify-center gap-2 lg:col-span-6">
                  {sp.has_locked_voice && (
                    <div className="flex items-center gap-2">
                      <div className="flex-1">
                        <AudioPlayer
                          src={mediaUrl(slug, sp.ref_audio_path, audioNonce)}
                          label="已锁定参考"
                          compact
                        />
                      </div>
                      <span className="flex items-center gap-1 rounded-md bg-emerald-500/15 px-2 py-1 text-[11px] font-medium text-emerald-300">
                        <Check className="h-3 w-3" /> 生效中
                      </span>
                    </div>
                  )}

                  {sp.candidates.length > 0 ? (
                    <div className="space-y-1.5">
                      {sp.candidates.map((cand) => (
                        <div key={cand.index} className="flex items-center gap-2">
                          <div className="flex-1">
                            <AudioPlayer
                              src={mediaUrl(slug, cand.relpath, `${audioNonce}_${cand.size_bytes}`)}
                              label={`候选 #${cand.index}`}
                              compact
                            />
                          </div>
                          <button
                            type="button"
                            onClick={() => void lockCandidate(sp.speaker_id, cand.index)}
                            className="shrink-0 rounded-md border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/25"
                          >
                            锁定此音色
                          </button>
                        </div>
                      ))}
                    </div>
                  ) : !sp.has_locked_voice ? (
                    <div className="rounded-lg border border-dashed border-zinc-800 px-3 py-4 text-center text-xs text-zinc-500">
                      尚未生成试听候选——点击「启动 Colab (Cast 模式)」后即可生成，或直接上传本地参考 WAV
                    </div>
                  ) : null}
                </div>
              </div>
            </div>
          );
        })}

        {enabledSpeakers.length === 0 && (
          <div className="rounded-xl border border-dashed border-zinc-800 py-14 text-center text-xs text-zinc-500">
            当前没有启用的角色，请先返回第 3 步勾选需要配音的角色。
          </div>
        )}
      </div>
    </div>
  );
}
