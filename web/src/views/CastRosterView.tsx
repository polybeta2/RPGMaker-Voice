import {
  ArrowRight,
  Check,
  GitMerge,
  Loader2,
  Lock,
  Save,
  Search,
  Sparkles,
  User,
  Users,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, mediaUrl } from "../api";
import type { MergeCandidate, RoleTier, SampleLine, Speaker } from "../types";

interface CastRosterViewProps {
  slug: string;
  speakers: Speaker[];
  dataRev: number;
  onSpeakerUpdated?: (speaker: Speaker) => void;
  onRefresh: () => void;
  onNextStage: () => void;
}

const TIER_STYLES: Record<string, string> = {
  main: "bg-amber-500/20 text-amber-200 border-amber-500/40",
  supporting: "bg-sky-500/20 text-sky-200 border-sky-500/40",
  minor: "bg-zinc-800 text-zinc-400 border-zinc-700",
  system: "bg-zinc-800/70 text-zinc-500 border-zinc-800",
  unknown: "bg-violet-500/15 text-violet-300 border-violet-500/30",
};

type EditableSpeakerField =
  | "display_name"
  | "role_tier"
  | "persona_summary"
  | "voice_caption"
  | "sample_text"
  | "portrait_path";

type SpeakerDraft = Pick<Speaker, EditableSpeakerField>;

const EDITABLE_FIELDS: EditableSpeakerField[] = [
  "display_name",
  "role_tier",
  "persona_summary",
  "voice_caption",
  "sample_text",
  "portrait_path",
];

function extractDraft(sp: Speaker): SpeakerDraft {
  return {
    display_name: sp.display_name,
    role_tier: sp.role_tier,
    persona_summary: sp.persona_summary,
    voice_caption: sp.voice_caption,
    sample_text: sp.sample_text,
    portrait_path: sp.portrait_path,
  };
}

export function CastRosterView({ slug, speakers, dataRev, onSpeakerUpdated, onRefresh, onNextStage }: CastRosterViewProps) {
  const [tierFilter, setTierFilter] = useState<string>("all");
  const [enabledFilter, setEnabledFilter] = useState<string>("all");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const pageSize = 36;
  const [threshold, setThreshold] = useState(10);
  const [selectedId, setSelectedId] = useState<string>("");
  const [detailSamples, setDetailSamples] = useState<SampleLine[]>([]);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState("");
  const [mergeOpen, setMergeOpen] = useState(false);
  const [mergeQuery, setMergeQuery] = useState("");
  const [mergeCandidates, setMergeCandidates] = useState<MergeCandidate[]>([]);
  const [mergeLoading, setMergeLoading] = useState(false);
  const [mergeTarget, setMergeTarget] = useState<string>("");
  const [merging, setMerging] = useState(false);
  const [togglingId, setTogglingId] = useState<string>("");
  const [tierSaving, setTierSaving] = useState(false);
  const [tierSavedTick, setTierSavedTick] = useState(false);
  const [portraitSaving, setPortraitSaving] = useState(false);
  const [draft, setDraft] = useState<Partial<SpeakerDraft>>({});
  const [baseSnapshot, setBaseSnapshot] = useState<SpeakerDraft | null>(null);
  const [conflictFields, setConflictFields] = useState<EditableSpeakerField[]>([]);
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState("");
  const [errorMsg, setErrorMsg] = useState("");
  const slugRef = useRef(slug);
  slugRef.current = slug;
  const selectedIdRef = useRef(selectedId);
  selectedIdRef.current = selectedId;
  const speakerReqSeqRef = useRef(0);
  const speakerAbortRef = useRef<AbortController | null>(null);
  const lastSelectedKeyRef = useRef<string>("");
  const draftRef = useRef<Partial<SpeakerDraft>>(draft);
  draftRef.current = draft;
  const baseSnapshotRef = useRef<SpeakerDraft | null>(baseSnapshot);
  baseSnapshotRef.current = baseSnapshot;

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return speakers.filter((sp) => {
      if (tierFilter !== "all" && sp.role_tier !== tierFilter) return false;
      if (enabledFilter === "enabled" && !sp.enabled) return false;
      if (enabledFilter === "disabled" && sp.enabled) return false;
      if (q) {
        const hay = `${sp.speaker_id} ${sp.display_name} ${sp.persona_summary} ${sp.aliases.join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [speakers, tierFilter, enabledFilter, search]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const paged = useMemo(
    () => filtered.slice((safePage - 1) * pageSize, safePage * pageSize),
    [filtered, safePage, pageSize],
  );

  const selected = useMemo(
    () => speakers.find((s) => s.speaker_id === selectedId) || null,
    [speakers, selectedId]
  );

  // Reset filters/selection when workspace slug changes (defense-in-depth alongside key={activeSlug}).
  useEffect(() => {
    setTierFilter("all");
    setEnabledFilter("all");
    setSearch("");
    setPage(1);
    setSelectedId("");
    setDetailSamples([]);
    setDetailError("");
    setNotice("");
    setErrorMsg("");
    setConflictFields([]);
    setDraft({});
    setBaseSnapshot(null);
    lastSelectedKeyRef.current = "";
  }, [slug]);

  // Reset draft, samples & per-selection state when selected speaker changes;
  // guard async sample fetch against stale/out-of-order responses.
  useEffect(() => {
    speakerAbortRef.current?.abort();

    if (!selected) {
      speakerReqSeqRef.current += 1;
      lastSelectedKeyRef.current = "";
      setDetailSamples([]);
      setDetailLoading(false);
      setDetailError("");
      setDraft({});
      setBaseSnapshot(null);
      setConflictFields([]);
      setMergeOpen(false);
      setMergeCandidates([]);
      setMergeTarget("");
      setMergeQuery("");
      return;
    }

    const targetSlug = slug;
    const targetSpeakerId = selected.speaker_id;
    const selKey = `${targetSlug}::${targetSpeakerId}`;
    lastSelectedKeyRef.current = selKey;

    const snap = extractDraft(selected);
    setDraft(snap);
    setBaseSnapshot(snap);
    setConflictFields([]);
    setTierSaving(false);
    setTierSavedTick(false);
    setPortraitSaving(false);
    setMergeOpen(false);
    setMergeCandidates([]);
    setMergeTarget("");
    setMergeQuery("");
    setNotice("");
    setErrorMsg("");
    setDetailSamples([]);
    setDetailError("");
    setDetailLoading(true);

    const controller = new AbortController();
    speakerAbortRef.current = controller;
    const seq = ++speakerReqSeqRef.current;

    api
      .getSpeaker(targetSlug, targetSpeakerId, controller.signal)
      .then((res) => {
        if (
          controller.signal.aborted ||
          seq !== speakerReqSeqRef.current ||
          slugRef.current !== targetSlug ||
          selectedIdRef.current !== targetSpeakerId ||
          res.speaker.speaker_id !== targetSpeakerId
        ) {
          return;
        }
        setDetailSamples(res.sample_lines);
      })
      .catch((err) => {
        if (controller.signal.aborted || seq !== speakerReqSeqRef.current) return;
        setDetailSamples([]);
        setDetailError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!controller.signal.aborted && seq === speakerReqSeqRef.current) {
          setDetailLoading(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, [slug, selected?.speaker_id]);

  // Reconcile refreshed server speaker fields into non-dirty draft fields
  // and flag conflicts when both server and local draft changed the same field.
  useEffect(() => {
    if (!selected) return;
    const selKey = `${slug}::${selected.speaker_id}`;
    if (lastSelectedKeyRef.current !== selKey) return;
    const base = baseSnapshotRef.current;
    if (!base) return;

    const curDraft = draftRef.current;
    const nextDraft: Partial<SpeakerDraft> = { ...curDraft };
    const nextBase: SpeakerDraft = { ...base };
    const conflicts: EditableSpeakerField[] = [];
    let draftChanged = false;
    let baseChanged = false;

    for (const field of EDITABLE_FIELDS) {
      const serverVal = selected[field];
      const baseVal = base[field];
      const draftVal = curDraft[field] ?? baseVal;
      const isDirty = draftVal !== baseVal;
      const serverChanged = serverVal !== baseVal;

      if (serverChanged) {
        if (!isDirty || draftVal === serverVal) {
          (nextDraft as Record<string, unknown>)[field] = serverVal;
          (nextBase as Record<string, unknown>)[field] = serverVal;
          draftChanged = true;
          baseChanged = true;
        } else {
          conflicts.push(field);
        }
      }
    }

    if (baseChanged) setBaseSnapshot(nextBase);
    if (draftChanged) setDraft(nextDraft);
    setConflictFields((prev) => {
      const same = prev.length === conflicts.length && prev.every((f, i) => f === conflicts[i]);
      return same ? prev : conflicts;
    });
  }, [selected, slug, dataRev]);

  const reloadServerSpeaker = useCallback(() => {
    if (!selected) return;
    const snap = extractDraft(selected);
    setDraft(snap);
    setBaseSnapshot(snap);
    setConflictFields([]);
    setNotice("已加载服务器最新角色设定");
  }, [selected]);

  // Lazy-fetch smart merge candidates ONLY when merge panel is open (debounced 200ms on search query)
  useEffect(() => {
    if (!mergeOpen || !selected) return;
    const controller = new AbortController();
    let cancelled = false;
    const targetSlug = slug;
    const targetSpeakerId = selected.speaker_id;
    setMergeLoading(true);
    const timer = window.setTimeout(() => {
      api
        .getMergeCandidates(targetSlug, targetSpeakerId, mergeQuery, 25, controller.signal)
        .then((res) => {
          if (!cancelled && !controller.signal.aborted && slugRef.current === targetSlug && selectedIdRef.current === targetSpeakerId) {
            setMergeCandidates(res.candidates);
          }
        })
        .catch(() => {
          if (!cancelled && !controller.signal.aborted) setMergeCandidates([]);
        })
        .finally(() => {
          if (!cancelled && !controller.signal.aborted) setMergeLoading(false);
        });
    }, mergeQuery ? 200 : 0);
    return () => {
      cancelled = true;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [slug, selected?.speaker_id, mergeOpen, mergeQuery]);

  const toggleEnabled = async (sp: Speaker) => {
    const targetSlug = slug;
    setErrorMsg("");
    setTogglingId(sp.speaker_id);
    try {
      const res = await api.patchSpeaker(targetSlug, sp.speaker_id, { enabled: !sp.enabled });
      if (slugRef.current !== targetSlug) return;
      onSpeakerUpdated?.(res.speaker);
      onRefresh();
    } catch (err) {
      if (slugRef.current !== targetSlug) return;
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      if (slugRef.current === targetSlug) setTogglingId("");
    }
  };

  const handleQuickTierChange = async (nextTier: RoleTier) => {
    if (!selected) return;
    const targetSlug = slug;
    const targetSpeakerId = selected.speaker_id;
    const prevTier = baseSnapshotRef.current?.role_tier ?? selected.role_tier;
    setDraft((d) => ({ ...d, role_tier: nextTier }));
    if (nextTier === prevTier) return;
    setTierSaving(true);
    setTierSavedTick(false);
    setErrorMsg("");
    try {
      const res = await api.patchSpeaker(targetSlug, targetSpeakerId, { role_tier: nextTier });
      if (slugRef.current !== targetSlug) return;
      if (selectedIdRef.current === targetSpeakerId) {
        setBaseSnapshot((b) => (b ? { ...b, role_tier: res.speaker.role_tier } : extractDraft(res.speaker)));
        setDraft((d) => ({ ...d, role_tier: res.speaker.role_tier }));
        setConflictFields((prev) => prev.filter((f) => f !== "role_tier"));
        setTierSavedTick(true);
      }
      onSpeakerUpdated?.(res.speaker);
      setNotice(`已将「${selected.display_name}」层级修改为 ${nextTier}`);
    } catch (err) {
      if (slugRef.current !== targetSlug) return;
      if (selectedIdRef.current === targetSpeakerId) {
        setDraft((d) => ({ ...d, role_tier: prevTier }));
      }
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      if (slugRef.current === targetSlug) setTierSaving(false);
    }
  };

  const handleQuickPortraitChange = async (rel: string) => {
    if (!selected) return;
    const targetSlug = slug;
    const targetSpeakerId = selected.speaker_id;
    const prevPortrait = baseSnapshotRef.current?.portrait_path ?? selected.portrait_path;
    setDraft((d) => ({ ...d, portrait_path: rel }));
    if (rel === prevPortrait) return;
    setPortraitSaving(true);
    setErrorMsg("");
    try {
      const res = await api.patchSpeaker(targetSlug, targetSpeakerId, { portrait_path: rel });
      if (slugRef.current !== targetSlug) return;
      if (selectedIdRef.current === targetSpeakerId) {
        setBaseSnapshot((b) => (b ? { ...b, portrait_path: res.speaker.portrait_path } : extractDraft(res.speaker)));
        setDraft((d) => ({ ...d, portrait_path: res.speaker.portrait_path }));
        setConflictFields((prev) => prev.filter((f) => f !== "portrait_path"));
      }
      onSpeakerUpdated?.(res.speaker);
      setNotice(`已更新「${selected.display_name}」主展示立绘`);
    } catch (err) {
      if (slugRef.current !== targetSlug) return;
      if (selectedIdRef.current === targetSpeakerId) {
        setDraft((d) => ({ ...d, portrait_path: prevPortrait }));
      }
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      if (slugRef.current === targetSlug) setPortraitSaving(false);
    }
  };

  const runBulk = async (payload: Record<string, unknown>, label: string) => {
    const targetSlug = slug;
    setNotice("");
    setErrorMsg("");
    try {
      await api.bulkSpeakers(targetSlug, payload);
      if (slugRef.current !== targetSlug) return;
      setNotice(`已执行：${label}`);
      onRefresh();
    } catch (err) {
      if (slugRef.current !== targetSlug) return;
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const dirtyFields = useMemo<EditableSpeakerField[]>(() => {
    if (!selected) return [];
    const base = baseSnapshot ?? extractDraft(selected);
    return EDITABLE_FIELDS.filter((field) => (draft[field] ?? base[field]) !== base[field]);
  }, [selected, baseSnapshot, draft]);

  const hasUnsavedChanges = dirtyFields.length > 0;

  const saveDetail = async () => {
    if (!selected || saving) return;
    const targetSlug = slug;
    const targetSpeakerId = selected.speaker_id;
    const base = baseSnapshot ?? extractDraft(selected);
    const payload: Partial<Speaker> = {};
    for (const field of EDITABLE_FIELDS) {
      const nextVal = draft[field] ?? base[field];
      if (nextVal !== base[field]) {
        (payload as Record<string, unknown>)[field] = nextVal;
      }
    }
    if (Object.keys(payload).length === 0) {
      setNotice("当前没有未保存的修改");
      return;
    }

    setSaving(true);
    setErrorMsg("");
    try {
      const res = await api.patchSpeaker(targetSlug, targetSpeakerId, payload);
      if (slugRef.current !== targetSlug) return;
      if (selectedIdRef.current === targetSpeakerId) {
        const snap = extractDraft(res.speaker);
        setBaseSnapshot(snap);
        setDraft(snap);
        setConflictFields([]);
      }
      onSpeakerUpdated?.(res.speaker);
      setNotice(`已保存角色「${res.speaker.display_name || selected.display_name}」设定`);
      onRefresh();
    } catch (err) {
      if (slugRef.current !== targetSlug) return;
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      if (slugRef.current === targetSlug) setSaving(false);
    }
  };

  const handleMerge = async () => {
    if (!selected || !mergeTarget || mergeTarget === selected.speaker_id || merging) return;
    const targetSlug = slug;
    setMerging(true);
    setErrorMsg("");
    try {
      const tgt = mergeCandidates.find((c) => c.speaker_id === mergeTarget) || speakers.find((s) => s.speaker_id === mergeTarget);
      await api.bulkSpeakers(targetSlug, {
        action: "merge",
        source_ids: [selected.speaker_id],
        target_id: mergeTarget,
      });
      if (slugRef.current !== targetSlug) return;
      setSelectedId(mergeTarget);
      setMergeOpen(false);
      setMergeTarget("");
      setNotice(`已将「${selected.display_name}」合并至「${tgt?.display_name || mergeTarget}」`);
      onRefresh();
    } catch (err) {
      if (slugRef.current !== targetSlug) return;
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      if (slugRef.current === targetSlug) setMerging(false);
    }
  };

  const enabledCount = useMemo(() => speakers.filter((s) => s.enabled).length, [speakers]);
  const enabledLines = useMemo(
    () => speakers.filter((s) => s.enabled).reduce((acc, s) => acc + s.line_count, 0),
    [speakers],
  );

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-zinc-100">③ 角色筛选与音色人设确认（人工把关 #1）</h2>
          <p className="text-xs text-zinc-400">
            勾选需要配音的角色（关掉村民 A 等路人），可合并重复角色并精修日语 <code className="text-amber-300">voice_caption</code>
          </p>
        </div>
        <div className="flex items-center gap-2">
          <div className="rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300">
            已启用 <strong className="text-emerald-300">{enabledCount}</strong>/{speakers.length} 位 ·{" "}
            <strong className="text-zinc-100">{enabledLines.toLocaleString()}</strong> 句台词
          </div>
          <button
            type="button"
            onClick={onNextStage}
            className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400"
          >
            进入第 4 步：Colab 试听 <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Filter & bulk presets bar */}
      <div className="flex flex-wrap items-center gap-2 rounded-xl border border-zinc-800/90 bg-[#141822] p-3">
        <div className="relative min-w-[180px] flex-1">
          <Search className="pointer-events-none absolute top-2 left-2.5 h-3.5 w-3.5 text-zinc-500" />
          <input
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="搜索角色名 / ID / 人设..."
            className="w-full rounded-lg border border-zinc-800 bg-zinc-950 py-1.5 pr-3 pl-8 text-xs text-zinc-100 focus:border-amber-500/60 focus:outline-none"
          />
        </div>

        <select
          value={tierFilter}
          onChange={(e) => {
            setTierFilter(e.target.value);
            setPage(1);
          }}
          className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200"
        >
          <option value="all">全部层级</option>
          <option value="main">主角 (main)</option>
          <option value="supporting">配角 (supporting)</option>
          <option value="minor">路人 (minor)</option>
          <option value="system">系统/旁白 (system)</option>
          <option value="unknown">未分级 (unknown)</option>
        </select>

        <select
          value={enabledFilter}
          onChange={(e) => {
            setEnabledFilter(e.target.value);
            setPage(1);
          }}
          className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200"
        >
          <option value="all">全部状态</option>
          <option value="enabled">仅已启用</option>
          <option value="disabled">仅已关闭</option>
        </select>

        <div className="h-5 w-px bg-zinc-800" />

        <button
          type="button"
          onClick={() => void runBulk({ action: "enable_tiers_only", tiers: ["main", "supporting"] }, "仅启用主角+配角")}
          className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1.5 text-xs text-amber-200 hover:bg-amber-500/20"
        >
          仅启用主角+配角
        </button>
        <button
          type="button"
          onClick={() => void runBulk({ action: "disable_by_tier", tiers: ["minor", "system"] }, "关闭全部路人/系统")}
          className="rounded-lg border border-zinc-700 bg-zinc-800 px-2.5 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
        >
          一键关闭路人
        </button>
        <div className="flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2 py-1 text-xs">
          <span className="text-zinc-400">关闭 &lt;</span>
          <input
            type="number"
            min={1}
            value={threshold}
            onChange={(e) => setThreshold(Math.max(1, Number(e.target.value) || 1))}
            className="w-12 bg-transparent text-center font-mono text-zinc-100 focus:outline-none"
          />
          <span className="text-zinc-400">句</span>
          <button
            type="button"
            onClick={() => void runBulk({ action: "disable_below_lines", min_lines: threshold }, `关闭台词 < ${threshold} 句`)}
            className="ml-1 rounded bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-200 hover:bg-zinc-700"
          >
            执行
          </button>
        </div>
      </div>

      {notice && (
        <div className="flex items-center gap-2 rounded-lg bg-emerald-500/10 px-3 py-2 text-xs text-emerald-300">
          <Check className="h-3.5 w-3.5" /> {notice}
        </div>
      )}
      {errorMsg && (
        <div className="flex items-center justify-between gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
          <span>操作失败：{errorMsg}</span>
          <button type="button" onClick={() => setErrorMsg("")} className="text-rose-200 hover:underline">
            关闭
          </button>
        </div>
      )}

      {/* Pagination Bar (keeps DOM crisp at 36 cards/page) */}
      <div className="flex items-center justify-between rounded-xl border border-zinc-800/80 bg-[#121620] px-4 py-2 text-xs text-zinc-400">
        <span>
          匹配 <strong className="text-zinc-200">{filtered.length}</strong> 位角色 · 每页 {pageSize} 位 · 第{" "}
          <strong className="font-mono text-amber-300">{safePage}</strong>/{totalPages} 页
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={safePage <= 1}
            onClick={() => setPage((p) => Math.max(1, p - 1))}
            className="rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-zinc-300 hover:bg-zinc-800 disabled:opacity-35"
          >
            上一页
          </button>
          <button
            type="button"
            disabled={safePage >= totalPages}
            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            className="rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-zinc-300 hover:bg-zinc-800 disabled:opacity-35"
          >
            下一页
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Character portrait card grid */}
        <div className={`${selected ? "lg:col-span-7" : "lg:col-span-12"} grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3`}>
          {paged.map((sp) => {
            const isSel = sp.speaker_id === selectedId;
            return (
              <div
                key={sp.speaker_id}
                onClick={() => setSelectedId(sp.speaker_id)}
                className={`group cursor-pointer rounded-xl border p-3 transition ${
                  isSel
                    ? "border-amber-500/70 bg-amber-500/[0.07]"
                    : sp.enabled
                    ? "border-zinc-800/90 bg-[#141822] hover:border-zinc-700"
                    : "border-zinc-800/50 bg-[#11141c] opacity-60 hover:opacity-90"
                }`}
              >
                <div className="flex items-start gap-3">
                  <div className="relative h-16 w-16 shrink-0 overflow-hidden rounded-lg border border-zinc-800 bg-zinc-950">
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
                    {sp.has_locked_voice && (
                      <span
                        title="已锁定参考音色"
                        className="absolute right-1 bottom-1 rounded-full bg-emerald-500 p-0.5 text-zinc-950"
                      >
                        <Lock className="h-2.5 w-2.5" />
                      </span>
                    )}
                  </div>

                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-1">
                      <span className="truncate text-sm font-semibold text-zinc-100">{sp.display_name}</span>
                      <button
                        type="button"
                        disabled={togglingId === sp.speaker_id}
                        onClick={(e) => {
                          e.stopPropagation();
                          void toggleEnabled(sp);
                        }}
                        className={`relative h-5 w-9 shrink-0 rounded-full transition disabled:opacity-50 ${
                          sp.enabled ? "bg-emerald-500" : "bg-zinc-700"
                        }`}
                        aria-label={sp.enabled ? `关闭 ${sp.display_name} 配音` : `启用 ${sp.display_name} 配音`}
                        title={sp.enabled ? "点击关闭配音" : "点击启用配音"}
                      >
                        <span
                          className={`block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                            sp.enabled ? "translate-x-4.5" : "translate-x-1"
                          }`}
                        />
                      </button>
                    </div>

                    <div className="mt-1 flex flex-wrap items-center gap-1.5">
                      <span
                        className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${
                          TIER_STYLES[sp.role_tier] || TIER_STYLES.unknown
                        }`}
                      >
                        {sp.role_tier}
                      </span>
                      <span className="font-mono text-[11px] text-zinc-400">{sp.line_count} 句</span>
                      {sp.voice_caption && (
                        <span className="rounded bg-amber-500/10 px-1.5 py-0.5 text-[10px] text-amber-300">
                          已设声线
                        </span>
                      )}
                    </div>

                    <p className="mt-1.5 line-clamp-2 text-[11px] text-zinc-400">
                      {sp.persona_summary || sp.ai_reason || sp.voice_caption || "点击查看台词并设置声线"}
                    </p>
                  </div>
                </div>
              </div>
            );
          })}

          {filtered.length === 0 && (
            <div className="col-span-full flex flex-col items-center justify-center rounded-xl border border-dashed border-zinc-800 py-14 text-xs text-zinc-500">
              <Users className="mb-2 h-6 w-6 text-zinc-600" />
              没有匹配当前筛选条件的角色
            </div>
          )}
        </div>

        {/* Detail editor panel */}
        {selected && (
          <div className="lg:col-span-5">
            <div className="sticky top-28 space-y-4 rounded-xl border border-zinc-800 bg-[#141822] p-4 shadow-xl">
              <div className="flex items-center justify-between border-b border-zinc-800 pb-3">
                <div>
                  <div className="text-sm font-semibold text-zinc-100">{selected.display_name}</div>
                  <div className="font-mono text-[11px] text-zinc-500">
                    {selected.speaker_id} · {selected.line_count} 句
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setSelectedId("")}
                  aria-label="关闭角色详情面板"
                  className="rounded p-1 text-zinc-400 hover:bg-zinc-800"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              {conflictFields.length > 0 && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
                  <span>
                    检测到外部更新冲突（字段：{conflictFields.join(", ")}），已保留你的草稿未覆盖。
                  </span>
                  <button
                    type="button"
                    onClick={reloadServerSpeaker}
                    className="shrink-0 rounded border border-amber-400/50 bg-amber-500/20 px-2 py-0.5 text-[10px] font-medium text-amber-100 hover:bg-amber-500/30"
                  >
                    加载服务器最新版本
                  </button>
                </div>
              )}

              {/* Candidate portrait switcher */}
              {selected.portraits.length > 0 && (
                <div>
                  <div className="mb-1.5 flex items-center justify-between text-[11px] font-medium text-zinc-400">
                    <span>头像 / 候选立绘（点击立即切换主展示图）</span>
                    {portraitSaving && <span className="text-amber-300">保存中...</span>}
                  </div>
                  <div className="flex gap-2 overflow-x-auto pb-1">
                    {selected.portraits.map((rel) => {
                      const active = (draft.portrait_path || selected.portrait_path) === rel;
                      return (
                        <button
                          key={rel}
                          type="button"
                          disabled={portraitSaving}
                          onClick={() => void handleQuickPortraitChange(rel)}
                          className={`h-20 w-20 shrink-0 overflow-hidden rounded-lg border-2 bg-zinc-950 transition ${
                            active ? "border-amber-500" : "border-zinc-800 opacity-70 hover:opacity-100"
                          }`}
                        >
                          <img src={mediaUrl(slug, rel)} alt="" loading="lazy" decoding="async" className="h-full w-full object-contain" />
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="grid grid-cols-2 gap-3 text-xs">
                <div>
                  <label className="mb-1 block text-zinc-400">显示名称</label>
                  <input
                    value={draft.display_name || ""}
                    onChange={(e) => setDraft((d) => ({ ...d, display_name: e.target.value }))}
                    className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
                  />
                </div>
                <div>
                  <div className="mb-1 flex items-center justify-between">
                    <label className="text-zinc-400">角色层级（选择即保存）</label>
                    {tierSaving && <span className="text-[10px] text-amber-300">保存中...</span>}
                    {!tierSaving && tierSavedTick && <span className="text-[10px] text-emerald-400">已生效</span>}
                  </div>
                  <select
                    value={draft.role_tier || "unknown"}
                    disabled={tierSaving}
                    onChange={(e) => void handleQuickTierChange(e.target.value as RoleTier)}
                    className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-zinc-100 disabled:opacity-60"
                  >
                    <option value="main">main（主角）</option>
                    <option value="supporting">supporting（配角）</option>
                    <option value="minor">minor（路人）</option>
                    <option value="system">system（系统）</option>
                    <option value="unknown">unknown（未分级）</option>
                  </select>
                </div>
              </div>

              <div className="text-xs">
                <label className="mb-1 block text-zinc-400">性格与语气摘要</label>
                <input
                  value={draft.persona_summary || ""}
                  onChange={(e) => setDraft((d) => ({ ...d, persona_summary: e.target.value }))}
                  className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
                />
              </div>

              <div className="text-xs">
                <div className="mb-1 flex justify-between">
                  <label className="text-zinc-400">日语声线描述 voice_caption（Irodori-TTS v5）</label>
                  <span className="font-mono text-[11px] text-zinc-500">
                    {(draft.voice_caption || "").length}/200
                  </span>
                </div>
                <textarea
                  rows={3}
                  maxLength={200}
                  value={draft.voice_caption || ""}
                  onChange={(e) => setDraft((d) => ({ ...d, voice_caption: e.target.value }))}
                  placeholder="例：高めで甘く可愛い若い女性の声。少し幼く元気な話し方。"
                  className="w-full rounded-lg border border-zinc-800 bg-zinc-950 p-2.5 text-zinc-100 focus:border-amber-500/60 focus:outline-none"
                />
              </div>

              <div className="text-xs">
                <label className="mb-1 block text-zinc-400">日语试听参考台词 sample_text（15–35 字）</label>
                <input
                  value={draft.sample_text || ""}
                  onChange={(e) => setDraft((d) => ({ ...d, sample_text: e.target.value }))}
                  placeholder="例：おはよう！今日も一緒に頑張ろうね！"
                  className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
                />
              </div>

              <button
                type="button"
                disabled={saving || !hasUnsavedChanges}
                onClick={() => void saveDetail()}
                className={`flex w-full items-center justify-center gap-1.5 rounded-lg py-2 text-xs font-semibold transition disabled:opacity-50 ${
                  hasUnsavedChanges
                    ? "bg-amber-400 text-zinc-950 ring-2 ring-amber-400/50 hover:bg-amber-300"
                    : "bg-amber-500 text-zinc-950 hover:bg-amber-400"
                }`}
              >
                <Save className="h-3.5 w-3.5" />{" "}
                {saving
                  ? "保存中..."
                  : hasUnsavedChanges
                    ? `保存角色设定（${dirtyFields.length} 项未保存修改）`
                    : "保存角色设定"}
              </button>

              {/* Smart Lazy Merge duplicate speaker (supports ALL tiers including main & supporting) */}
              <div className="rounded-lg border border-zinc-800/80 bg-zinc-900/50 p-3 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 font-medium text-zinc-300">
                    <GitMerge className="h-3.5 w-3.5 text-sky-400" /> 合并当前角色到其他角色
                  </div>
                  <button
                    type="button"
                    onClick={() => setMergeOpen((o) => !o)}
                    className="flex items-center gap-1 rounded-md border border-sky-500/35 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-500/25"
                  >
                    <Sparkles className="h-3 w-3" />
                    {mergeOpen ? "收起" : "智能查找目标"}
                  </button>
                </div>

                {mergeOpen && (
                  <div className="mt-2.5 space-y-2">
                    <div className="relative">
                      <Search className="pointer-events-none absolute top-2 left-2.5 h-3.5 w-3.5 text-zinc-500" />
                      <input
                        value={mergeQuery}
                        onChange={(e) => setMergeQuery(e.target.value)}
                        placeholder="按名字/ID搜索目标（留空则优先按名字+立绘像素分布智能推荐）"
                        className="w-full rounded-md border border-zinc-800 bg-zinc-950 py-1.5 pr-2.5 pl-8 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-sky-500/50 focus:outline-none"
                      />
                    </div>

                    {mergeLoading ? (
                      <div className="flex items-center justify-center gap-2 py-4 text-[11px] text-zinc-400">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-400" />
                        正在懒加载匹配名字与立绘相似度...
                      </div>
                    ) : (
                      <div className="max-h-56 space-y-1 overflow-y-auto pr-1">
                        {mergeCandidates.map((cand) => {
                          const picked = mergeTarget === cand.speaker_id;
                          return (
                            <button
                              key={cand.speaker_id}
                              type="button"
                              onClick={() => setMergeTarget(cand.speaker_id)}
                              className={`flex w-full items-center gap-2 rounded-md border px-2 py-1.5 text-left transition ${
                                picked
                                  ? "border-sky-400 bg-sky-500/20"
                                  : "border-zinc-800/80 bg-zinc-950/70 hover:border-zinc-700 hover:bg-zinc-900"
                              }`}
                            >
                              <div className="h-8 w-8 shrink-0 overflow-hidden rounded border border-zinc-800 bg-zinc-900">
                                {cand.portrait_path ? (
                                  <img
                                    src={mediaUrl(slug, cand.portrait_path)}
                                    alt=""
                                    loading="lazy"
                                    className="h-full w-full object-cover object-top"
                                  />
                                ) : (
                                  <div className="flex h-full w-full items-center justify-center text-zinc-600">
                                    <User className="h-3.5 w-3.5" />
                                  </div>
                                )}
                              </div>
                              <div className="min-w-0 flex-1">
                                <div className="flex items-center gap-1.5">
                                  <span className="truncate font-medium text-zinc-100">{cand.display_name}</span>
                                  <span
                                    className={`rounded border px-1 py-0 font-mono text-[9px] ${
                                      TIER_STYLES[cand.role_tier] || TIER_STYLES.unknown
                                    }`}
                                  >
                                    {cand.role_tier}
                                  </span>
                                  <span className="font-mono text-[10px] text-zinc-400">{cand.line_count}句</span>
                                </div>
                                {cand.reasons.length > 0 && (
                                  <div className="mt-0.5 flex flex-wrap gap-1">
                                    {cand.reasons.map((rs) => (
                                      <span
                                        key={rs}
                                        className="rounded bg-sky-500/15 px-1.5 py-0 text-[10px] text-sky-300"
                                      >
                                        {rs}
                                      </span>
                                    ))}
                                  </div>
                                )}
                              </div>
                            </button>
                          );
                        })}
                        {mergeCandidates.length === 0 && (
                          <div className="py-3 text-center text-[11px] text-zinc-500">没有匹配的合并目标</div>
                        )}
                      </div>
                    )}

                    <button
                      type="button"
                      disabled={!mergeTarget || merging}
                      onClick={() => void handleMerge()}
                      className="flex w-full items-center justify-center gap-1.5 rounded-md bg-sky-500 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-sky-400 disabled:opacity-40"
                    >
                      {merging ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <GitMerge className="h-3.5 w-3.5" />}
                      {merging ? "正在合并..." : `确认将「${selected.display_name}」并入选中角色`}
                    </button>
                  </div>
                )}
              </div>

              {/* Representative dialogue samples */}
              <div>
                <div className="mb-1.5 text-[11px] font-medium text-zinc-400">
                  代表台词抽样（{detailLoading ? "加载中..." : `${detailSamples.length} 句`}）
                </div>
                {detailError && (
                  <div className="mb-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-300">
                    加载台词失败：{detailError}
                  </div>
                )}
                <div className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
                  {detailSamples.map((ln) => (
                    <div key={ln.line_id} className="rounded-md border border-zinc-800/70 bg-zinc-950/80 p-2 text-[11px]">
                      <div className="text-zinc-200">{ln.jp_text || ln.clean_text}</div>
                      {ln.jp_text && ln.jp_text !== ln.clean_text && (
                        <div className="mt-0.5 text-zinc-500">{ln.clean_text}</div>
                      )}
                    </div>
                  ))}
                  {!detailLoading && !detailError && detailSamples.length === 0 && (
                    <div className="py-3 text-center text-[11px] text-zinc-500">暂无抽样台词</div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
