import {
  Ban,
  CheckCircle2,
  Cpu,
  Download,
  FlaskConical,
  Languages,
  Play,
  RotateCcw,
  Save,
  Search,
  Sparkles,
  Trash2,
  X,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { api, mediaUrl } from "../api";
import { AudioPlayer } from "../components/AudioPlayer";
import { LiveSynthMonitor } from "../components/LiveSynthMonitor";
import { Modal } from "../components/Modal";
import type {
  AutoDLProbeResponse,
  AutoDLStatusResponse,
  CloudStatus,
  ColabWebProbeResponse,
  ColabWebStatusResponse,
  DialogueLine,
  JobRecord,
  KaggleDirectorStatusResponse,
  KaggleStatusResponse,
  LocalGpuHardware,
  Speaker,
  WorkspaceOverview,
} from "../types";

interface SynthInjectViewProps {
  slug: string;
  overview: WorkspaceOverview;
  speakers: Speaker[];
  cloud: CloudStatus;
  jobs: JobRecord[];
  dataRev: number;
  onJobStarted: (job: JobRecord) => void;
  onRefresh: () => void;
}

const SYNTH_JOB_KINDS = new Set(["synth", "autodl_synth", "colab_web_synth", "colab_web_import"]);
const WORKER_STATUS_JOB_KINDS = new Set([
  "synth",
  "autodl_synth",
  "colab_web_synth",
  "colab_web_import",
  "kaggle_submit",
  "kaggle_synth",
  "kaggle_pull",
  "kaggle_director_submit",
  "kaggle_director_run",
  "kaggle_director_pull",
]);

function isJobActive(status: JobRecord["status"]): boolean {
  return status === "running" || status === "cancelling";
}

function hasUsableSshCredentials(sshCmd: string, password: string): boolean {
  const trimmed = sshCmd.trim();
  if (!trimmed || !password) return false;
  // Require at least a host-like token (not just "ssh" or bare flags).
  const tokens = trimmed.split(/\s+/).filter(Boolean);
  return tokens.some((tok) => !tok.startsWith("-") && tok !== "ssh" && (tok.includes("@") || tok.includes(".") || /^\w+$/.test(tok)));
}

export function SynthInjectView({
  slug,
  overview,
  speakers,
  cloud,
  jobs,
  dataRev,
  onJobStarted,
  onRefresh,
}: SynthInjectViewProps) {
  const lineEditorTitleId = useId();
  const [concurrency, setConcurrency] = useState(24);
  const [responseFormat, setResponseFormat] = useState<"flac" | "wav" | "opus">("flac");
  const [autoStopCloud, setAutoStopCloud] = useState(true);
  const [dryRun, setDryRun] = useState(false);
  const [busy, setBusy] = useState("");
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);

  // Local / self-hosted TTS state
  const [localHw, setLocalHw] = useState<LocalGpuHardware | null>(null);
  const [localStyleLabel, setLocalStyleLabel] = useState("本地内置小模型");
  const [extUrl, setExtUrl] = useState("http://127.0.0.1:8088");
  const [extKey, setExtKey] = useState("");

  // Kaggle T4x2 free cloud worker state
  const [kaggleStatus, setKaggleStatus] = useState<KaggleStatusResponse | null>(null);
  const [kaggleDirStatus, setKaggleDirStatus] = useState<KaggleDirectorStatusResponse | null>(null);
  const [kaggleStatusError, setKaggleStatusError] = useState("");
  const [kaggleShardSize, setKaggleShardSize] = useState(4000);
  const [kaggleOrder, setKaggleOrder] = useState<"asc" | "desc">("desc");

  // AutoDL / SSH cloud GPU worker state
  const [autodlStatus, setAutodlStatus] = useState<AutoDLStatusResponse | null>(null);
  const [autodlStatusError, setAutodlStatusError] = useState("");
  const [autodlProbe, setAutodlProbe] = useState<AutoDLProbeResponse | null>(null);
  const [autodlSshCmd, setAutodlSshCmd] = useState("");
  const [autodlPassword, setAutodlPassword] = useState("");
  const [autodlShardSize, setAutodlShardSize] = useState(0);
  const [autodlOrder, setAutodlOrder] = useState<"asc" | "desc">("asc");

  // High-Speed Colab Web Bridge state (Plan E: Multi-Tunnel HTTP/2 + Browser-Drop + Drive Offload)
  const [cwStatus, setCwStatus] = useState<ColabWebStatusResponse | null>(null);
  const [cwStatusError, setCwStatusError] = useState("");
  const [cwProbe, setCwProbe] = useState<ColabWebProbeResponse | null>(null);
  const [cwUrls, setCwUrls] = useState("");
  const [cwToken, setCwToken] = useState("");
  const [cwTunnels, setCwTunnels] = useState(3);
  const [cwDriveOffload, setCwDriveOffload] = useState(true);
  const [cwUploadMode, setCwUploadMode] = useState<"tunnel" | "browser-drop">("tunnel");
  const [cwDownloadMode, setCwDownloadMode] = useState<"tunnel" | "drive">("drive");
  const [cwShardSize, setCwShardSize] = useState(0);
  const [cwOrder, setCwOrder] = useState<"asc" | "desc">("asc");
  const [cwCellPreview, setCwCellPreview] = useState("");
  const [cwBundlePath, setCwBundlePath] = useState("");

  // Protagonist mute config for Stage 5C injection (preserved across overview refreshes when dirty)
  const [protagonistId, setProtagonistId] = useState<string>(
    (overview.config.protagonist_speakers && overview.config.protagonist_speakers[0]) || ""
  );
  const [muteProtagonistDefault, setMuteProtagonistDefault] = useState<boolean>(
    Boolean(overview.config.mute_protagonist_default)
  );
  const protagonistDirtyRef = useRef(false);

  // Line inspector state
  const [lines, setLines] = useState<DialogueLine[]>([]);
  const [linesTotal, setLinesTotal] = useState(0);
  const [lineOffset, setLineOffset] = useState(0);
  const [lineSpeaker, setLineSpeaker] = useState("");
  const [lineStatus, setLineStatus] = useState("");
  const [lineSearch, setLineSearch] = useState("");
  const [linesLoading, setLinesLoading] = useState(false);
  const [linesFetchError, setLinesFetchError] = useState("");
  const [editingLine, setEditingLine] = useState<{ slug: string; line: DialogueLine } | null>(null);
  const [savingLine, setSavingLine] = useState(false);
  const [lineError, setLineError] = useState("");

  const slugRef = useRef(slug);
  slugRef.current = slug;
  const linesReqSeqRef = useRef(0);
  const linesAbortRef = useRef<AbortController | null>(null);
  const workerStatusSeqRef = useRef(0);
  const workerStatusAbortRef = useRef<AbortController | null>(null);
  const autodlPollCountRef = useRef(0);

  const activeSynthJob =
    jobs.find((j) => SYNTH_JOB_KINDS.has(j.kind) && j.slug === slug && isJobActive(j.status)) || null;
  const lastSynthJob = jobs.find((j) => SYNTH_JOB_KINDS.has(j.kind) && j.slug === slug) || null;
  const activeAutoDLJob =
    jobs.find((j) => j.kind === "autodl_synth" && j.slug === slug && isJobActive(j.status)) || null;
  const lastAutoDLJob = jobs.find((j) => j.kind === "autodl_synth" && j.slug === slug) || null;
  const activeColabWebJob =
    jobs.find((j) => j.kind === "colab_web_synth" && j.slug === slug && isJobActive(j.status)) || null;
  const lastColabWebJob = jobs.find((j) => j.kind === "colab_web_synth" && j.slug === slug) || null;
  const canStopAutoDL = hasUsableSshCredentials(autodlSshCmd, autodlPassword);
  const canUseColabWeb = Boolean(cwUrls.trim() && cwToken.trim());
  const s = overview.summary;

  // Compact signature of relevant jobs so status refreshes immediately on job transitions/progress.
  const workerJobsSig = useMemo(
    () =>
      jobs
        .filter((j) => j.slug === slug && WORKER_STATUS_JOB_KINDS.has(j.kind))
        .slice(0, 6)
        .map((j) => `${j.job_id}:${j.status}:${j.done}:${j.current_label}`)
        .join("|"),
    [jobs, slug]
  );

  // Reset all project-scoped state on slug change (defense-in-depth alongside key={activeSlug}).
  useEffect(() => {
    linesAbortRef.current?.abort();
    workerStatusAbortRef.current?.abort();
    setBusy("");
    setMsg(null);
    setExtKey("");
    setKaggleStatus(null);
    setKaggleDirStatus(null);
    setKaggleStatusError("");
    setAutodlStatus(null);
    setAutodlStatusError("");
    setAutodlProbe(null);
    setAutodlSshCmd("");
    setAutodlPassword("");
    setCwStatus(null);
    setCwStatusError("");
    setCwProbe(null);
    setCwUrls("");
    setCwToken("");
    setCwCellPreview("");
    setCwBundlePath("");
    autodlPollCountRef.current = 0;
    protagonistDirtyRef.current = false;
    setProtagonistId((overview.config.protagonist_speakers && overview.config.protagonist_speakers[0]) || "");
    setMuteProtagonistDefault(Boolean(overview.config.mute_protagonist_default));
    setLines([]);
    setLinesTotal(0);
    setLineOffset(0);
    setLineSpeaker("");
    setLineStatus("");
    setLineSearch("");
    setLinesFetchError("");
    setEditingLine(null);
    setSavingLine(false);
    setLineError("");
  }, [slug]);

  // Only sync 5C protagonist/mute config from overview refreshes if user hasn't modified them locally.
  useEffect(() => {
    if (protagonistDirtyRef.current) return;
    setProtagonistId((overview.config.protagonist_speakers && overview.config.protagonist_speakers[0]) || "");
    setMuteProtagonistDefault(Boolean(overview.config.mute_protagonist_default));
  }, [overview.config.protagonist_speakers, overview.config.mute_protagonist_default]);

  const fetchLines = useCallback(async () => {
    linesAbortRef.current?.abort();
    const controller = new AbortController();
    linesAbortRef.current = controller;
    const seq = ++linesReqSeqRef.current;
    const targetSlug = slug;

    setLinesLoading(true);
    setLinesFetchError("");
    try {
      const res = await api.queryLines(
        targetSlug,
        {
          speaker_id: lineSpeaker || undefined,
          status: lineStatus || undefined,
          search: lineSearch || undefined,
          enabled_only: true,
          offset: lineOffset,
          limit: 25,
        },
        controller.signal
      );
      if (controller.signal.aborted || seq !== linesReqSeqRef.current || slugRef.current !== targetSlug) {
        return;
      }
      setLines(res.items);
      setLinesTotal(res.total);
    } catch (err) {
      if (controller.signal.aborted || seq !== linesReqSeqRef.current || slugRef.current !== targetSlug) {
        return;
      }
      setLinesFetchError(err instanceof Error ? err.message : String(err));
    } finally {
      if (!controller.signal.aborted && seq === linesReqSeqRef.current && slugRef.current === targetSlug) {
        setLinesLoading(false);
      }
    }
  }, [slug, lineSpeaker, lineStatus, lineSearch, lineOffset]);

  // Debounce search query changes while firing immediately for filter/page/slug/dataRev changes.
  const prevSearchRef = useRef(lineSearch);
  useEffect(() => {
    const searchChanged = prevSearchRef.current !== lineSearch;
    prevSearchRef.current = lineSearch;
    const delay = searchChanged ? 250 : 0;
    const timer = window.setTimeout(() => {
      void fetchLines();
    }, delay);
    return () => {
      window.clearTimeout(timer);
      linesAbortRef.current?.abort();
    };
  }, [fetchLines, dataRev, lineSearch]);

  useEffect(() => {
    let cancelled = false;
    api
      .detectLocalTts()
      .then((res) => {
        if (!cancelled) setLocalHw(res.hardware);
      })
      .catch(() => {});
    api
      .getLocalStyleStatus()
      .then((res) => {
        if (!cancelled) setLocalStyleLabel(res.engine_label || "本地内置小模型");
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const refreshWorkerStatuses = useCallback(() => {
    workerStatusAbortRef.current?.abort();
    const controller = new AbortController();
    workerStatusAbortRef.current = controller;
    const seq = ++workerStatusSeqRef.current;
    const targetSlug = slug;

    const isCurrent = () =>
      !controller.signal.aborted && seq === workerStatusSeqRef.current && slugRef.current === targetSlug;

    api
      .getKaggleStatus(targetSlug, controller.signal)
      .then((res) => {
        if (!isCurrent()) return;
        setKaggleStatus(res);
        setKaggleStatusError("");
      })
      .catch((err) => {
        if (!isCurrent()) return;
        setKaggleStatusError(`Kaggle 状态刷新失败：${err instanceof Error ? err.message : String(err)}`);
      });

    api
      .getKaggleDirectorStatus(targetSlug, controller.signal)
      .then((res) => {
        if (!isCurrent()) return;
        setKaggleDirStatus(res);
      })
      .catch((err) => {
        if (!isCurrent()) return;
        setKaggleStatusError((prev) =>
          prev || `Kaggle 导演状态刷新失败：${err instanceof Error ? err.message : String(err)}`
        );
      });

    api
      .getAutoDLStatus(targetSlug, controller.signal)
      .then((res) => {
        if (!isCurrent()) return;
        setAutodlStatus(res);
        setAutodlStatusError("");
      })
      .catch((err) => {
        if (!isCurrent()) return;
        setAutodlStatusError(`AutoDL 状态刷新失败：${err instanceof Error ? err.message : String(err)}`);
      });

    api
      .getColabWebStatus(targetSlug, controller.signal)
      .then((res) => {
        if (!isCurrent()) return;
        setCwStatus(res);
        setCwStatusError("");
      })
      .catch((err) => {
        if (!isCurrent()) return;
        setCwStatusError(`Colab Web 状态刷新失败：${err instanceof Error ? err.message : String(err)}`);
      });
  }, [slug]);

  useEffect(() => {
    refreshWorkerStatuses();
    return () => {
      workerStatusAbortRef.current?.abort();
    };
  }, [refreshWorkerStatuses, dataRev, workerJobsSig]);

  // Continuous 4s polling while AutoDL or Colab Web worker is active (auto-cleans on stop/unmount/slug change).
  const isAutoDLActive = Boolean(autodlStatus?.job?.active || activeAutoDLJob);
  const isColabWebActive = Boolean(
    activeColabWebJob ||
      (cwStatus?.job && ["uploading", "waiting_browser_drop", "running"].includes(cwStatus.job.state))
  );
  useEffect(() => {
    if (!isAutoDLActive && !isColabWebActive) {
      autodlPollCountRef.current = 0;
      return;
    }
    const id = window.setInterval(() => {
      autodlPollCountRef.current += 1;
      if (isAutoDLActive) {
        api
          .getAutoDLStatus(slugRef.current)
          .then((res) => {
            if (slugRef.current !== slug) return;
            setAutodlStatus(res);
            setAutodlStatusError("");
          })
          .catch((err) => {
            if (slugRef.current !== slug) return;
            setAutodlStatusError(`AutoDL 轮询失败：${err instanceof Error ? err.message : String(err)}`);
          });
      }
      if (isColabWebActive) {
        api
          .getColabWebStatus(slugRef.current)
          .then((res) => {
            if (slugRef.current !== slug) return;
            setCwStatus(res);
            setCwStatusError("");
          })
          .catch((err) => {
            if (slugRef.current !== slug) return;
            setCwStatusError(`Colab Web 轮询失败：${err instanceof Error ? err.message : String(err)}`);
          });
      }
    }, 4000);
    return () => window.clearInterval(id);
  }, [isAutoDLActive, isColabWebActive, slug]);

  const markReadyFromJp = async () => {
    setBusy("ready");
    setMsg(null);
    try {
      const res = await api.prepareReady(slug);
      setMsg({ ok: true, text: `已将 ${res.prepared} 句已有日文的台词置为待合成就绪（0 Token 消耗）。` });
      onRefresh();
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy("");
    }
  };

  const runLineScript = async (
    mode: "translate_missing" | "annotate_style" | "annotate_local" | "annotate_hybrid"
  ) => {
    setBusy(mode);
    setMsg(null);
    try {
      const res = await api.prepareScript(slug, { mode });
      onJobStarted(res.job);
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy("");
    }
  };

  const startColabSynth = async (reuse: boolean) => {
    setBusy("cloud_synth");
    setMsg(null);
    try {
      const res = await api.startCloud({ mode: "synth", gpu: "L4", max_batch: 12, reuse });
      onJobStarted(res.job);
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy("");
    }
  };

  const startLocalSynth = async () => {
    setBusy("local_start");
    setMsg(null);
    try {
      const res = await api.startLocalTts({ mode: "synth" });
      onJobStarted(res.job);
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy("");
    }
  };

  const installLocalServer = async () => {
    setBusy("local_install");
    setMsg(null);
    try {
      const res = await api.installLocalTts(false);
      onJobStarted(res.job);
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy("");
    }
  };

  const connectExternalServer = async () => {
    setBusy("local_connect");
    setMsg(null);
    try {
      const res = await api.connectLocalTts({ url: extUrl, api_key: extKey, mode: "synth" });
      setMsg({ ok: true, text: `已连接本地/自建 TTS 服务：${res.state?.url || extUrl}` });
      onRefresh();
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy("");
    }
  };

  const runKaggleAction = async (kind: "submit" | "synth" | "pull" | "cleanup") => {
    setBusy(`kaggle_${kind}`);
    setMsg(null);
    try {
      if (kind === "submit") {
        const res = await api.submitKaggleShard(slug, {
          shard_size: kaggleShardSize,
          order: kaggleOrder,
          audio_quality: "balanced",
        });
        onJobStarted(res.job);
      } else if (kind === "synth") {
        const res = await api.runKaggleSynth(slug, {
          shard_size: kaggleShardSize,
          loop_all: false,
          order: kaggleOrder,
          audio_quality: "balanced",
        });
        onJobStarted(res.job);
      } else if (kind === "pull") {
        const res = await api.pullKaggleResults(slug, false);
        onJobStarted(res.job);
      } else {
        const res = await api.cleanupKaggle(slug, false);
        setMsg({ ok: true, text: `已释放 Kaggle 分片租约：${JSON.stringify(res)}` });
        onRefresh();
        refreshWorkerStatuses();
      }
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy("");
    }
  };

  const runKaggleDirectorAction = async (action: "run" | "submit" | "pull" | "cleanup") => {
    setBusy(`kdir_${action}`);
    setMsg(null);
    try {
      if (action === "cleanup") {
        await api.kaggleDirectorCleanup(slug);
        setMsg({ ok: true, text: "已清理云端免费导演临时数据集与内核。" });
        refreshWorkerStatuses();
        return;
      }
      const res =
        action === "run"
          ? await api.kaggleDirectorRun(slug, { include_emotion_lines: true, cleanup_remote: true })
          : action === "submit"
            ? await api.kaggleDirectorSubmit(slug, { include_emotion_lines: true })
            : await api.kaggleDirectorPull(slug, { run_local_fusion: true });
      onJobStarted(res.job);
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy("");
    }
  };

  const runAutoDLAction = async (kind: "probe" | "synth" | "resume" | "stop") => {
    const targetSlug = slug;
    if (kind === "stop" && !hasUsableSshCredentials(autodlSshCmd, autodlPassword)) {
      setMsg({
        ok: false,
        text: "无法停止远端进程：请先填写完整的 AutoDL SSH 登录指令（含主机地址）与密码，否则无法确认远端是否仍在运行计费！",
      });
      return;
    }
    setBusy(`autodl_${kind}`);
    setMsg(null);
    try {
      if (kind === "probe") {
        const res = await api.probeAutoDL({ ssh_command: autodlSshCmd, password: autodlPassword });
        if (slugRef.current !== targetSlug) return;
        setAutodlProbe(res);
        setMsg({
          ok: true,
          text: `连接成功：${res.primary_gpu} (${res.vram_gb} GB) · 推荐 ${res.recommended.instances_per_gpu}×${res.recommended.max_batch} (~${res.recommended.est_rtf}× RTF) · 远端已缓存 ${res.cached_voices} 个音色`,
        });
      } else if (kind === "stop") {
        const res = await api.stopAutoDL(targetSlug, { ssh_command: autodlSshCmd, password: autodlPassword });
        if (slugRef.current !== targetSlug) return;
        const killed = res.ok === true && res.remote_killed === true;
        if (killed) {
          setMsg({
            ok: true,
            text: `${String(res.billing_reminder || "已确认终止远端 AutoDL 进程并释放租约，请前往 AutoDL 控制台关机停计费！")}${
              res.leases_released !== undefined ? `（释放租约：${String(res.leases_released)}）` : ""
            }`,
          });
        } else {
          setMsg({
            ok: false,
            text: `⚠️ 远端停止未完全确认（ok=${String(res.ok)}, remote_killed=${String(res.remote_killed)}, leases_released=${String(res.leases_released ?? 0)}）：${
              res.error || "远端进程可能仍在运行并持续按时计费，请立即登录 AutoDL 网页控制台检查并关机！"
            }`,
          });
        }
        onRefresh();
        refreshWorkerStatuses();
      } else {
        const res = await api.runAutoDLSynth(targetSlug, {
          ssh_command: autodlSshCmd,
          password: autodlPassword,
          shard_size: autodlShardSize,
          order: autodlOrder,
          checkpoint_lines: 2000,
          audio_quality: "balanced",
          resume: kind === "resume",
        });
        if (slugRef.current !== targetSlug) return;
        onJobStarted(res.job);
        refreshWorkerStatuses();
      }
    } catch (err) {
      if (slugRef.current !== targetSlug) return;
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
      if (kind === "stop") {
        refreshWorkerStatuses();
      }
    } finally {
      if (slugRef.current === targetSlug) setBusy("");
    }
  };

  const handleCancelActiveSynth = async () => {
    if (!activeSynthJob || busy === "cancel_synth") return;
    const targetSlug = slug;
    setBusy("cancel_synth");
    setMsg(null);
    try {
      await api.cancelJob(activeSynthJob.job_id);
      if (slugRef.current !== targetSlug) return;
      setMsg({ ok: true, text: `已请求中止任务 #${activeSynthJob.job_id}（正在等待当前分片收尾并保留断点）。` });
      refreshWorkerStatuses();
    } catch (err) {
      if (slugRef.current !== targetSlug) return;
      setMsg({
        ok: false,
        text: `中止任务 #${activeSynthJob.job_id} 失败：${err instanceof Error ? err.message : String(err)}`,
      });
    } finally {
      if (slugRef.current === targetSlug) setBusy("");
    }
  };

  const runSynth = async (limit = 0) => {
    setBusy("synth");
    setMsg(null);
    try {
      const res = await api.startSynth(slug, {
        dry_run: dryRun,
        concurrency,
        response_format: responseFormat,
        limit: limit > 0 ? limit : undefined,
        auto_stop_cloud: dryRun ? false : autoStopCloud,
      });
      onJobStarted(res.job);
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy("");
    }
  };

  const runInject = async (uninstall = false) => {
    setBusy(uninstall ? "uninstall" : "inject");
    setMsg(null);
    try {
      const res = uninstall
        ? await api.uninstallGame(slug)
        : await api.injectGame(slug, {
            protagonist_speakers: protagonistId ? [protagonistId] : [],
            mute_protagonist_default: muteProtagonistDefault,
          });
      setMsg({
        ok: true,
        text: uninstall
          ? `已干净卸载并恢复原始备份：${JSON.stringify(res)}`
          : `注入成功！游戏内按 F5 切换主角语音、F7 静音、F8 调音量：${JSON.stringify(res)}`,
      });
      onRefresh();
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy("");
    }
  };

  const saveEditedLine = async () => {
    if (!editingLine || savingLine) return;
    if (editingLine.slug !== slug) {
      setLineError("当前项目已切换，已阻止将旧项目的台词编辑写入新项目。");
      return;
    }
    const targetSlug = editingLine.slug;
    const targetLine = editingLine.line;
    setSavingLine(true);
    setLineError("");
    try {
      await api.patchLine(targetSlug, targetLine.line_id, {
        jp_text: targetLine.jp_text || "",
        style_caption: targetLine.style_caption || "",
        tts_text: targetLine.tts_text || "",
        status: "prepared",
      });
      if (slugRef.current !== targetSlug) return;
      setEditingLine(null);
      void fetchLines();
      onRefresh();
    } catch (err) {
      if (slugRef.current !== targetSlug) return;
      setLineError(err instanceof Error ? err.message : String(err));
    } finally {
      if (slugRef.current === targetSlug) setSavingLine(false);
    }
  };

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-lg font-semibold text-zinc-100">⑤ 可选台词润色、全量批量合成与游戏注入</h2>
        <p className="text-xs text-zinc-400">
          所有操作仅针对已启用角色：先确认台词就绪 → 选择任意算力节点（本地 GPU / AutoDL 4090 / 免费 Kaggle T4×2 / Colab）<code className="text-amber-300">v5-Small-MF</code> 全量合成 → 一键非破坏性注入游戏
        </p>
      </div>

      {msg && (
        <div
          className={`rounded-lg p-3 text-xs ${
            msg.ok ? "bg-emerald-500/10 text-emerald-300" : "bg-rose-500/10 text-rose-300"
          }`}
        >
          {msg.text}
        </div>
      )}

      {/* 5A: Optional Line Prep */}
      <div className="space-y-2.5 rounded-xl border border-zinc-800 bg-[#141822] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-zinc-100">5A · 已选角色台词就绪与语气/情感标注</h3>
            <p className="mt-0.5 text-xs text-zinc-400">
              已启用角色共 <strong className="text-zinc-200">{s.enabled_total_lines.toLocaleString()}</strong> 句：
              待就绪日文 <strong className="text-amber-300">{s.enabled_pending_jp.toLocaleString()}</strong> 句 ·
              缺少日文 <strong className="text-rose-300">{s.enabled_missing_jp.toLocaleString()}</strong> 句 ·
              已加情感标签 <strong className="text-sky-300">{s.enabled_styled.toLocaleString()}</strong> 句
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={busy !== "" || s.enabled_pending_jp === 0}
              onClick={() => void markReadyFromJp()}
              className="flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-40"
            >
              <Zap className="h-3.5 w-3.5" /> 已有日文直接就绪（0 Token）
            </button>
            <button
              type="button"
              disabled={busy !== "" || s.enabled_missing_jp === 0}
              onClick={() => void runLineScript("translate_missing")}
              className="flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-40"
            >
              <Languages className="h-3.5 w-3.5" /> AI 仅补缺翻译 ({s.enabled_missing_jp})
            </button>
            <button
              type="button"
              disabled={busy !== ""}
              onClick={() => void runLineScript("annotate_local")}
              className="flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 text-xs font-medium text-amber-200 hover:bg-amber-500/25 disabled:opacity-40"
              title={`无需 API Key，使用 ${localStyleLabel} + 场景时序平滑/表情锚定极速自动标注`}
            >
              <Cpu className="h-3.5 w-3.5" /> 本地场景平滑加语气（0 Token）
            </button>
            <button
              type="button"
              disabled={busy !== ""}
              onClick={() => void runLineScript("annotate_hybrid")}
              className="flex items-center gap-1.5 rounded-lg border border-fuchsia-500/45 bg-fuchsia-500/15 px-3 py-1.5 text-xs font-medium text-fuchsia-200 hover:bg-fuchsia-500/25 disabled:opacity-40"
              title="推荐：先让 LLM 通读整场戏输出低耗 Scene Beat Map，再由本地模型融合生成逐句复合语气（输出省 10~20 倍）"
            >
              <Sparkles className="h-3.5 w-3.5" /> 场景导演混合加语气（推荐）
            </button>
            <button
              type="button"
              disabled={busy !== ""}
              onClick={() => void runLineScript("annotate_style")}
              className="flex items-center gap-1.5 rounded-lg border border-violet-500/40 bg-violet-500/15 px-3 py-1.5 text-xs font-medium text-violet-200 hover:bg-violet-500/25 disabled:opacity-40"
              title="全量 LLM 场景滑动窗口精标（含旁白/表情切换/跨批记忆，适合重点剧情）"
            >
              <Sparkles className="h-3.5 w-3.5" /> AI 场景精标（全量）
            </button>
          </div>
        </div>
        <div className="rounded-lg border border-zinc-800/80 bg-zinc-900/50 px-3 py-2 text-[11px] text-zinc-400">
          💡 <strong className="text-zinc-200">语气标注四档可选（均已支持场景连续性防跳戏）</strong>：
          <span className="text-amber-300">① 本地场景平滑</span>（当前引擎：<code className="text-zinc-200">{localStyleLabel}</code>，0 API 费用）；
          <span className="text-cyan-300">② 云端免费小模型导演 (Kaggle T4×2)</span>（打包几 MB 文本上传免费双 T4 跑专用微调导演模型 + 语气模型，<strong>0 Token 成本</strong>，回传秒融合）；
          <span className="text-fuchsia-300">③ 外部 LLM 场景导演混合</span>（Token 省 10~20 倍）；
          <span className="text-violet-300">④ AI 场景全量精标</span>（适合核心主线精修）。
        </div>

        {/* Cloud Free SLM Director (Kaggle T4x2, 0 API Token) */}
        <div className="rounded-lg border border-cyan-500/25 bg-cyan-950/15 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="space-y-0.5">
            <div className="flex flex-wrap items-center gap-2 font-medium text-cyan-200">
              <span>☁️ 云端免费小模型导演（Kaggle T4×2 · 0 API Token）</span>
              {kaggleDirStatus?.cli.ready ? (
                <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                  CLI 已登录 ({kaggleDirStatus.cli.username})
                </span>
              ) : (
                <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-400">
                  未检测到 Kaggle 登录
                </span>
              )}
              {kaggleDirStatus?.director?.remote_status && kaggleDirStatus.director.remote_status !== "idle" && (
                <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 text-[10px] text-cyan-200">
                  远端状态：{kaggleDirStatus.director.remote_status}
                  {kaggleDirStatus.director.state?.canonical_scenes
                    ? ` (${kaggleDirStatus.director.state.canonical_scenes} 场景 / ${kaggleDirStatus.director.state.bundle_mb ?? 0} MB)`
                    : ""}
                </span>
              )}
            </div>
            <p className="text-[11px] text-zinc-400">
              模型：<code className="text-zinc-300">{kaggleDirStatus?.default_model.base_model || "自动解析"}</code>
              {kaggleDirStatus?.default_model.adapter_ref ? " + 微调 LoRA" : ""} · 全游戏文本 gzip 打包秒传双 T4 批量出导演分镜与情绪，自动回传融合。
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              disabled={busy !== "" || !kaggleDirStatus?.cli.ready}
              onClick={() => void runKaggleDirectorAction("run")}
              className="flex items-center gap-1 rounded-lg border border-cyan-400/50 bg-cyan-500/20 px-2.5 py-1 text-xs font-medium text-cyan-100 hover:bg-cyan-500/30 disabled:opacity-40"
            >
              <Zap className="h-3 w-3" /> 一键云端导演+融合
            </button>
            <button
              type="button"
              disabled={busy !== "" || !kaggleDirStatus?.cli.ready}
              onClick={() => void runKaggleDirectorAction("submit")}
              className="rounded-lg border border-zinc-700 bg-zinc-800/80 px-2.5 py-1 text-xs text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
              title="仅提交后台任务（关机不断），稍后点拉取融合"
            >
              仅提交
            </button>
            <button
              type="button"
              disabled={busy !== "" || !kaggleDirStatus?.director?.kernel_ref}
              onClick={() => void runKaggleDirectorAction("pull")}
              className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-xs text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-40"
            >
              拉取并融合
            </button>
            {kaggleDirStatus?.director?.kernel_ref && (
              <button
                type="button"
                disabled={busy !== ""}
                onClick={() => void runKaggleDirectorAction("cleanup")}
                className="rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1 text-xs text-zinc-400 hover:text-red-300 disabled:opacity-40"
                title="清理 Kaggle 上的临时导演数据集与内核"
              >
                清理
              </button>
            )}
          </div>
        </div>
      </div>

      {/* 5B: Full Batch Synthesis Dashboard */}
      <div className="rounded-xl border border-amber-500/25 bg-[#141822] p-5 space-y-4">
        <LiveSynthMonitor
          slug={slug}
          cwStatus={cwStatus}
          autodlStatus={autodlStatus}
          kaggleStatus={kaggleStatus}
          activeSynthJob={activeSynthJob}
          lastSynthJob={lastSynthJob}
          onRefresh={refreshWorkerStatuses}
        />

        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-zinc-100">5B · 全量批量合成（v5-Small-MF 4-step MeanFlow）</h3>
            <p className="mt-0.5 text-xs text-zinc-400">
              去重待合成 <strong className="text-amber-300">{overview.estimate.unique_pending_synth.toLocaleString()}</strong> 句 ·
              已完成 <strong className="text-emerald-300">{s.unique_done.toLocaleString()}</strong> 句 ·
              预估：RTX 4090 <strong className="text-orange-300">~{overview.estimate.est_minutes_4090 ?? Math.round((overview.estimate.unique_pending_synth / 1500) * 10) / 10} 分钟</strong>（AutoDL 约 ¥{overview.estimate.est_cny_4090 ?? 0}） ·
              Kaggle T4×2 <strong className="text-cyan-300">~{overview.estimate.est_minutes_t4x2 ?? Math.round((overview.estimate.unique_pending_synth / 280) * 10) / 10} 分钟</strong>（免费） ·
              Colab L4 <strong className="text-zinc-200">~{overview.estimate.est_minutes_l4} 分钟</strong>（~{overview.estimate.est_cu_l4} CU）
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            {cloud.active ? (
              cloud.state?.mode !== "synth" && cloud.state?.backend === "colab" && (
                <button
                  type="button"
                  disabled={busy !== ""}
                  onClick={() => void startColabSynth(true)}
                  className="flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 text-xs font-medium text-amber-200 hover:bg-amber-500/25"
                >
                  <Cpu className="h-3.5 w-3.5" /> 复用 L4 切换 Synth 模式
                </button>
              )
            ) : (
              <>
                {localHw?.available && (
                  localHw.server_installed ? (
                    <button
                      type="button"
                      disabled={busy !== ""}
                      onClick={() => void startLocalSynth()}
                      className="flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/25"
                      title={`使用本机 ${localHw.primary_name} (${localHw.vram_gb} GB) 直接运行，无需 Colab`}
                    >
                      <Cpu className="h-3.5 w-3.5" /> 启动本地 GPU ({localHw.primary_name})
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={busy !== ""}
                      onClick={() => void installLocalServer()}
                      className="flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/25"
                    >
                      <Download className="h-3.5 w-3.5" /> 安装本地 Irodori-TTS-Server
                    </button>
                  )
                )}
                <button
                  type="button"
                  disabled={busy !== ""}
                  onClick={() => void startColabSynth(false)}
                  className="flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25"
                >
                  <Cpu className="h-3.5 w-3.5" /> 启动 Colab L4 (Synth 模式)
                </button>
              </>
            )}
          </div>
        </div>

        {/* Optional self-hosted / LAN / Docker / Local TTS URL connector */}
        {!cloud.active && (
          <div className="flex flex-wrap items-center gap-2 rounded-lg border border-zinc-800/80 bg-zinc-950/60 px-3 py-2 text-xs">
            <span className="text-zinc-400">已有本地 / 局域网 / Docker Irodori-TTS 服务？</span>
            <input
              type="text"
              value={extUrl}
              onChange={(e) => setExtUrl(e.target.value)}
              placeholder="http://127.0.0.1:8088"
              className="w-48 rounded border border-zinc-700 bg-zinc-900 px-2 py-1 font-mono text-zinc-100"
            />
            <input
              type="password"
              value={extKey}
              onChange={(e) => setExtKey(e.target.value)}
              placeholder="可选 API Key"
              className="w-32 rounded border border-zinc-700 bg-zinc-900 px-2 py-1 font-mono text-zinc-100"
            />
            <button
              type="button"
              disabled={busy !== "" || !extUrl.trim()}
              onClick={() => void connectExternalServer()}
              className="rounded border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-sky-200 hover:bg-sky-500/25 disabled:opacity-40"
            >
              直连服务
            </button>
            {localHw && (
              <span className="ml-auto text-[11px] text-zinc-500">
                {localHw.available
                  ? `检测到本机 GPU: ${localHw.primary_name} (${localHw.vram_gb} GB · 建议 batch=${localHw.recommended.max_batch})`
                  : "未检测到本机 NVIDIA GPU，可使用 Colab 或填远程地址"}
              </span>
            )}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-4 rounded-lg border border-zinc-800/80 bg-zinc-900/50 p-3 text-xs">
          <label className="flex items-center gap-1.5 text-zinc-300">
            并发数
            <input
              type="number"
              min={1}
              max={64}
              value={concurrency}
              onChange={(e) => setConcurrency(Math.max(1, Number(e.target.value) || 24))}
              className="w-16 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-center font-mono text-zinc-100"
            />
          </label>
          <label className="flex items-center gap-1.5 text-zinc-300">
            传输格式
            <select
              value={responseFormat}
              onChange={(e) => setResponseFormat(e.target.value as "flac" | "wav" | "opus")}
              className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-zinc-100"
            >
              <option value="flac">flac (推荐)</option>
              <option value="wav">wav</option>
              <option value="opus">opus</option>
            </select>
          </label>
          <label className="flex cursor-pointer items-center gap-1.5 text-emerald-300">
            <input
              type="checkbox"
              checked={autoStopCloud}
              onChange={(e) => setAutoStopCloud(e.target.checked)}
              className="accent-emerald-500"
            />
            合成结束后自动关闭 Colab GPU 停计费
          </label>
          <label className="flex cursor-pointer items-center gap-1.5 text-zinc-400">
            <input
              type="checkbox"
              checked={dryRun}
              onChange={(e) => setDryRun(e.target.checked)}
              className="accent-amber-500"
            />
            <FlaskConical className="h-3.5 w-3.5" /> Dry-Run（本地 0-GPU 演练）
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={Boolean(activeSynthJob) || (!dryRun && !cloud.active) || overview.estimate.unique_pending_synth === 0}
            onClick={() => void runSynth(30)}
            className="flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3.5 py-2 text-xs font-medium text-amber-200 hover:bg-amber-500/25 disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5" /> 先抽样合成 30 句试听
          </button>
          <button
            type="button"
            disabled={Boolean(activeSynthJob) || (!dryRun && !cloud.active) || overview.estimate.unique_pending_synth === 0}
            onClick={() => void runSynth(0)}
            className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-5 py-2 text-xs font-semibold text-zinc-950 hover:bg-amber-400 disabled:opacity-40"
          >
            <Zap className="h-3.5 w-3.5" /> 开始全量合成 ({overview.estimate.unique_pending_synth.toLocaleString()} 句)
          </button>
          {activeSynthJob && (
            <button
              type="button"
              disabled={busy === "cancel_synth" || activeSynthJob.status === "cancelling"}
              onClick={() => void handleCancelActiveSynth()}
              className="flex items-center gap-1.5 rounded-lg bg-rose-500/20 px-3.5 py-2 text-xs font-medium text-rose-300 hover:bg-rose-500/30 disabled:opacity-50"
            >
              <Ban className="h-3.5 w-3.5" />
              {busy === "cancel_synth" || activeSynthJob.status === "cancelling"
                ? "正在中止..."
                : `中止合成（#${activeSynthJob.job_id} · 保留断点）`}
            </button>
          )}
        </div>

        {/* Kaggle T4x2 Free Cloud Worker (30h/week, parallel-safe with Colab / Local via SQLite leases) */}
        <div className="space-y-2.5 rounded-lg border border-cyan-500/25 bg-cyan-950/15 p-3.5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <span className="font-semibold text-cyan-200">
                  Kaggle 免费双卡 T4×2 算力节点（每周 30h 免费 · 可与 Colab / 本地 GPU 并行无重复）
                </span>
                {kaggleStatus?.cli.ready ? (
                  <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                    CLI 已认证：{kaggleStatus.cli.username}
                  </span>
                ) : (
                  <span className="rounded-full bg-zinc-800 px-2 py-0.5 text-[10px] text-zinc-400">
                    {kaggleStatus?.cli.available ? "Kaggle CLI 未登录" : "未检测到 kaggle CLI"}
                  </span>
                )}
              </div>
              <p className="mt-0.5 text-[11px] text-zinc-400">
                自动租用 SQLite 非重叠分片（默认逆序 <code className="text-cyan-300">desc</code> 与 Colab <code className="text-zinc-200">asc</code> 互补），
                在 Kaggle 双 T4 上以原生 <code className="text-cyan-300">FP16/FP16</code> 全速离网运行，笔记本合盖也不中断。
              </p>
            </div>
            <button
              type="button"
              onClick={refreshWorkerStatuses}
              className="flex items-center gap-1 rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800"
            >
              <RotateCcw className="h-3 w-3" /> 刷新状态
            </button>
          </div>

          {kaggleStatusError && (
            <div className="rounded bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-300">
              {kaggleStatusError}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2.5">
            <label className="flex items-center gap-1.5 text-zinc-300">
              分片句数
              <input
                type="number"
                min={50}
                max={50000}
                step={500}
                value={kaggleShardSize}
                onChange={(e) => setKaggleShardSize(Math.max(50, Number(e.target.value) || 4000))}
                className="w-20 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-center font-mono text-zinc-100"
              />
            </label>
            <label className="flex items-center gap-1.5 text-zinc-300">
              顺序
              <select
                value={kaggleOrder}
                onChange={(e) => setKaggleOrder(e.target.value as "asc" | "desc")}
                className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-zinc-100"
              >
                <option value="desc">desc (推荐·与Colab反向)</option>
                <option value="asc">asc (正序)</option>
              </select>
            </label>
            <button
              type="button"
              disabled={busy !== "" || !kaggleStatus?.cli.ready || overview.estimate.unique_pending_synth === 0}
              onClick={() => void runKaggleAction("submit")}
              className="flex items-center gap-1.5 rounded-lg border border-cyan-500/45 bg-cyan-500/15 px-3 py-1.5 font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-40"
              title="上传私密分片并异步启动 Kaggle T4×2 Kernel，随后可同时开 Colab 一起跑"
            >
              <Zap className="h-3.5 w-3.5" /> 异步提交分片
            </button>
            <button
              type="button"
              disabled={busy !== "" || !kaggleStatus?.cli.ready || overview.estimate.unique_pending_synth === 0}
              onClick={() => void runKaggleAction("synth")}
              className="flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3 py-1.5 font-semibold text-zinc-950 hover:bg-cyan-400 disabled:opacity-40"
              title="提交 → 自动轮询状态 → 完成后自动下载 Ogg 并写入数据库"
            >
              <Play className="h-3.5 w-3.5" /> 自动提交并拉取
            </button>
            <button
              type="button"
              disabled={busy !== "" || !kaggleStatus?.cli.ready || !kaggleStatus?.job?.state?.kernel_ref}
              onClick={() => void runKaggleAction("pull")}
              className="flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-40"
            >
              <Download className="h-3.5 w-3.5" /> 拉取产物导入
            </button>
            {(kaggleStatus?.job?.active_leases?.length || 0) > 0 && (
              <button
                type="button"
                disabled={busy !== ""}
                onClick={() => void runKaggleAction("cleanup")}
                className="flex items-center gap-1 rounded border border-rose-500/35 bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-300 hover:bg-rose-500/20 disabled:opacity-40"
              >
                释放租约
              </button>
            )}
          </div>

          {kaggleStatus?.job?.state?.kernel_ref && (
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-zinc-400">
              <span>
                Kernel：<code className="text-zinc-200">{kaggleStatus.job.state.kernel_ref}</code>
              </span>
              <span>
                远端状态：<strong className="uppercase text-cyan-300">{kaggleStatus.job.remote_status}</strong>
              </span>
              {kaggleStatus.job.state.shard_size ? (
                <span>分片规模：{kaggleStatus.job.state.shard_size.toLocaleString()} 句</span>
              ) : null}
              {(kaggleStatus.job.active_leases || []).map((l) => (
                <span key={l.worker_id} className="rounded bg-zinc-800/80 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
                  租约 {l.worker_id}: {l.leased_count} 句
                </span>
              ))}
            </div>
          )}
        </div>

        {/* AutoDL / SSH Cloud GPU Streaming Worker (RTX 4090 / 5090 / 3090, 115x-169x RTF!) */}
        <div className="space-y-2.5 rounded-lg border border-orange-500/25 bg-orange-950/15 p-3.5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold text-orange-200">
                  AutoDL / SSH 云端高速显卡节点（RTX 4090 实测 115×–169× RTF · ~¥2/小时）
                </span>
                {autodlStatus?.ssh.available ? (
                  <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                    SSH 就绪 (paramiko {autodlStatus.ssh.version})
                  </span>
                ) : (
                  <span className="rounded-full bg-rose-500/15 px-2 py-0.5 text-[10px] text-rose-300">
                    需安装 pip install -e ".[ssh]"
                  </span>
                )}
              </div>
              <p className="mt-0.5 text-[11px] text-zinc-400">
                支持粘贴 AutoDL / RunPod / 局域网 Linux GPU 的 SSH 登录指令：4 路 Opus 压缩秒传音色、自动复用缓存权重、每 2,000 句边算边拉入本地数据库（密码仅存内存不落盘）。
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={autodlSshCmd}
              onChange={(e) => setAutodlSshCmd(e.target.value)}
              placeholder="粘贴 SSH 登录指令，如: ssh -p 12345 root@connect.xxx.seetacloud.com"
              className="min-w-[280px] flex-1 rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100"
            />
            <input
              type="password"
              value={autodlPassword}
              onChange={(e) => setAutodlPassword(e.target.value)}
              placeholder="SSH 密码（不落盘）"
              className="w-44 rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100"
            />
            <button
              type="button"
              disabled={busy !== "" || !autodlStatus?.ssh.available || !autodlSshCmd.trim() || !autodlPassword}
              onClick={() => void runAutoDLAction("probe")}
              className="rounded-lg border border-orange-400/45 bg-orange-500/15 px-3 py-1.5 font-medium text-orange-200 hover:bg-orange-500/25 disabled:opacity-40"
            >
              探测显卡
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <label className="flex items-center gap-1.5 text-zinc-300">
              分片句数 (0=全量)
              <input
                type="number"
                min={0}
                max={300000}
                step={5000}
                value={autodlShardSize}
                onChange={(e) => setAutodlShardSize(Math.max(0, Number(e.target.value) || 0))}
                className="w-24 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-center font-mono text-zinc-100"
              />
            </label>
            <label className="flex items-center gap-1.5 text-zinc-300">
              顺序
              <select
                value={autodlOrder}
                onChange={(e) => setAutodlOrder(e.target.value as "asc" | "desc")}
                className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-zinc-100"
              >
                <option value="asc">asc (正序·推荐)</option>
                <option value="desc">desc (逆序)</option>
              </select>
            </label>
            <button
              type="button"
              disabled={
                busy !== "" ||
                Boolean(activeSynthJob) ||
                !autodlStatus?.ssh.available ||
                !canStopAutoDL ||
                overview.estimate.unique_pending_synth === 0
              }
              onClick={() => void runAutoDLAction("synth")}
              className="flex items-center gap-1.5 rounded-lg bg-orange-500 px-3.5 py-1.5 font-semibold text-zinc-950 hover:bg-orange-400 disabled:opacity-40"
            >
              <Zap className="h-3.5 w-3.5" /> 启动流式高速合成
            </button>
            <button
              type="button"
              disabled={busy !== "" || Boolean(activeSynthJob) || !autodlStatus?.ssh.available || !canStopAutoDL}
              onClick={() => void runAutoDLAction("resume")}
              className="rounded-lg border border-zinc-700 bg-zinc-800/80 px-2.5 py-1.5 text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
              title="断线后重新挂载已在远端运行的 worker 继续拉取分片"
            >
              断点续传
            </button>
            {(autodlStatus?.job?.active || activeAutoDLJob || (autodlStatus?.job?.active_leases?.length || 0) > 0) && (
              <button
                type="button"
                disabled={busy !== "" || !canStopAutoDL}
                onClick={() => void runAutoDLAction("stop")}
                title={canStopAutoDL ? "向远端发送终止命令并释放租约" : "需先填入 SSH 指令与密码后才能确认终止远端进程"}
                className="rounded border border-rose-500/35 bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-300 hover:bg-rose-500/20 disabled:opacity-40"
              >
                {busy === "autodl_stop" ? "正在停止..." : "停止并释放租约"}
              </button>
            )}
          </div>

          {autodlStatusError && (
            <div className="rounded bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-300">
              {autodlStatusError}
            </div>
          )}

          {(autodlStatus?.job?.active || activeAutoDLJob || (autodlStatus?.job?.active_leases?.length || 0) > 0) &&
            !canStopAutoDL && (
              <div className="rounded border border-amber-500/35 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-200">
                页面刷新后内存中的 SSH 密码已清空；如需停止远端 AutoDL 进程并释放租约，请先重新填入 SSH 指令与密码（避免误报已停止导致持续计费）。
              </div>
            )}

          {autodlProbe && (
            <div className="rounded bg-zinc-900/70 px-2.5 py-1.5 text-[11px] text-orange-200">
              GPU: <strong>{autodlProbe.primary_gpu}</strong> ({autodlProbe.vram_gb} GB) ·
              自动配置 <code>{autodlProbe.recommended.instances_per_gpu}×{autodlProbe.recommended.max_batch}</code> (预估 ~{autodlProbe.recommended.est_rtf}× RTF) ·
              远端缓存音色 <strong>{autodlProbe.cached_voices}</strong> 个 ·
              权重缓存 {autodlProbe.weights_cached ? "✅ 已就绪" : "首次自动拉取"}
            </div>
          )}

          {(autodlStatus?.job?.state?.shard_id || lastAutoDLJob) && (
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-zinc-400">
              {autodlStatus?.job?.state?.shard_id && (
                <span>
                  最近批次：<code className="text-zinc-200">{autodlStatus.job.state.shard_id}</code>
                </span>
              )}
              <span>
                运行状态：
                <strong
                  className={`uppercase ${
                    isAutoDLActive
                      ? "text-orange-300"
                      : lastAutoDLJob?.status === "completed" || autodlStatus?.job?.state?.phase === "done"
                        ? "text-emerald-300"
                        : lastAutoDLJob?.status === "failed"
                          ? "text-rose-300"
                          : "text-zinc-300"
                  }`}
                >
                  {isAutoDLActive
                    ? autodlStatus?.job?.state?.phase || activeAutoDLJob?.status || "running"
                    : lastAutoDLJob?.status || autodlStatus?.job?.state?.phase || "stopped"}
                </strong>
              </span>
              {autodlStatus?.job?.state?.shard_id && (
                <span>
                  已入库：{autodlStatus.job.state.imported_ok?.toLocaleString() ?? 0}/
                  {autodlStatus.job.state.shard_size?.toLocaleString() ?? 0}
                  {(autodlStatus.job.state.imported_fail ?? 0) > 0
                    ? `（失败 ${autodlStatus.job.state.imported_fail}）`
                    : ""}
                </span>
              )}
              {(autodlStatus?.job?.active_leases?.length || 0) > 0 && (
                <span className="rounded bg-zinc-800/80 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
                  活跃租约：
                  {(autodlStatus?.job?.active_leases || []).reduce((acc, l) => acc + l.leased_count, 0).toLocaleString()} 句
                </span>
              )}
            </div>
          )}

          <div className="text-[11px] text-amber-300/90">
            ⚠️ <strong>计费提醒</strong>：AutoDL 等容器平台内关闭进程不会停止按时计费；全部合成完毕后请务必立即在 <strong>AutoDL 网页控制台点击【关机】</strong>（强烈建议搭配 AI Agent 托管值守防超时空转）。
          </div>
        </div>

        {/* Plan E: High-Speed Colab Web Bridge (Multi-Tunnel HTTP/2 + Browser-Drop + Drive Offload) */}
        <div className="space-y-2.5 rounded-lg border border-violet-500/30 bg-violet-950/15 p-3.5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold text-violet-200">
                  方案 E · Colab Web 高速桥接（高优抢 A100 / G4 · 8×32 BDec 满血 + Drive 算传解耦）
                </span>
                <span className="rounded-full bg-violet-500/15 px-2 py-0.5 text-[10px] font-medium text-violet-300">
                  4MB 分片断点续传 · Opus 5.6× 压缩 · 算传解耦省 CU
                </span>
              </div>
              <p className="mt-0.5 text-[11px] text-zinc-400">
                网页端选 <code className="text-violet-300">G4</code> 常自动回退到 <code className="text-violet-300">A100</code>（80GB 自动启{" "}
                <code className="text-violet-300">8×32 + BDec=1</code> 提速 +24%）。大任务强烈推荐开启{" "}
                <strong className="text-violet-200">Google Drive 算传解耦</strong>：GPU 算完 15 秒打包进 Drive 立即关机停计费，再用浏览器高速拉回本地一键导入！
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <label className="flex items-center gap-1 text-[11px] text-zinc-300">
                隧道数
                <select
                  value={cwTunnels}
                  onChange={(e) => setCwTunnels(Number(e.target.value) || 3)}
                  className="rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 font-mono text-zinc-100"
                >
                  <option value={1}>1</option>
                  <option value={2}>2</option>
                  <option value={3}>3 (推荐)</option>
                  <option value={4}>4</option>
                </select>
              </label>
              <label className="flex cursor-pointer items-center gap-1 text-[11px] text-violet-200" title="在启动 Cell 中自动挂载 Google Drive 以支持算完即关机的离线导出">
                <input
                  type="checkbox"
                  checked={cwDriveOffload}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    setCwDriveOffload(checked);
                    if (checked) setCwDownloadMode("drive");
                  }}
                  className="accent-violet-500"
                />
                挂载 Drive 解耦
              </label>
              <button
                type="button"
                disabled={busy !== ""}
                onClick={async () => {
                  setBusy("cw_cell");
                  setMsg(null);
                  try {
                    const res = await api.getColabWebCell(cwTunnels, "http2", cwDriveOffload);
                    setCwCellPreview(res.cell);
                    if (navigator.clipboard?.writeText) {
                      await navigator.clipboard.writeText(res.cell);
                      setMsg({
                        ok: true,
                        text: `已复制 ${res.tunnels} 路 HTTP/2 Colab Web 启动单元格代码（Drive 解耦：${res.drive_offload ? "已开启" : "未开启"}）！`,
                      });
                    } else {
                      setMsg({ ok: true, text: "已生成 Colab Web 启动单元格代码，请从下方复制运行。" });
                    }
                  } catch (err) {
                    setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
                  } finally {
                    setBusy("");
                  }
                }}
                className="rounded-lg border border-violet-500/45 bg-violet-500/15 px-2.5 py-1 text-[11px] font-medium text-violet-200 hover:bg-violet-500/25 disabled:opacity-40"
              >
                一键复制 Colab Web 启动 Cell
              </button>
            </div>
          </div>

          {cwCellPreview && (
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px] text-zinc-400">
                <span>在 Google Colab Web 选好 GPU 后粘贴运行下面这 1 个单元格：</span>
                <button
                  type="button"
                  onClick={() => setCwCellPreview("")}
                  className="text-zinc-500 hover:text-zinc-200"
                >
                  收起
                </button>
              </div>
              <pre className="max-h-36 overflow-auto rounded border border-zinc-800 bg-zinc-950 p-2 font-mono text-[10px] text-violet-200">
                {cwCellPreview}
              </pre>
            </div>
          )}

          <div className="grid grid-cols-1 gap-2 md:grid-cols-12">
            <input
              type="text"
              value={cwUrls}
              onChange={(e) => setCwUrls(e.target.value)}
              placeholder="粘贴 COLAB_WEB_URLS（支持 1-4 个逗号分隔的 trycloudflare URL）"
              className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100 md:col-span-6"
            />
            <input
              type="password"
              value={cwToken}
              onChange={(e) => setCwToken(e.target.value)}
              placeholder="粘贴 COLAB_WEB_TOKEN（仅驻留内存，不落盘）"
              className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-100 md:col-span-4"
            />
            <button
              type="button"
              disabled={busy !== "" || !canUseColabWeb}
              onClick={async () => {
                setBusy("cw_probe");
                setMsg(null);
                try {
                  const res = await api.probeColabWeb({ urls: cwUrls, token: cwToken });
                  setCwProbe(res);
                  setMsg({
                    ok: res.ok,
                    text: res.ok
                      ? `Colab Web 探测成功：${res.gpu} · ${res.healthy_tunnels}/${res.total_tunnels} 条隧道健康 · 缓存音色 ${res.cached_voices_count} 个`
                      : "未探测到可用隧道，请检查 Colab 单元格仍在运行。",
                  });
                } catch (err) {
                  setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
                } finally {
                  setBusy("");
                }
              }}
              className="rounded-lg border border-violet-500/45 bg-violet-500/15 px-3 py-1.5 font-medium text-violet-200 hover:bg-violet-500/25 disabled:opacity-40 md:col-span-2"
            >
              {busy === "cw_probe" ? "探测中..." : "探测隧道"}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <label className="flex items-center gap-1.5 text-zinc-300">
              上传方式
              <select
                value={cwUploadMode}
                onChange={(e) => setCwUploadMode(e.target.value as "tunnel" | "browser-drop")}
                className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-zinc-100"
              >
                <option value="tunnel">多路 HTTP/2 分片直传 (全自动)</option>
                <option value="browser-drop">浏览器直传兜底 (/content/rpgv_drop)</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5 text-zinc-300">
              回传方式
              <select
                value={cwDownloadMode}
                onChange={(e) => setCwDownloadMode(e.target.value as "tunnel" | "drive")}
                className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-zinc-100"
              >
                <option value="drive">Google Drive 算传解耦 (大任务推荐·省CU)</option>
                <option value="tunnel">多路 HTTP/2 边算边拉 (小任务全自动)</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5 text-zinc-300">
              分片句数 (0=全量)
              <input
                type="number"
                min={0}
                max={300000}
                step={2000}
                value={cwShardSize}
                onChange={(e) => setCwShardSize(Math.max(0, Number(e.target.value) || 0))}
                className="w-24 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-center font-mono text-zinc-100"
              />
            </label>
            <label className="flex items-center gap-1.5 text-zinc-300">
              顺序
              <select
                value={cwOrder}
                onChange={(e) => setCwOrder(e.target.value as "asc" | "desc")}
                className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 font-mono text-zinc-100"
              >
                <option value="asc">asc (正序)</option>
                <option value="desc">desc (逆序)</option>
              </select>
            </label>
            <button
              type="button"
              disabled={busy !== "" || Boolean(activeSynthJob) || !canUseColabWeb || overview.estimate.unique_pending_synth === 0}
              onClick={async () => {
                setBusy("cw_synth");
                setMsg(null);
                try {
                  const res = await api.runColabWebSynth(slug, {
                    urls: cwUrls,
                    token: cwToken,
                    upload_mode: cwUploadMode,
                    download_mode: cwDownloadMode,
                    shard_size: cwShardSize,
                    order: cwOrder,
                    audio_quality: "balanced",
                  });
                  onJobStarted(res.job);
                  refreshWorkerStatuses();
                } catch (err) {
                  setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
                } finally {
                  setBusy("");
                }
              }}
              className="flex items-center gap-1.5 rounded-lg bg-violet-500 px-3.5 py-1.5 font-semibold text-zinc-950 hover:bg-violet-400 disabled:opacity-40"
            >
              <Zap className="h-3.5 w-3.5" /> 启动 Colab Web 合成
            </button>
            <button
              type="button"
              disabled={busy !== "" || !canUseColabWeb}
              onClick={async () => {
                setBusy("cw_export_drive");
                setMsg(null);
                try {
                  const res = await api.exportColabWebDrive(slug, { urls: cwUrls, token: cwToken });
                  setMsg({
                    ok: Boolean(res.ok),
                    text: res.ok
                      ? `已将 ${res.parts_exported ?? 0} 个分片打包至 Drive：${res.drive_export_path} (${res.drive_export_mb ?? 0} MiB)。${res.billing_reminder || ""}`
                      : `Drive 导出失败：${res.error || "未知错误"}`,
                  });
                  refreshWorkerStatuses();
                } catch (err) {
                  setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
                } finally {
                  setBusy("");
                }
              }}
              title="随时将远端已完成的分片一键打包保存到 Google Drive，便于立刻关闭 GPU 停计费"
              className="rounded border border-sky-500/40 bg-sky-500/15 px-2.5 py-1.5 text-[11px] text-sky-200 hover:bg-sky-500/25 disabled:opacity-40"
            >
              {busy === "cw_export_drive" ? "正在转存..." : "转存至 Drive"}
            </button>
            {(isColabWebActive || (cwStatus?.job?.active_leases || 0) > 0) && (
              <button
                type="button"
                disabled={busy !== "" || !canUseColabWeb}
                onClick={async () => {
                  setBusy("cw_stop");
                  setMsg(null);
                  try {
                    const res = await api.stopColabWeb(slug, { urls: cwUrls, token: cwToken });
                    if (res.ok && res.remote_killed) {
                      setMsg({
                        ok: true,
                        text: `已确认停止 Colab Web 远端合成并释放 ${res.leases_released ?? 0} 条租约。${res.billing_reminder || ""}`,
                      });
                    } else {
                      setMsg({
                        ok: false,
                        text: `未能确认停止 Colab Web：${res.error || "未知错误"}。${res.billing_reminder || ""}`,
                      });
                    }
                    refreshWorkerStatuses();
                    onRefresh();
                  } catch (err) {
                    setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
                  } finally {
                    setBusy("");
                  }
                }}
                className="rounded border border-rose-500/35 bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-300 hover:bg-rose-500/20 disabled:opacity-40"
              >
                {busy === "cw_stop" ? "正在停止..." : "停止并释放租约"}
              </button>
            )}
          </div>

          {cwStatusError && (
            <div className="rounded bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-300">{cwStatusError}</div>
          )}

          {cwProbe && (
            <div className="rounded bg-zinc-900/70 px-2.5 py-1.5 text-[11px] text-violet-200">
              GPU: <strong>{cwProbe.gpu}</strong> ({Math.round((cwProbe.vram_mib || 0) / 1024)} GB) ·{" "}
              <code>
                {cwProbe.instances}×{cwProbe.max_batch}
                {cwProbe.fast_batch_decode ? " BDec=1" : ""}
              </code>{" "}
              · 隧道 <strong>{cwProbe.healthy_tunnels}/{cwProbe.total_tunnels}</strong> 健康（
              {cwProbe.tunnels.map((t, i) => `#${i + 1}:${t.ok ? `${t.latency_ms}ms` : "FAIL"}`).join(" / ")}）·
              缓存音色 <strong>{cwProbe.cached_voices_count}</strong> 个 · Drive{" "}
              <strong>{cwProbe.drive_mounted ? "✅ 已挂载" : "未挂载"}</strong>
            </div>
          )}

          {cwStatus?.job?.state === "awaiting_bundle_import" && cwStatus.job.drive_export_path && (
            <div className="rounded border border-emerald-400/40 bg-emerald-500/15 px-2.5 py-2 text-[11px] text-emerald-100">
              🎉 <strong>Drive 离线结果包已就绪</strong>：
              <code className="text-amber-200">{cwStatus.job.drive_export_path}</code>
              {cwStatus.job.drive_export_bytes
                ? ` (${(cwStatus.job.drive_export_bytes / (1024 * 1024)).toFixed(1)} MiB)`
                : ""}
              。请<strong>立即在 Colab Web 点击「断开连接并删除运行时」停计费</strong>，从浏览器高速下载到本地后粘贴路径到下方一键导入！
            </div>
          )}

          {/* Local offline Drive bundle / part tar importer */}
          <div className="flex flex-wrap items-center gap-2 rounded border border-zinc-800/80 bg-zinc-950/60 px-2.5 py-2">
            <span className="text-[11px] text-zinc-400">离线包一键导入：</span>
            <input
              type="text"
              value={cwBundlePath}
              onChange={(e) => setCwBundlePath(e.target.value)}
              placeholder="粘贴从 Google Drive 下载的 .tar（或含分片 .tar 的目录）路径，如 E:\Downloads\rpgv_export_xxx.tar"
              className="min-w-[260px] flex-1 rounded border border-zinc-700 bg-zinc-900 px-2 py-1 font-mono text-[11px] text-zinc-100"
            />
            <button
              type="button"
              disabled={busy !== "" || Boolean(activeSynthJob) || !cwBundlePath.trim()}
              onClick={async () => {
                setBusy("cw_import");
                setMsg(null);
                try {
                  const res = await api.importColabWebBundle(slug, {
                    bundle_path: cwBundlePath.trim(),
                    release_leases: true,
                  });
                  onJobStarted(res.job);
                  setMsg({ ok: true, text: `已启动离线音频包导入任务 #${res.job.job_id}，完成后将自动刷新数据库进度！` });
                  refreshWorkerStatuses();
                } catch (err) {
                  setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
                } finally {
                  setBusy("");
                }
              }}
              className="flex items-center gap-1 rounded border border-emerald-500/45 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-40"
            >
              <Download className="h-3 w-3" /> 导入离线结果包
            </button>
          </div>

          {cwStatus?.job?.state === "waiting_browser_drop" && cwStatus.job.drop_bundle_path && (
            <div className="rounded border border-violet-400/40 bg-violet-500/15 px-2.5 py-2 text-[11px] text-violet-100">
              📦 <strong>浏览器直传包已生成</strong>：请将{" "}
              <code className="text-amber-200">{cwStatus.job.drop_bundle_path}</code>{" "}
              直接拖入 Colab Web 左侧文件栏 <code className="text-violet-200">/content/rpgv_drop/</code>，上传完成后会自动解包并立即开跑！
            </div>
          )}

          {(cwStatus?.job?.job_id || lastColabWebJob) && (
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-zinc-400">
              {cwStatus?.job?.job_id && (
                <span>
                  批次：<code className="text-zinc-200">{cwStatus.job.job_id}</code> ({cwStatus.job.upload_mode})
                </span>
              )}
              <span>
                状态：<strong className="uppercase text-violet-300">{cwStatus?.job?.state || lastColabWebJob?.status}</strong>
              </span>
              {cwStatus?.job && cwStatus.job.total > 0 && (
                <span>
                  {cwStatus.job.download_mode === "drive" && cwStatus.job.state !== "completed" ? "远端已合成" : "已入库"}：
                  {cwStatus.job.ok.toLocaleString()}/{cwStatus.job.total.toLocaleString()}
                  {cwStatus.job.rate_lps > 0 ? ` · ${cwStatus.job.rate_lps} l/s (${cwStatus.job.rtf}× RTF)` : ""}
                </span>
              )}
              {(cwStatus?.job?.active_leases || 0) > 0 && (
                <span className="rounded bg-zinc-800/80 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
                  活跃租约：{cwStatus?.job?.active_leases.toLocaleString()} 句
                </span>
              )}
            </div>
          )}
        </div>

        {/* Live synthesis progress bar & recent audition strip */}
        {lastSynthJob && (
          <div className="space-y-3 rounded-lg border border-zinc-800 bg-zinc-950/70 p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-medium text-zinc-200">
                任务 #{lastSynthJob.job_id} ({lastSynthJob.kind}) ·{" "}
                <span className="font-mono text-amber-300 uppercase">{lastSynthJob.status}</span>
              </span>
              <span className="font-mono text-zinc-400">
                {lastSynthJob.done}/{lastSynthJob.total} · {lastSynthJob.rate_per_min} lines/min
                {lastSynthJob.eta_sec > 0 ? ` · ETA ${Math.ceil(lastSynthJob.eta_sec)}s` : ""}
              </span>
            </div>
            {lastSynthJob.total > 0 && (
              <div className="h-2 overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-amber-500 to-emerald-400 transition-all"
                  style={{ width: `${Math.min(100, Math.round((lastSynthJob.done / lastSynthJob.total) * 100))}%` }}
                />
              </div>
            )}
            {lastSynthJob.recent_items.length > 0 && (
              <div className="grid grid-cols-1 gap-2 pt-1 md:grid-cols-2">
                {lastSynthJob.recent_items.slice(0, 4).map((it) => (
                  <div key={it.dedup_key} className="rounded-lg border border-zinc-800/80 bg-zinc-900/70 p-2 text-xs">
                    <div className="mb-1 flex items-center justify-between gap-2">
                      <span className="truncate text-zinc-200">{it.tts_text}</span>
                      <span className="shrink-0 font-mono text-[10px] text-zinc-500">{it.speaker_id}</span>
                    </div>
                    {it.ok ? (
                      <AudioPlayer src={mediaUrl(slug, `audio/${it.audio_relpath}`, dataRev)} compact />
                    ) : (
                      <div className="truncate font-mono text-[11px] text-rose-400">{it.error}</div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* 5C: Non-Destructive Game Injection */}
      <div className="space-y-3 rounded-xl border border-zinc-800 bg-[#141822] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-sm font-semibold text-zinc-100">5C · 非破坏性游戏注入与一键还原</h3>
              {overview.injected && (
                <span className="flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
                  <CheckCircle2 className="h-3 w-3" /> 已注入游戏目录
                </span>
              )}
            </div>
            <p className="mt-1 text-xs text-zinc-400">
              绝不修改地图/事件数据，首次注入自动创建 <code className="text-zinc-200">.rpgv.bak</code> 备份；游戏内快捷键{" "}
              <kbd className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-zinc-200">F5</kbd> 开关主角语音 /{" "}
              <kbd className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-zinc-200">F7</kbd> 静音 /{" "}
              <kbd className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-zinc-200">F8</kbd> 调节音量。
            </p>
          </div>
          <div className="flex gap-2">
            <button
              type="button"
              disabled={busy !== "" || s.unique_done === 0}
              onClick={() => void runInject(false)}
              className="flex items-center gap-1.5 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-emerald-400 disabled:opacity-40"
            >
              <Download className="h-3.5 w-3.5" /> 注入语音包到游戏
            </button>
            <button
              type="button"
              disabled={busy !== ""}
              onClick={() => void runInject(true)}
              className="flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2 text-xs font-medium text-rose-300 hover:bg-rose-500/20 disabled:opacity-40"
            >
              <Trash2 className="h-3.5 w-3.5" /> 卸载并还原备份
            </button>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-4 rounded-lg border border-zinc-800/80 bg-zinc-900/50 px-3 py-2 text-xs">
          <label className="flex items-center gap-2 text-zinc-300">
            主角语音独立开关（F5 / 游戏内音量菜单）
            <select
              value={protagonistId}
              onChange={(e) => {
                protagonistDirtyRef.current = true;
                setProtagonistId(e.target.value);
              }}
              className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-100"
            >
              <option value="">不单独指定主角</option>
              {speakers
                .filter((sp) => sp.enabled)
                .slice(0, 60)
                .map((sp) => (
                  <option key={sp.speaker_id} value={sp.speaker_id}>
                    {sp.display_name} ({sp.line_count} 句)
                  </option>
                ))}
            </select>
          </label>
          {protagonistId && (
            <label className="flex cursor-pointer items-center gap-1.5 text-zinc-300">
              <input
                type="checkbox"
                checked={muteProtagonistDefault}
                onChange={(e) => {
                  protagonistDirtyRef.current = true;
                  setMuteProtagonistDefault(e.target.checked);
                }}
                className="accent-amber-500"
              />
              默认静音主角（增强代入感）
            </label>
          )}
        </div>
      </div>

      {/* Line Browser & Inline Tag-Validated Editor */}
      <div className="rounded-xl border border-zinc-800 bg-[#141822] p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-zinc-100">台词审校与试听（共 {linesTotal.toLocaleString()} 句）</h3>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute top-2 left-2.5 h-3.5 w-3.5 text-zinc-500" />
              <input
                value={lineSearch}
                onChange={(e) => {
                  setLineOffset(0);
                  setLineSearch(e.target.value);
                }}
                placeholder="搜索台词..."
                className="w-44 rounded-lg border border-zinc-800 bg-zinc-950 py-1.5 pr-2.5 pl-8 text-xs text-zinc-100"
              />
            </div>
            <select
              value={lineSpeaker}
              onChange={(e) => {
                setLineOffset(0);
                setLineSpeaker(e.target.value);
              }}
              className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200"
            >
              <option value="">全部已启用角色</option>
              {speakers
                .filter((sp) => sp.enabled)
                .map((sp) => (
                  <option key={sp.speaker_id} value={sp.speaker_id}>
                    {sp.display_name}
                  </option>
                ))}
            </select>
            <select
              value={lineStatus}
              onChange={(e) => {
                setLineOffset(0);
                setLineStatus(e.target.value);
              }}
              className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200"
            >
              <option value="">全部状态</option>
              <option value="done">已合成 (done)</option>
              <option value="prepared">待合成 (prepared)</option>
              <option value="pending">待处理 (pending)</option>
              <option value="failed">失败 (failed)</option>
            </select>
          </div>
        </div>

        {linesFetchError && (
          <div className="flex items-center justify-between gap-2 rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
            <span>加载台词失败：{linesFetchError}</span>
            <button
              type="button"
              onClick={() => void fetchLines()}
              className="shrink-0 rounded border border-rose-400/40 bg-rose-500/15 px-2 py-0.5 text-[11px] text-rose-200 hover:bg-rose-500/25"
            >
              重试
            </button>
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-zinc-800 text-[11px] text-zinc-500 uppercase">
              <tr>
                <th className="py-2 pr-3">角色</th>
                <th className="py-2 pr-3">日文 / TTS 文本</th>
                <th className="py-2 pr-3">语气 style_caption</th>
                <th className="py-2 pr-3">状态</th>
                <th className="py-2">试听 / 编辑</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/60">
              {lines.map((ln) => (
                <tr key={ln.line_id} className="hover:bg-zinc-900/50">
                  <td className="py-2.5 pr-3 align-top font-medium whitespace-nowrap text-zinc-200">
                    {ln.speaker_display_name || ln.speaker_id}
                    <div className="font-mono text-[10px] text-zinc-500">{ln.source_file}</div>
                  </td>
                  <td className="max-w-md py-2.5 pr-3 align-top">
                    <div className="text-zinc-100">{ln.tts_text || ln.jp_text || ln.clean_text}</div>
                    {ln.jp_text && ln.clean_text !== ln.jp_text && (
                      <div className="mt-0.5 text-[11px] text-zinc-500">{ln.clean_text}</div>
                    )}
                    {ln.error_msg && <div className="mt-0.5 font-mono text-[10px] text-rose-400">{ln.error_msg}</div>}
                  </td>
                  <td className="py-2.5 pr-3 align-top text-zinc-400">{ln.style_caption || "—"}</td>
                  <td className="py-2.5 pr-3 align-top">
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                        ln.status === "done"
                          ? "bg-emerald-500/15 text-emerald-300"
                          : ln.status === "failed"
                          ? "bg-rose-500/15 text-rose-300"
                          : ln.status === "prepared"
                          ? "bg-amber-500/15 text-amber-300"
                          : "bg-zinc-800 text-zinc-400"
                      }`}
                    >
                      {ln.status}
                    </span>
                  </td>
                  <td className="py-2.5 align-top">
                    <div className="flex items-center gap-2">
                      {ln.audio_relpath && (
                        <AudioPlayer src={mediaUrl(slug, `audio/${ln.audio_relpath}`, dataRev)} compact />
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          setLineError("");
                          setEditingLine({ slug, line: { ...ln } });
                        }}
                        className="rounded border border-zinc-700 bg-zinc-800 px-2 py-1 text-[11px] text-zinc-200 hover:bg-zinc-700"
                      >
                        编辑
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="flex items-center justify-between pt-2 text-xs text-zinc-400">
          <span>
            {linesLoading
              ? "加载中..."
              : linesTotal === 0
                ? "共 0 条"
                : `第 ${lineOffset + 1} - ${Math.min(lineOffset + 25, linesTotal)} 条 / 共 ${linesTotal} 条`}
          </span>
          <div className="flex gap-2">
            <button
              type="button"
              disabled={lineOffset === 0}
              onClick={() => setLineOffset((o) => Math.max(0, o - 25))}
              className="rounded border border-zinc-800 bg-zinc-900 px-3 py-1 hover:bg-zinc-800 disabled:opacity-40"
            >
              上一页
            </button>
            <button
              type="button"
              disabled={lineOffset + 25 >= linesTotal}
              onClick={() => setLineOffset((o) => o + 25)}
              className="rounded border border-zinc-800 bg-zinc-900 px-3 py-1 hover:bg-zinc-800 disabled:opacity-40"
            >
              下一页
            </button>
          </div>
        </div>
      </div>

      {/* Inline Line Editor Modal */}
      <Modal
        open={editingLine !== null}
        onClose={() => {
          if (!savingLine) setEditingLine(null);
        }}
        titleId={lineEditorTitleId}
        panelClassName="w-full max-w-lg rounded-xl border border-zinc-800 bg-[#141720] p-5 shadow-2xl space-y-3"
      >
        {editingLine && (
          <>
            <div className="flex items-center justify-between gap-2">
              <div>
                <h4 id={lineEditorTitleId} className="text-sm font-semibold text-zinc-100">
                  编辑台词 #{editingLine.line.line_id}
                </h4>
                <span className="font-mono text-[11px] text-zinc-500">
                  {editingLine.slug} · {editingLine.line.loc_key}
                </span>
              </div>
              <button
                type="button"
                disabled={savingLine}
                onClick={() => setEditingLine(null)}
                aria-label="关闭台词编辑窗口"
                className="rounded p-1 text-zinc-400 hover:bg-zinc-800 disabled:opacity-40"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="rounded-lg bg-zinc-950 p-2.5 text-xs text-zinc-400">原文：{editingLine.line.clean_text}</div>
            {lineError && <div className="rounded-lg bg-rose-500/10 p-2.5 text-xs text-rose-300">{lineError}</div>}
            <div className="text-xs">
              <label className="mb-1 block text-zinc-400">日文文本 jp_text</label>
              <textarea
                rows={2}
                disabled={savingLine}
                value={editingLine.line.jp_text || ""}
                onChange={(e) =>
                  setEditingLine((prev) =>
                    prev ? { ...prev, line: { ...prev.line, jp_text: e.target.value } } : prev
                  )
                }
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 p-2 text-zinc-100 disabled:opacity-60"
              />
            </div>
            <div className="text-xs">
              <label className="mb-1 block text-zinc-400">TTS 合成文本（支持 &lt;whisper&gt; / &lt;soft&gt; / [gasp]）</label>
              <textarea
                rows={2}
                disabled={savingLine}
                value={editingLine.line.tts_text || ""}
                onChange={(e) =>
                  setEditingLine((prev) =>
                    prev ? { ...prev, line: { ...prev.line, tts_text: e.target.value } } : prev
                  )
                }
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 p-2 text-zinc-100 disabled:opacity-60"
              />
            </div>
            <div className="text-xs">
              <label className="mb-1 block text-zinc-400">语气描述 style_caption</label>
              <input
                disabled={savingLine}
                value={editingLine.line.style_caption || ""}
                onChange={(e) =>
                  setEditingLine((prev) =>
                    prev ? { ...prev, line: { ...prev.line, style_caption: e.target.value } } : prev
                  )
                }
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-zinc-100 disabled:opacity-60"
              />
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                disabled={savingLine}
                onClick={() => setEditingLine(null)}
                className="rounded-lg border border-zinc-700 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800 disabled:opacity-40"
              >
                取消
              </button>
              <button
                type="button"
                disabled={savingLine}
                onClick={() => void saveEditedLine()}
                className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-amber-400 disabled:opacity-50"
              >
                <Save className="h-3.5 w-3.5" /> {savingLine ? "保存中..." : "保存并标为待重合成"}
              </button>
            </div>
          </>
        )}
      </Modal>
    </div>
  );
}
