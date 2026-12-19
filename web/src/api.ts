import type {
  AutoDLProbeResponse,
  AutoDLStatusResponse,
  CloudStatus,
  DialogueLine,
  DirEntry,
  JobRecord,
  KaggleDirectorStatusResponse,
  KaggleStatusResponse,
  LLMSettings,
  LocalGpuHardware,
  MergeCandidate,
  SampleLine,
  Speaker,
  WorkspaceListItem,
  WorkspaceOverview,
} from "./types";

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: init?.body instanceof FormData ? undefined : { "Content-Type": "application/json" },
    ...init,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = (data && (data.error || data.detail)) || `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return data as T;
}

export function mediaUrl(slug: string, relpath: string, bust?: string | number): string {
  if (!slug || !relpath) return "";
  const clean = relpath.replace(/^\/+/, "");
  const q = bust !== undefined ? `?v=${encodeURIComponent(String(bust))}` : "";
  return `/api/media/${encodeURIComponent(slug)}/${clean}${q}`;
}

export const api = {
  browseDir: (path = "") =>
    req<{ current: string; parent: string; entries: DirEntry[] }>(
      `/api/fs/browse?path=${encodeURIComponent(path)}`
    ),

  getLlmSettings: () => req<LLMSettings>("/api/settings/llm"),
  saveLlmSettings: (payload: Partial<LLMSettings> & { api_key?: string }) =>
    req<LLMSettings>("/api/settings/llm", { method: "PUT", body: JSON.stringify(payload) }),
  testLlmSettings: () => req<{ ok: boolean; provider: string; model: string }>("/api/settings/llm/test", { method: "POST" }),

  listWorkspaces: () => req<{ workspaces: WorkspaceListItem[] }>("/api/workspaces"),
  createWorkspace: (payload: {
    game_dir: string;
    slug?: string;
    jp_source_dir?: string;
    mtool_json?: string;
    narrator_enabled?: boolean;
    include_troops?: boolean;
  }) => req<{ slug: string; job: JobRecord }>("/api/workspaces", { method: "POST", body: JSON.stringify(payload) }),
  getWorkspace: (slug: string) => req<WorkspaceOverview>(`/api/workspaces/${encodeURIComponent(slug)}`),
  reextractWorkspace: (slug: string, include_troops = false) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/extract`, {
      method: "POST",
      body: JSON.stringify({ include_troops }),
    }),
  refreshAssets: (slug: string) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/assets`, { method: "POST" }),

  listSpeakers: (slug: string, params: Record<string, string | number | boolean | undefined> = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    return req<{ total: number; speakers: Speaker[] }>(
      `/api/workspaces/${encodeURIComponent(slug)}/speakers?${qs.toString()}`
    );
  },
  getSpeaker: (slug: string, speakerId: string) =>
    req<{ speaker: Speaker; sample_lines: SampleLine[] }>(
      `/api/workspaces/${encodeURIComponent(slug)}/speakers/${encodeURIComponent(speakerId)}`
    ),
  getMergeCandidates: (slug: string, speakerId: string, q = "", limit = 25) => {
    const qs = new URLSearchParams({ limit: String(limit) });
    if (q.trim()) qs.set("q", q.trim());
    return req<{ candidates: MergeCandidate[] }>(
      `/api/workspaces/${encodeURIComponent(slug)}/speakers/${encodeURIComponent(speakerId)}/merge-candidates?${qs.toString()}`
    );
  },
  patchSpeaker: (slug: string, speakerId: string, payload: Partial<Speaker>) =>
    req<{ speaker: Speaker }>(
      `/api/workspaces/${encodeURIComponent(slug)}/speakers/${encodeURIComponent(speakerId)}`,
      { method: "PATCH", body: JSON.stringify(payload) }
    ),
  bulkSpeakers: (slug: string, payload: Record<string, unknown>) =>
    req<Record<string, unknown>>(`/api/workspaces/${encodeURIComponent(slug)}/speakers/bulk`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  analyzeSpeakers: (slug: string, payload: Record<string, unknown>) =>
    req<Record<string, unknown>>(`/api/workspaces/${encodeURIComponent(slug)}/analyze`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getCloudStatus: () => req<CloudStatus>("/api/cloud/status"),
  startCloud: (payload: {
    mode: "cast" | "synth" | "full";
    gpu?: string;
    max_batch?: number;
    reuse?: boolean;
    use_drive?: boolean;
  }) => req<{ job: JobRecord }>("/api/cloud/start", { method: "POST", body: JSON.stringify(payload) }),
  stopCloud: () => req<{ job: JobRecord }>("/api/cloud/stop", { method: "POST", body: JSON.stringify({}) }),

  detectLocalTts: () =>
    req<{ hardware: LocalGpuHardware; active: boolean; state: CloudStatus["state"] }>("/api/tts/local/detect"),
  installLocalTts: (update = false) =>
    req<{ job: JobRecord }>("/api/tts/local/install", { method: "POST", body: JSON.stringify({ update }) }),
  startLocalTts: (payload: {
    mode: "cast" | "synth" | "full";
    port?: number;
    max_batch?: number;
    precision?: string;
    model_path?: string;
  }) => req<{ job: JobRecord }>("/api/tts/local/start", { method: "POST", body: JSON.stringify(payload) }),
  connectLocalTts: (payload: { url: string; api_key?: string; mode?: "cast" | "synth" | "full"; gpu_label?: string }) =>
    req<CloudStatus>("/api/tts/local/connect", { method: "POST", body: JSON.stringify(payload) }),
  stopLocalTts: () => req<Record<string, unknown>>("/api/tts/local/stop", { method: "POST", body: JSON.stringify({}) }),

  getKaggleStatus: (slug?: string) =>
    req<KaggleStatusResponse>(slug ? `/api/kaggle/status?slug=${encodeURIComponent(slug)}` : "/api/kaggle/status"),
  submitKaggleShard: (
    slug: string,
    payload: { shard_size?: number; order?: "asc" | "desc"; audio_quality?: "balanced" | "high" }
  ) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/kaggle/submit`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runKaggleSynth: (
    slug: string,
    payload: {
      shard_size?: number;
      loop_all?: boolean;
      order?: "asc" | "desc";
      audio_quality?: "balanced" | "high";
      cleanup_remote?: boolean;
    }
  ) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/kaggle/synth`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  pullKaggleResults: (slug: string, cleanup_remote = false) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/kaggle/pull`, {
      method: "POST",
      body: JSON.stringify({ cleanup_remote }),
    }),
  cleanupKaggle: (slug: string, delete_remote = false) =>
    req<Record<string, unknown>>(`/api/workspaces/${encodeURIComponent(slug)}/kaggle/cleanup`, {
      method: "POST",
      body: JSON.stringify({ delete_remote }),
    }),

  castGenerate: (slug: string, payload: { candidates?: number; speaker_id?: string; force?: boolean; auto_lock?: boolean; seed?: number }) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/cast/generate`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  castLock: (slug: string, speakerId: string, candidate: number) =>
    req<Record<string, unknown>>(
      `/api/workspaces/${encodeURIComponent(slug)}/cast/${encodeURIComponent(speakerId)}/lock`,
      { method: "POST", body: JSON.stringify({ candidate }) }
    ),
  castUploadRef: (slug: string, speakerId: string, file: File, refText?: string) => {
    const fd = new FormData();
    fd.append("file", file);
    if (refText) fd.append("ref_text", refText);
    return req<Record<string, unknown>>(
      `/api/workspaces/${encodeURIComponent(slug)}/cast/${encodeURIComponent(speakerId)}/upload-ref`,
      { method: "POST", body: fd }
    );
  },

  queryLines: (slug: string, params: Record<string, string | number | boolean | undefined> = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    return req<{ total: number; offset: number; limit: number; items: DialogueLine[] }>(
      `/api/workspaces/${encodeURIComponent(slug)}/lines?${qs.toString()}`
    );
  },
  patchLine: (slug: string, lineId: number, payload: Record<string, unknown>) =>
    req<{ line: DialogueLine }>(`/api/workspaces/${encodeURIComponent(slug)}/lines/${lineId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  getLocalStyleStatus: () =>
    req<{
      onnx_ready: boolean;
      onnx_model_exists: boolean;
      onnxruntime_installed: boolean;
      joblib_exists: boolean;
      engine_label: string;
    }>("/api/style/local/status"),
  prepareReady: (slug: string, speakerId?: string) =>
    req<Record<string, unknown>>(
      `/api/workspaces/${encodeURIComponent(slug)}/prepare/ready`,
      { method: "POST", body: JSON.stringify({ speaker_id: speakerId || "" }) }
    ),
  getKaggleDirectorStatus: (slug?: string) =>
    req<KaggleDirectorStatusResponse>(
      `/api/kaggle/director/status${slug ? `?slug=${encodeURIComponent(slug)}` : ""}`
    ),
  kaggleDirectorSubmit: (
    slug: string,
    payload?: { scene_filter?: string; overwrite?: boolean; include_emotion_lines?: boolean }
  ) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/kaggle/direct/submit`, {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),
  kaggleDirectorRun: (
    slug: string,
    payload?: { scene_filter?: string; overwrite?: boolean; include_emotion_lines?: boolean; cleanup_remote?: boolean }
  ) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/kaggle/direct/run`, {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),
  kaggleDirectorPull: (slug: string, payload?: { run_local_fusion?: boolean; cleanup_remote?: boolean }) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/kaggle/direct/pull`, {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),
  kaggleDirectorCleanup: (slug: string) =>
    req<Record<string, unknown>>(`/api/workspaces/${encodeURIComponent(slug)}/kaggle/direct/cleanup`, {
      method: "POST",
    }),
  getAutoDLStatus: (slug?: string) =>
    req<AutoDLStatusResponse>(slug ? `/api/autodl/status?slug=${encodeURIComponent(slug)}` : "/api/autodl/status"),
  probeAutoDL: (payload: { ssh_command?: string; host?: string; port?: number; user?: string; password: string }) =>
    req<AutoDLProbeResponse>("/api/autodl/probe", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runAutoDLSynth: (
    slug: string,
    payload: {
      ssh_command?: string;
      host?: string;
      port?: number;
      user?: string;
      password: string;
      shard_size?: number;
      order?: "asc" | "desc";
      checkpoint_lines?: number;
      audio_quality?: "balanced" | "high";
      resume?: boolean;
    }
  ) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/autodl/synth`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  stopAutoDL: (
    slug: string,
    payload?: { ssh_command?: string; host?: string; port?: number; user?: string; password?: string }
  ) =>
    req<Record<string, unknown>>(`/api/workspaces/${encodeURIComponent(slug)}/autodl/stop`, {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),
  prepareScript: (
    slug: string,
    payload: {
      mode: "translate_missing" | "annotate_style" | "annotate_local" | "annotate_hybrid";
      speaker_id?: string;
      limit?: number;
      overwrite?: boolean;
      scene_smoothing?: boolean;
      use_scene_beats?: boolean;
      context_overlap?: number;
    }
  ) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/prepare/script`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  startSynth: (slug: string, payload: {
    dry_run?: boolean;
    concurrency?: number;
    response_format?: string;
    limit?: number;
    speaker_id?: string;
    m4a?: boolean;
    auto_stop_cloud?: boolean;
  }) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/synth`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  injectGame: (
    slug: string,
    payload?: { protagonist_speakers?: string[]; mute_protagonist_default?: boolean }
  ) =>
    req<Record<string, unknown>>(`/api/workspaces/${encodeURIComponent(slug)}/inject`, {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),
  uninstallGame: (slug: string) =>
    req<Record<string, unknown>>(`/api/workspaces/${encodeURIComponent(slug)}/uninstall`, { method: "POST" }),

  listJobs: () => req<{ jobs: JobRecord[] }>("/api/jobs"),
  getJob: (jobId: string) => req<{ job: JobRecord }>(`/api/jobs/${encodeURIComponent(jobId)}`),
  cancelJob: (jobId: string) => req<{ job: JobRecord }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),
};
