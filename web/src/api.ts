import type {
  AutoDLProbeResponse,
  AutoDLStatusResponse,
  AutoDLStopResponse,
  ColabWebExportDriveResponse,
  ColabWebPackResponse,
  ColabWebProbeResponse,
  ColabWebStatusResponse,
  ColabWebStopResponse,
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

export function getSessionToken(): string {
  if (typeof document === "undefined") return "";
  const meta = document.querySelector('meta[name="rpgv-token"]')?.getAttribute("content")?.trim();
  if (meta) return meta;
  const cookieStr = document.cookie || "";
  for (const part of cookieStr.split(";")) {
    const idx = part.indexOf("=");
    if (idx === -1) continue;
    const key = part.slice(0, idx).trim();
    if (key === "rpgv_token") {
      try {
        return decodeURIComponent(part.slice(idx + 1).trim());
      } catch {
        return part.slice(idx + 1).trim();
      }
    }
  }
  return "";
}

export function withAuthToken(url: string): string {
  const token = getSessionToken();
  if (!token) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}token=${encodeURIComponent(token)}`;
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  const isFormData = init?.body instanceof FormData;
  if (!isFormData && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const token = getSessionToken();
  if (token) {
    headers.set("X-RPGV-Token", token);
  }
  const res = await fetch(url, {
    ...init,
    headers,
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
  const encodedPath = relpath
    .replace(/^\/+/, "")
    .split("/")
    .filter((seg) => seg.length > 0)
    .map((seg) => encodeURIComponent(seg))
    .join("/");
  if (!encodedPath) return "";
  const qs = new URLSearchParams();
  if (bust !== undefined) qs.set("v", String(bust));
  const token = getSessionToken();
  if (token) qs.set("token", token);
  const suffix = qs.toString();
  return `/api/media/${encodeURIComponent(slug)}/${encodedPath}${suffix ? `?${suffix}` : ""}`;
}

export const api = {
  browseDir: (path = "", signal?: AbortSignal) =>
    req<{ current: string; parent: string; entries: DirEntry[] }>(
      `/api/fs/browse?path=${encodeURIComponent(path)}`,
      { signal }
    ),

  getLlmSettings: (signal?: AbortSignal) => req<LLMSettings>("/api/settings/llm", { signal }),
  saveLlmSettings: (payload: Partial<LLMSettings> & { api_key?: string }) =>
    req<LLMSettings>("/api/settings/llm", { method: "PUT", body: JSON.stringify(payload) }),
  testLlmSettings: () => req<{ ok: boolean; provider: string; model: string }>("/api/settings/llm/test", { method: "POST" }),

  listWorkspaces: (signal?: AbortSignal) => req<{ workspaces: WorkspaceListItem[] }>("/api/workspaces", { signal }),
  createWorkspace: (payload: {
    game_dir: string;
    slug?: string;
    jp_source_dir?: string;
    mtool_json?: string;
    narrator_enabled?: boolean;
    include_troops?: boolean;
  }) => req<{ slug: string; job: JobRecord }>("/api/workspaces", { method: "POST", body: JSON.stringify(payload) }),
  getWorkspace: (slug: string, signal?: AbortSignal) =>
    req<WorkspaceOverview>(`/api/workspaces/${encodeURIComponent(slug)}`, { signal }),
  reextractWorkspace: (slug: string, include_troops = false) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/extract`, {
      method: "POST",
      body: JSON.stringify({ include_troops }),
    }),
  refreshAssets: (slug: string) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/assets`, { method: "POST" }),

  listSpeakers: (
    slug: string,
    params: Record<string, string | number | boolean | undefined> = {},
    signal?: AbortSignal
  ) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    return req<{ total: number; speakers: Speaker[] }>(
      `/api/workspaces/${encodeURIComponent(slug)}/speakers?${qs.toString()}`,
      { signal }
    );
  },
  getSpeaker: (slug: string, speakerId: string, signal?: AbortSignal) =>
    req<{ speaker: Speaker; sample_lines: SampleLine[] }>(
      `/api/workspaces/${encodeURIComponent(slug)}/speakers/${encodeURIComponent(speakerId)}`,
      { signal }
    ),
  getMergeCandidates: (slug: string, speakerId: string, q = "", limit = 25, signal?: AbortSignal) => {
    const qs = new URLSearchParams({ limit: String(limit) });
    if (q.trim()) qs.set("q", q.trim());
    return req<{ candidates: MergeCandidate[] }>(
      `/api/workspaces/${encodeURIComponent(slug)}/speakers/${encodeURIComponent(speakerId)}/merge-candidates?${qs.toString()}`,
      { signal }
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

  getCloudStatus: (signal?: AbortSignal) => req<CloudStatus>("/api/cloud/status", { signal }),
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

  getKaggleStatus: (slug?: string, signal?: AbortSignal) =>
    req<KaggleStatusResponse>(slug ? `/api/kaggle/status?slug=${encodeURIComponent(slug)}` : "/api/kaggle/status", {
      signal,
    }),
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

  queryLines: (
    slug: string,
    params: Record<string, string | number | boolean | undefined> = {},
    signal?: AbortSignal
  ) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    return req<{ total: number; offset: number; limit: number; items: DialogueLine[] }>(
      `/api/workspaces/${encodeURIComponent(slug)}/lines?${qs.toString()}`,
      { signal }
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
  getKaggleDirectorStatus: (slug?: string, signal?: AbortSignal) =>
    req<KaggleDirectorStatusResponse>(
      `/api/kaggle/director/status${slug ? `?slug=${encodeURIComponent(slug)}` : ""}`,
      { signal }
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
  getAutoDLStatus: (slug?: string, signal?: AbortSignal) =>
    req<AutoDLStatusResponse>(slug ? `/api/autodl/status?slug=${encodeURIComponent(slug)}` : "/api/autodl/status", {
      signal,
    }),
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
    req<AutoDLStopResponse>(`/api/workspaces/${encodeURIComponent(slug)}/autodl/stop`, {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),
  getColabWebCell: (tunnels = 3, protocol: "http2" | "quic" = "http2", driveOffload = false) =>
    req<{ ok: boolean; tunnels: number; protocol: string; drive_offload: boolean; drive_out_dir: string; cell: string }>(
      `/api/colab-web/cell?tunnels=${encodeURIComponent(String(tunnels))}&protocol=${encodeURIComponent(protocol)}&drive_offload=${driveOffload ? "1" : "0"}`
    ),
  getColabWebStatus: (slug?: string, signal?: AbortSignal) =>
    req<ColabWebStatusResponse>(
      slug ? `/api/colab-web/status?slug=${encodeURIComponent(slug)}` : "/api/colab-web/status",
      { signal }
    ),
  probeColabWeb: (payload: { urls: string; token: string }) =>
    req<ColabWebProbeResponse>("/api/colab-web/probe", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  packColabWebBundle: (
    slug: string,
    payload: { shard_size?: number; order?: "asc" | "desc"; audio_quality?: "balanced" | "high" }
  ) =>
    req<ColabWebPackResponse>(`/api/workspaces/${encodeURIComponent(slug)}/colab-web/pack`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runColabWebSynth: (
    slug: string,
    payload: {
      urls: string;
      token: string;
      upload_mode?: "tunnel" | "browser-drop";
      download_mode?: "tunnel" | "drive";
      drive_out_dir?: string;
      shard_size?: number;
      order?: "asc" | "desc";
      checkpoint_lines?: number;
      chunk_mb?: number;
      audio_quality?: "balanced" | "high";
    }
  ) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/colab-web/synth`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  exportColabWebDrive: (
    slug: string,
    payload: { urls?: string; token?: string; drive_out_dir?: string; cleanup_parts?: boolean }
  ) =>
    req<ColabWebExportDriveResponse>(`/api/workspaces/${encodeURIComponent(slug)}/colab-web/export-drive`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  importColabWebBundle: (
    slug: string,
    payload: { bundle_path: string; expected_sha256?: string; release_leases?: boolean }
  ) =>
    req<{ job: JobRecord }>(`/api/workspaces/${encodeURIComponent(slug)}/colab-web/import-bundle`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  stopColabWeb: (slug: string, payload: { urls?: string; token?: string }) =>
    req<ColabWebStopResponse>(`/api/workspaces/${encodeURIComponent(slug)}/colab-web/stop`, {
      method: "POST",
      body: JSON.stringify(payload),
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

  listJobs: (signal?: AbortSignal) => req<{ jobs: JobRecord[] }>("/api/jobs", { signal }),
  getJob: (jobId: string, signal?: AbortSignal) =>
    req<{ job: JobRecord }>(`/api/jobs/${encodeURIComponent(jobId)}`, { signal }),
  cancelJob: (jobId: string) => req<{ job: JobRecord }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),
};
