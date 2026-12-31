export type StageKey = "unpack" | "analyze" | "curate" | "audition" | "synth";

export interface WorkspaceSummary {
  total_lines: number;
  by_status: Record<string, number>;
  by_jp_source: Record<string, number>;
  unique_pending_synth: number;
  unique_done: number;
  speaker_count: number;
  enabled_speakers: number;
  analyzed_speakers: number;
  locked_speakers: number;
  enabled_total_lines: number;
  enabled_missing_jp: number;
  enabled_pending_jp: number;
  enabled_styled: number;
  data_rev: number;
}

export interface WorkspaceListItem {
  slug: string;
  engine: string;
  game_dir: string;
  mtool_json: string;
  summary: Partial<WorkspaceSummary>;
}

export interface WorkspaceConfig {
  slug: string;
  game_dir: string;
  engine: string;
  data_dir: string;
  audio_dir: string;
  decrypted_dir: string;
  jp_source_dir: string;
  mtool_json: string;
  narrator_enabled: boolean;
  protagonist_speakers?: string[];
  mute_protagonist_default?: boolean;
}

export interface WorkspaceOverview {
  config: WorkspaceConfig;
  summary: WorkspaceSummary;
  assets: {
    faces_count: number;
    portraits_count: number;
  };
  estimate: {
    unique_pending_synth: number;
    est_minutes_l4: number;
    est_cu_l4: number;
    est_minutes_4090?: number;
    est_cny_4090?: number;
    est_minutes_t4x2?: number;
  };
  stages: Record<string, boolean>;
  injected: boolean;
  data_rev: number;
}

export interface CandidateAudio {
  index: number;
  filename: string;
  relpath: string;
  size_bytes: number;
}

export type RoleTier = "main" | "supporting" | "minor" | "system" | "unknown";

export interface Speaker {
  speaker_id: string;
  display_name: string;
  aliases: string[];
  face_key: string;
  role_tier: RoleTier;
  persona_summary: string;
  ai_reason: string;
  portrait_path: string;
  portraits: string[];
  analysis_status: "pending" | "done" | string;
  voice_caption: string;
  sample_text: string;
  ref_audio_path: string;
  ref_text: string;
  has_locked_voice: boolean;
  candidates: CandidateAudio[];
  line_count: number;
  enabled: boolean;
}

export interface MergeCandidate {
  speaker_id: string;
  display_name: string;
  role_tier: RoleTier;
  enabled: boolean;
  line_count: number;
  portrait_path: string;
  name_score: number;
  visual_score: number;
  combined_score: number;
  reasons: string[];
}

export interface SampleLine {
  line_id: number;
  source_file: string;
  clean_text: string;
  jp_text: string | null;
  face_name?: string;
  face_index?: number;
  picture_name?: string;
}

export interface DialogueLine {
  line_id: number;
  loc_key: string;
  source_file: string;
  speaker_id: string | null;
  speaker_display_name?: string;
  speaker_enabled?: number;
  clean_text: string;
  jp_text: string | null;
  jp_source: string | null;
  style_caption: string;
  tts_text: string | null;
  status: string;
  audio_relpath: string | null;
  duration_ms: number | null;
  error_msg: string | null;
}

export interface CloudState {
  session: string;
  gpu: string;
  mode: "cast" | "synth" | "full";
  url: string;
  api_key: string;
  checkpoint: string;
  backend?: "colab" | "local" | "external";
  pid?: number;
  started_at: string;
}

export interface LocalGpuHardware {
  available: boolean;
  primary_name: string;
  vram_mb: number;
  vram_gb: number;
  sufficient_vram: boolean;
  server_installed: boolean;
  server_dir: string;
  uv_available: boolean;
  git_available: boolean;
  recommended: {
    tier: string;
    max_batch: number;
    synth_concurrency: number;
    cast_concurrency: number;
    precision: string;
  };
  error: string;
}

export interface CloudStatus {
  active: boolean;
  state: CloudState | null;
}

export interface KaggleCliInfo {
  available: boolean;
  ready: boolean;
  username: string;
  auth_method: string;
  version: string;
  kaggle_bin: string;
  error: string;
}

export interface KaggleLeaseSummary {
  worker_id: string;
  leased_count: number;
  claimed_at: string;
  expires_at: string;
}

export interface KaggleStatusResponse {
  cli: KaggleCliInfo;
  job: {
    active: boolean;
    remote_status: string;
    raw_status: string;
    kernel_ref?: string;
    state: {
      shard_id?: string;
      worker_id?: string;
      kernel_ref?: string;
      dataset_ref?: string;
      shard_size?: number;
      submitted_at?: string;
      remote_status?: string;
      pulled?: boolean;
      last_summary?: {
        succeeded?: number;
        failed?: number;
        extracted_files?: number;
      } | null;
    } | null;
    active_leases: KaggleLeaseSummary[];
  } | null;
}

export interface KaggleDirectorStatusResponse {
  cli: KaggleCliInfo;
  default_model: {
    base_model: string;
    adapter_ref: string;
  };
  director: {
    active: boolean;
    remote_status: string;
    raw_status: string;
    kernel_ref?: string;
    state: {
      job_id?: string;
      kernel_ref?: string;
      dataset_ref?: string;
      base_model?: string;
      canonical_scenes?: number;
      reused_scenes_planned?: number;
      bundle_mb?: number;
      submitted_at?: string;
      remote_status?: string;
      pulled?: boolean;
    } | null;
  } | null;
}

export interface AutoDLStatusResponse {
  ssh: {
    available: boolean;
    version: string;
    error: string;
  };
  job: {
    active: boolean;
    state: {
      worker_id?: string;
      host?: string;
      port?: number;
      user?: string;
      phase?: string;
      shard_id?: string;
      shard_size?: number;
      imported_ok?: number;
      imported_fail?: number;
      imported_audio_ms?: number;
      updated_at?: string;
    } | null;
    active_leases: KaggleLeaseSummary[];
  } | null;
}

export interface AutoDLStopResponse {
  ok?: boolean;
  remote_killed?: boolean;
  leases_released?: number | boolean;
  error?: string | null;
  billing_reminder?: string;
  [key: string]: unknown;
}

export interface AutoDLProbeResponse {
  ok: boolean;
  host: string;
  port: number;
  user: string;
  primary_gpu: string;
  vram_gb: number;
  cached_voices: number;
  weights_cached: boolean;
  recommended: {
    tier: string;
    instances_per_gpu: number;
    max_batch: number;
    concurrency: number;
    est_lines_s: number;
    est_rtf: number;
  };
}

export interface ColabWebStatusResponse {
  ok: boolean;
  job: {
    state: string;
    job_id: string;
    worker_id: string;
    upload_mode: "tunnel" | "browser-drop";
    download_mode?: "tunnel" | "drive";
    urls_count: number;
    urls: string[];
    gpu: string;
    done: number;
    ok: number;
    fail: number;
    total: number;
    progress_pct?: number;
    rate_lps: number;
    rtf: number;
    eta_s?: number | null;
    started_at?: string;
    elapsed_s?: number;
    parts_ready?: number;
    parts_bytes?: number;
    worker_alive?: boolean;
    drop_bundle_path: string;
    drive_out_dir?: string;
    drive_export_path?: string;
    drive_export_filename?: string;
    drive_export_bytes?: number;
    drive_export_sha256?: string;
    error: string | null;
    updated_at: string;
    active_leases: number;
  } | null;
}

export interface ColabWebProbeResponse {
  ok: boolean;
  healthy_tunnels: number;
  total_tunnels: number;
  tunnels: Array<{ url: string; ok: boolean; status_code: number; latency_ms: number; error?: string }>;
  gpu: string;
  vram_mib: number;
  instances: number;
  max_batch: number;
  concurrency: number;
  fast_batch_decode?: boolean;
  ready: boolean;
  cached_voices_count: number;
  active_job: string;
  job_state: string;
  browser_drop_dir: string;
  drive_mounted?: boolean;
  drive_out_dir?: string;
}

export interface ColabWebExportDriveResponse {
  ok: boolean;
  job_id?: string;
  drive_export_path?: string;
  drive_export_filename?: string;
  drive_export_bytes?: number;
  drive_export_mb?: number;
  drive_export_sha256?: string;
  parts_exported?: number;
  billing_reminder?: string;
  error?: string;
}

export interface ColabWebPackResponse {
  ok: boolean;
  bundle_path: string;
  filename: string;
  size_bytes: number;
  size_mb: number;
  sha256: string;
  voices_encoded: number;
  voices_skipped_cached: number;
  lines: number;
}

export interface ColabWebStopResponse {
  ok?: boolean;
  remote_killed?: boolean;
  leases_released?: number;
  worker_id?: string;
  error?: string | null;
  billing_reminder?: string;
}

export interface LLMSettings {
  provider: "openai_compat" | "gemini";
  base_url: string;
  model: string;
  vision: boolean;
  has_api_key: boolean;
  api_key_preview: string;
}

export interface JobItemEvent {
  dedup_key: string;
  speaker_id: string;
  tts_text: string;
  audio_relpath: string;
  ok: boolean;
  duration_ms: number;
  error: string;
}

export interface JobRecord {
  job_id: string;
  kind: string;
  slug: string;
  status: "running" | "cancelling" | "completed" | "failed" | "cancelled";
  created_at: string;
  finished_at: string | null;
  done: number;
  total: number;
  succeeded: number;
  failed: number;
  rate_per_min: number;
  eta_sec: number;
  current_label: string;
  result: Record<string, unknown> | null;
  error: string | null;
  recent_items: JobItemEvent[];
  logs?: string[];
}

export interface DirEntry {
  name: string;
  path: string;
  is_dir: boolean;
  is_rpgmaker: boolean;
}
