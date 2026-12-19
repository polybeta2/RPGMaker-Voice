import { CheckCircle2, Eye, KeyRound, PlugZap, Save, X } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import { api } from "../api";
import type { LLMSettings } from "../types";
import { Modal } from "./Modal";

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
}

export function SettingsModal({ open, onClose }: SettingsModalProps) {
  const titleId = useId();
  const [settings, setSettings] = useState<LLMSettings | null>(null);
  const [provider, setProvider] = useState<"openai_compat" | "gemini">("openai_compat");
  const [baseUrl, setBaseUrl] = useState("https://api.openai.com/v1");
  const [model, setModel] = useState("gpt-4o-mini");
  const [apiKey, setApiKey] = useState("");
  const [vision, setVision] = useState(true);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const reqSeqRef = useRef(0);

  useEffect(() => {
    if (!open) {
      reqSeqRef.current += 1;
      return;
    }
    const controller = new AbortController();
    const seq = ++reqSeqRef.current;
    setMsg(null);
    setApiKey("");
    setLoading(true);
    api
      .getLlmSettings(controller.signal)
      .then((s) => {
        if (controller.signal.aborted || seq !== reqSeqRef.current) return;
        setSettings(s);
        setProvider(s.provider);
        setBaseUrl(s.base_url);
        setModel(s.model);
        setVision(s.vision);
      })
      .catch((err) => {
        if (controller.signal.aborted || seq !== reqSeqRef.current) return;
        setMsg({ ok: false, text: `读取配置失败：${err instanceof Error ? err.message : String(err)}` });
      })
      .finally(() => {
        if (!controller.signal.aborted && seq === reqSeqRef.current) {
          setLoading(false);
        }
      });
    return () => {
      controller.abort();
    };
  }, [open]);

  const applySavedSettings = (updated: LLMSettings) => {
    setSettings(updated);
    setProvider(updated.provider);
    setBaseUrl(updated.base_url);
    setModel(updated.model);
    setVision(updated.vision);
    setApiKey("");
  };

  const handleSave = async () => {
    setSaving(true);
    setMsg(null);
    try {
      const updated = await api.saveLlmSettings({
        provider,
        base_url: baseUrl,
        model,
        vision,
        api_key: apiKey,
      });
      applySavedSettings(updated);
      setMsg({ ok: true, text: "已保存到本地 .env（密钥已脱敏保存）。" });
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setSaving(false);
    }
  };

  const handleTest = async () => {
    setTesting(true);
    setMsg(null);
    try {
      // Save current form config first so the test always validates what is shown in the form.
      const updated = await api.saveLlmSettings({
        provider,
        base_url: baseUrl,
        model,
        vision,
        api_key: apiKey,
      });
      applySavedSettings(updated);
      const res = await api.testLlmSettings();
      setMsg({ ok: true, text: `连接成功！模型 ${res.provider}/${res.model} 响应正常。` });
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setTesting(false);
    }
  };

  return (
    <Modal
      open={open}
      onClose={onClose}
      titleId={titleId}
      panelClassName="w-full max-w-lg overflow-hidden rounded-xl border border-zinc-800 bg-[#141720] shadow-2xl"
    >
      <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3.5">
        <div>
          <h3 id={titleId} className="text-sm font-semibold text-zinc-100">
            AI 模型配置（角色分析 &amp; 台词润色）
          </h3>
          <p className="text-xs text-zinc-400">可选配置；不配置时也可完全使用 AI Agent + MCP 协作模式</p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="关闭设置窗口"
          className="rounded p-1 text-zinc-400 hover:bg-zinc-800"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="space-y-4 p-5">
        {loading && <div className="text-xs text-zinc-500">正在加载当前配置...</div>}

        <div>
          <label className="mb-1.5 block text-xs font-medium text-zinc-300">接口类型</label>
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() => {
                setProvider("openai_compat");
                if (baseUrl.includes("generativelanguage")) setBaseUrl("https://api.openai.com/v1");
              }}
              className={`rounded-lg border px-3 py-2 text-xs font-medium transition ${
                provider === "openai_compat"
                  ? "border-amber-500/60 bg-amber-500/10 text-amber-200"
                  : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200"
              }`}
            >
              OpenAI 兼容接口（通用）
            </button>
            <button
              type="button"
              onClick={() => {
                setProvider("gemini");
                setBaseUrl("https://generativelanguage.googleapis.com/v1beta");
                if (model.startsWith("gpt")) setModel("gemini-2.5-flash");
              }}
              className={`rounded-lg border px-3 py-2 text-xs font-medium transition ${
                provider === "gemini"
                  ? "border-amber-500/60 bg-amber-500/10 text-amber-200"
                  : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200"
              }`}
            >
              Google Gemini Native
            </button>
          </div>
        </div>

        <div>
          <label className="mb-1.5 block text-xs font-medium text-zinc-300">Base URL</label>
          <input
            value={baseUrl}
            onChange={(e) => setBaseUrl(e.target.value)}
            className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-amber-500/60 focus:outline-none"
          />
        </div>

        <div>
          <label className="mb-1.5 block text-xs font-medium text-zinc-300">模型名称</label>
          <input
            value={model}
            onChange={(e) => setModel(e.target.value)}
            placeholder="gpt-4o-mini / gemini-2.5-flash / deepseek-chat"
            className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-amber-500/60 focus:outline-none"
          />
        </div>

        <div>
          <div className="mb-1.5 flex items-center justify-between">
            <label className="flex items-center gap-1.5 text-xs font-medium text-zinc-300">
              <KeyRound className="h-3.5 w-3.5 text-amber-400" /> API Key
            </label>
            {settings?.has_api_key && (
              <span className="font-mono text-[11px] text-emerald-400">已保存: {settings.api_key_preview}</span>
            )}
          </div>
          <input
            type="password"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
            placeholder={settings?.has_api_key ? "留空保持当前已保存密钥不变" : "输入 API Key..."}
            className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-amber-500/60 focus:outline-none"
          />
        </div>

        <label className="flex cursor-pointer items-center gap-2 text-xs text-zinc-300">
          <input
            type="checkbox"
            checked={vision}
            onChange={(e) => setVision(e.target.checked)}
            className="accent-amber-500"
          />
          <Eye className="h-3.5 w-3.5 text-amber-400" />
          启用视觉识图（分析角色时附带头像与启发式立绘图片）
        </label>

        {msg && (
          <div
            className={`flex items-center gap-2 rounded-lg p-3 text-xs ${
              msg.ok ? "bg-emerald-500/10 text-emerald-300" : "bg-rose-500/10 text-rose-300"
            }`}
          >
            {msg.ok && <CheckCircle2 className="h-4 w-4 shrink-0" />}
            <span>{msg.text}</span>
          </div>
        )}
      </div>

      <div className="flex items-center justify-between border-t border-zinc-800 bg-zinc-900/50 px-5 py-3">
        <button
          type="button"
          onClick={() => void handleTest()}
          disabled={testing || saving || loading}
          className="flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700 disabled:opacity-50"
        >
          <PlugZap className="h-3.5 w-3.5" />
          {testing ? "测试中..." : "保存并测试连通性"}
        </button>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-zinc-700 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800"
          >
            关闭
          </button>
          <button
            type="button"
            onClick={() => void handleSave()}
            disabled={saving || testing || loading}
            className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-amber-400 disabled:opacity-50"
          >
            <Save className="h-3.5 w-3.5" />
            {saving ? "保存中..." : "保存配置"}
          </button>
        </div>
      </div>
    </Modal>
  );
}
