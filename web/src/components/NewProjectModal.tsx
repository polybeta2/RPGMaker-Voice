import { FolderOpen, Rocket, X } from "lucide-react";
import { useEffect, useId, useState } from "react";
import { api } from "../api";
import type { JobRecord } from "../types";
import { FolderBrowserModal } from "./FolderBrowserModal";
import { Modal } from "./Modal";

interface NewProjectModalProps {
  open: boolean;
  onClose: () => void;
  onCreated: (slug: string, job: JobRecord) => void;
}

export function NewProjectModal({ open, onClose, onCreated }: NewProjectModalProps) {
  const titleId = useId();
  const [gameDir, setGameDir] = useState("");
  const [slug, setSlug] = useState("");
  const [jpSourceDir, setJpSourceDir] = useState("");
  const [mtoolJson, setMtoolJson] = useState("");
  const [includeTroops, setIncludeTroops] = useState(false);
  const [narratorEnabled, setNarratorEnabled] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [browseTarget, setBrowseTarget] = useState<"game" | "jp" | null>(null);

  useEffect(() => {
    if (!open) return;
    setGameDir("");
    setSlug("");
    setJpSourceDir("");
    setMtoolJson("");
    setIncludeTroops(false);
    setNarratorEnabled(false);
    setSubmitting(false);
    setError("");
    setBrowseTarget(null);
  }, [open]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submitting) return;
    if (!gameDir.trim()) {
      setError("请选择或输入 RPG Maker 游戏目录。");
      return;
    }
    setSubmitting(true);
    setError("");
    try {
      const res = await api.createWorkspace({
        game_dir: gameDir.trim(),
        slug: slug.trim() || undefined,
        jp_source_dir: jpSourceDir.trim() || undefined,
        mtool_json: mtoolJson.trim() || undefined,
        include_troops: includeTroops,
        narrator_enabled: narratorEnabled,
      });
      onCreated(res.slug, res.job);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <Modal
        open={open}
        onClose={onClose}
        titleId={titleId}
        overlayClassName="z-40"
        panelClassName="w-full max-w-xl overflow-hidden rounded-xl border border-zinc-800 bg-[#141720] shadow-2xl"
      >
        <form onSubmit={(e) => void handleSubmit(e)}>
          <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3.5">
            <div>
              <h3 id={titleId} className="text-sm font-semibold text-zinc-100">
                新建游戏配音项目
              </h3>
              <p className="text-xs text-zinc-400">自动识别 MV / MZ / VX Ace 引擎，一键解包、提取台词、还原日文并裁剪立绘头像</p>
            </div>
            <button
              type="button"
              onClick={onClose}
              aria-label="关闭新建项目窗口"
              className="rounded p-1 text-zinc-400 hover:bg-zinc-800"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="space-y-4 p-5">
            {error && <div className="rounded-lg bg-rose-500/10 p-3 text-xs text-rose-300">{error}</div>}

            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">游戏根目录 *</label>
              <div className="flex gap-2">
                <input
                  value={gameDir}
                  onChange={(e) => setGameDir(e.target.value)}
                  placeholder="例如：F:\MyRPGGame"
                  className="flex-1 rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-amber-500/60 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setBrowseTarget("game")}
                  className="flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 px-3 py-2 text-xs text-zinc-200 hover:bg-zinc-700"
                >
                  <FolderOpen className="h-3.5 w-3.5" /> 浏览
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-zinc-300">项目标识 Slug（可选）</label>
                <input
                  value={slug}
                  onChange={(e) => setSlug(e.target.value)}
                  placeholder="留空则自动根据目录名生成"
                  className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-amber-500/60 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1.5 block text-xs font-medium text-zinc-300">MTool 词典 JSON（可选）</label>
                <input
                  value={mtoolJson}
                  onChange={(e) => setMtoolJson(e.target.value)}
                  placeholder="留空则自动探测 *_translated.json"
                  className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-amber-500/60 focus:outline-none"
                />
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">日文原版游戏目录（可选，用于精确对齐日文）</label>
              <div className="flex gap-2">
                <input
                  value={jpSourceDir}
                  onChange={(e) => setJpSourceDir(e.target.value)}
                  placeholder="如有同名日文原版可填，无则留空"
                  className="flex-1 rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-amber-500/60 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setBrowseTarget("jp")}
                  className="flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 px-3 py-2 text-xs text-zinc-200 hover:bg-zinc-700"
                >
                  <FolderOpen className="h-3.5 w-3.5" /> 浏览
                </button>
              </div>
            </div>

            <div className="flex flex-wrap gap-5 pt-1 text-xs text-zinc-300">
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={includeTroops}
                  onChange={(e) => setIncludeTroops(e.target.checked)}
                  className="rounded border-zinc-700 accent-amber-500"
                />
                同时提取战斗敌群对话（Troops）
              </label>
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={narratorEnabled}
                  onChange={(e) => setNarratorEnabled(e.target.checked)}
                  className="rounded border-zinc-700 accent-amber-500"
                />
                默认启用旁白（Narrator）配音
              </label>
            </div>
          </div>

          <div className="flex items-center justify-end gap-2 border-t border-zinc-800 bg-zinc-900/50 px-5 py-3">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-zinc-700 px-3.5 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800"
            >
              取消
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-amber-400 disabled:opacity-50"
            >
              <Rocket className="h-3.5 w-3.5" />
              {submitting ? "启动解包中..." : "创建并一键解包提取"}
            </button>
          </div>
        </form>
      </Modal>

      <FolderBrowserModal
        open={browseTarget !== null}
        title={browseTarget === "jp" ? "选择日文原版游戏目录" : "选择 RPG Maker 游戏目录"}
        onSelect={(p) => {
          if (browseTarget === "game") setGameDir(p);
          else if (browseTarget === "jp") setJpSourceDir(p);
        }}
        onClose={() => setBrowseTarget(null)}
      />
    </>
  );
}
