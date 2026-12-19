import { ArrowUp, Check, Folder, Gamepad2, X } from "lucide-react";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import { api } from "../api";
import type { DirEntry } from "../types";
import { Modal } from "./Modal";

interface FolderBrowserModalProps {
  open: boolean;
  initialPath?: string;
  title?: string;
  onSelect: (path: string) => void;
  onClose: () => void;
}

export function FolderBrowserModal({
  open,
  initialPath = "",
  title = "选择本地目录",
  onSelect,
  onClose,
}: FolderBrowserModalProps) {
  const titleId = useId();
  const [current, setCurrent] = useState(initialPath);
  const [parent, setParent] = useState("");
  const [entries, setEntries] = useState<DirEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const reqSeqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  const load = useCallback(async (target: string) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const seq = ++reqSeqRef.current;

    setLoading(true);
    setError("");
    setEntries([]);
    try {
      const res = await api.browseDir(target, controller.signal);
      if (seq !== reqSeqRef.current || controller.signal.aborted) return;
      setCurrent(res.current);
      setParent(res.parent);
      setEntries(res.entries);
    } catch (err) {
      if (controller.signal.aborted || seq !== reqSeqRef.current) return;
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (seq === reqSeqRef.current && !controller.signal.aborted) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    if (!open) {
      abortRef.current?.abort();
      reqSeqRef.current += 1;
      return;
    }
    setCurrent(initialPath);
    setParent("");
    setEntries([]);
    setError("");
    void load(initialPath);
    return () => {
      abortRef.current?.abort();
    };
  }, [open, initialPath, load]);

  return (
    <Modal
      open={open}
      onClose={onClose}
      titleId={titleId}
      overlayClassName="z-[60]"
      panelClassName="flex max-h-[80vh] w-full max-w-2xl flex-col overflow-hidden rounded-xl border border-zinc-800 bg-[#141720] shadow-2xl"
    >
      <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
        <h3 id={titleId} className="text-sm font-semibold text-zinc-100">
          {title}
        </h3>
        <button
          type="button"
          onClick={onClose}
          aria-label="关闭目录浏览窗口"
          className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="flex items-center gap-2 border-b border-zinc-800/80 bg-zinc-900/60 px-4 py-2">
        <button
          type="button"
          onClick={() => void load(parent)}
          disabled={!current || loading}
          className="flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-800 px-2.5 py-1 text-xs text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
        >
          <ArrowUp className="h-3.5 w-3.5" /> 上一级
        </button>
        <input
          value={current}
          onChange={(e) => setCurrent(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              void load(current);
            }
          }}
          aria-label="目录路径"
          placeholder="输入路径后回车，或下方点选盘符..."
          className="flex-1 rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1 font-mono text-xs text-zinc-200 focus:border-amber-500/60 focus:outline-none"
        />
        <button
          type="button"
          disabled={loading}
          onClick={() => void load(current)}
          className="rounded-md bg-zinc-800 px-2.5 py-1 text-xs text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
        >
          前往
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-2">
        {error && <div className="mb-2 rounded-lg bg-rose-500/10 p-2.5 text-xs text-rose-300">{error}</div>}
        {loading ? (
          <div className="py-10 text-center text-xs text-zinc-500">读取目录中...</div>
        ) : entries.length === 0 ? (
          <div className="py-10 text-center text-xs text-zinc-500">此目录下无子文件夹</div>
        ) : (
          <div className="grid grid-cols-1 gap-1 sm:grid-cols-2">
            {entries.map((item) => (
              <button
                key={item.path}
                type="button"
                onClick={() => void load(item.path)}
                className="flex items-center gap-2 rounded-lg border border-transparent px-2.5 py-2 text-left text-xs transition hover:border-zinc-700 hover:bg-zinc-800/70"
              >
                {item.is_rpgmaker ? (
                  <Gamepad2 className="h-4 w-4 shrink-0 text-amber-400" />
                ) : (
                  <Folder className="h-4 w-4 shrink-0 text-zinc-400" />
                )}
                <span className="truncate text-zinc-200">{item.name}</span>
                {item.is_rpgmaker && (
                  <span className="ml-auto shrink-0 rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
                    RPGM
                  </span>
                )}
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="flex items-center justify-between border-t border-zinc-800 bg-zinc-900/50 px-4 py-3">
        <span className="truncate font-mono text-xs text-zinc-400">{current || "未选择目录"}</span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-zinc-700 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800"
          >
            取消
          </button>
          <button
            type="button"
            disabled={!current}
            onClick={() => {
              onSelect(current);
              onClose();
            }}
            className="flex items-center gap-1 rounded-lg bg-amber-500 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-amber-400 disabled:opacity-40"
          >
            <Check className="h-3.5 w-3.5" /> 选择当前目录
          </button>
        </div>
      </div>
    </Modal>
  );
}
