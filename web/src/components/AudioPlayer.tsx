import { Pause, Play, Volume2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";

interface AudioPlayerProps {
  src: string;
  label?: string;
  compact?: boolean;
}

export function AudioPlayer({ src, label, compact = false }: AudioPlayerProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const playTokenRef = useRef(0);
  const [playing, setPlaying] = useState(false);
  const [current, setCurrent] = useState(0);
  const [duration, setDuration] = useState(0);
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    playTokenRef.current += 1;
    const el = audioRef.current;
    if (el) {
      el.pause();
    }
    setPlaying(false);
    setCurrent(0);
    setDuration(0);
    setErrorMsg("");
  }, [src]);

  const toggle = async () => {
    const el = audioRef.current;
    if (!el) return;
    if (!el.paused) {
      playTokenRef.current += 1;
      el.pause();
      return;
    }
    const token = ++playTokenRef.current;
    setErrorMsg("");
    try {
      await el.play();
    } catch (err) {
      if (token !== playTokenRef.current) return;
      const msg = err instanceof Error ? err.message : "播放失败";
      setErrorMsg(msg);
      setPlaying(false);
    }
  };

  const fmt = (sec: number) => {
    if (!Number.isFinite(sec) || sec <= 0) return "0:00";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}:${s < 10 ? "0" : ""}${s}`;
  };

  return (
    <div className="space-y-1">
      <div
        className={`flex items-center gap-2 rounded-lg border border-zinc-800 bg-zinc-900/90 ${
          compact ? "px-2 py-1" : "px-3 py-1.5"
        }`}
      >
        <audio
          ref={audioRef}
          src={src}
          preload="metadata"
          onPlay={() => {
            setErrorMsg("");
            setPlaying(true);
          }}
          onPause={() => setPlaying(false)}
          onTimeUpdate={(e) => setCurrent(e.currentTarget.currentTime)}
          onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
          onDurationChange={(e) => {
            if (Number.isFinite(e.currentTarget.duration) && e.currentTarget.duration > 0) {
              setDuration(e.currentTarget.duration);
            }
          }}
          onEnded={() => setPlaying(false)}
          onError={() => {
            setPlaying(false);
            setErrorMsg("音频加载或解码失败");
          }}
        />
        <button
          type="button"
          onClick={() => void toggle()}
          aria-label={playing ? `暂停${label ? ` ${label}` : ""}` : `试听${label ? ` ${label}` : ""}`}
          className={`flex shrink-0 items-center justify-center rounded-full transition ${
            playing
              ? "bg-amber-500 text-zinc-950 hover:bg-amber-400"
              : "bg-zinc-800 text-zinc-200 hover:bg-zinc-700"
          } ${compact ? "h-6 w-6" : "h-7 w-7"}`}
          title={playing ? "暂停" : "试听"}
        >
          {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5 translate-x-[1px]" />}
        </button>
        {label && <span className="shrink-0 text-xs font-medium text-zinc-300">{label}</span>}
        <input
          type="range"
          min={0}
          max={duration || 1}
          step={0.05}
          value={current}
          aria-label="播放进度"
          onChange={(e) => {
            const v = Number(e.target.value);
            if (audioRef.current) audioRef.current.currentTime = v;
            setCurrent(v);
          }}
          className="h-1 w-24 flex-1 cursor-pointer accent-amber-500"
        />
        <span className="shrink-0 font-mono text-[11px] text-zinc-400">
          {fmt(current)}/{fmt(duration)}
        </span>
        {!compact && <Volume2 className="h-3.5 w-3.5 shrink-0 text-zinc-500" />}
      </div>
      {errorMsg && (
        <div className="truncate px-1 text-[10px] text-rose-400" title={errorMsg}>
          {errorMsg}
        </div>
      )}
    </div>
  );
}
