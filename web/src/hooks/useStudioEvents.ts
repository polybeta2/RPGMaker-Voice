import { useEffect, useRef, useState } from "react";
import { withAuthToken } from "../api";
import type { CloudStatus, JobRecord } from "../types";

export type SseConnectionStatus = "connecting" | "connected" | "reconnecting";

interface StudioEventHandlers {
  onWorkspaceChanged?: (payload: { slug: string; data_rev?: number; job_id?: string }) => void;
  onJobUpdate?: (job: JobRecord) => void;
  onJobLog?: (payload: { job_id: string; line: string }) => void;
  onCloudStatus?: (status: CloudStatus) => void;
  onReconnect?: () => void;
}

export function useStudioEvents(handlers: StudioEventHandlers): SseConnectionStatus {
  const ref = useRef(handlers);
  ref.current = handlers;
  const [status, setStatus] = useState<SseConnectionStatus>("connecting");

  useEffect(() => {
    const es = new EventSource(withAuthToken("/api/events"));
    let hasConnected = false;
    let disposed = false;

    const onOpen = () => {
      if (disposed) return;
      const isReconnect = hasConnected;
      hasConnected = true;
      setStatus("connected");
      if (isReconnect) {
        ref.current.onReconnect?.();
      }
    };

    const onError = () => {
      if (disposed) return;
      setStatus("reconnecting");
    };

    const onWs = (ev: MessageEvent) => {
      try {
        ref.current.onWorkspaceChanged?.(JSON.parse(ev.data));
      } catch {
        // ignore malformed event payload
      }
    };
    const onJob = (ev: MessageEvent) => {
      try {
        ref.current.onJobUpdate?.(JSON.parse(ev.data));
      } catch {
        // ignore malformed event payload
      }
    };
    const onLog = (ev: MessageEvent) => {
      try {
        ref.current.onJobLog?.(JSON.parse(ev.data));
      } catch {
        // ignore malformed event payload
      }
    };
    const onCloud = (ev: MessageEvent) => {
      try {
        ref.current.onCloudStatus?.(JSON.parse(ev.data));
      } catch {
        // ignore malformed event payload
      }
    };

    es.onopen = onOpen;
    es.onerror = onError;
    es.addEventListener("workspace_changed", onWs);
    es.addEventListener("job_update", onJob);
    es.addEventListener("job_log", onLog);
    es.addEventListener("cloud_status", onCloud);

    return () => {
      disposed = true;
      es.onopen = null;
      es.onerror = null;
      es.close();
    };
  }, []);

  return status;
}
