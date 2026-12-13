import { useEffect, useRef } from "react";
import type { CloudStatus, JobRecord } from "../types";

interface StudioEventHandlers {
  onWorkspaceChanged?: (payload: { slug: string; data_rev?: number; job_id?: string }) => void;
  onJobUpdate?: (job: JobRecord) => void;
  onJobLog?: (payload: { job_id: string; line: string }) => void;
  onCloudStatus?: (status: CloudStatus) => void;
}

export function useStudioEvents(handlers: StudioEventHandlers) {
  const ref = useRef(handlers);
  ref.current = handlers;

  useEffect(() => {
    const es = new EventSource("/api/events");

    const onWs = (ev: MessageEvent) => {
      try {
        ref.current.onWorkspaceChanged?.(JSON.parse(ev.data));
      } catch {
        // ignore
      }
    };
    const onJob = (ev: MessageEvent) => {
      try {
        ref.current.onJobUpdate?.(JSON.parse(ev.data));
      } catch {
        // ignore
      }
    };
    const onLog = (ev: MessageEvent) => {
      try {
        ref.current.onJobLog?.(JSON.parse(ev.data));
      } catch {
        // ignore
      }
    };
    const onCloud = (ev: MessageEvent) => {
      try {
        ref.current.onCloudStatus?.(JSON.parse(ev.data));
      } catch {
        // ignore
      }
    };

    es.addEventListener("workspace_changed", onWs);
    es.addEventListener("job_update", onJob);
    es.addEventListener("job_log", onLog);
    es.addEventListener("cloud_status", onCloud);

    return () => {
      es.close();
    };
  }, []);
}
