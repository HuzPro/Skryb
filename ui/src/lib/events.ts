import type { AppInfo, Download, DownloadState, EngineInfo, Model, Settings } from "./types";

/** The server data the event stream keeps current. */
export interface Snapshot {
  app?: AppInfo | undefined;
  models?: Model[] | undefined;
  settings?: Settings | undefined;
}

export type QueryName = "app" | "models" | "settings" | "engines" | "history" | "microphones" | "meetings";

export interface Reduction {
  snapshot: Snapshot;
  refetch: QueryName[];
}

export type EngineState = "loading" | "ready" | "failed";

interface EngineEvent {
  state?: string;
  status?: string;
  loading?: boolean;
  ready?: boolean;
  error?: string | null;
  model?: string;
}

export interface DownloadEvent extends Omit<Download, "state"> {
  name: string;
  state: DownloadState | "completed" | "cancelled" | "deleted";
}

/** The core sends `{state, loading, ready, error, model}`; the flags alone are read when `state` is missing. */
export function engineState(data: EngineEvent): EngineState {
  const named = data.state ?? data.status;
  if (named === "loading" || named === "ready" || named === "failed") return named;
  if (data.error) return "failed";
  if (data.loading) return "loading";
  return data.ready === false ? "loading" : "ready";
}

function engineInfo(data: EngineEvent, previous: EngineInfo | undefined): EngineInfo {
  const state = engineState(data);
  return {
    ready: state === "ready",
    loading: state === "loading",
    error: state === "failed" ? data.error || "The model didn't load." : null,
    model: data.model ?? previous?.model ?? "",
  };
}

function applyDownload(models: Model[], event: DownloadEvent): Model[] {
  return models.map((model) => {
    if (model.name !== event.name) return model;
    if (event.state === "completed") return { ...model, installed: true, download: null };
    if (event.state === "cancelled") return { ...model, download: null };
    if (event.state === "deleted") return { ...model, installed: false, download: null };
    return {
      ...model,
      download: { state: event.state, bytes_done: event.bytes_done, bytes_total: event.bytes_total, minutes_left: event.minutes_left, silent: event.silent, error: event.error ?? "" },
    };
  });
}

/** What one server event changes in the cached data, and which queries must be fetched again. */
export function reduceEvent(snapshot: Snapshot, name: string, data: unknown): Reduction {
  switch (name) {
    case "app":
      return { snapshot: { ...snapshot, app: data as AppInfo }, refetch: [] };
    case "engine": {
      if (!snapshot.app) return { snapshot, refetch: ["app"] };
      const engine = engineInfo(data as EngineEvent, snapshot.app.engine);
      // Whichever way the model runs from now on, and whether PyTorch could put it back on the graphics card. Meetings may use it, too.
      return { snapshot: { ...snapshot, app: { ...snapshot.app, engine } }, refetch: engine.loading ? [] : ["engines", "models", "meetings"] };
    }
    case "download": {
      const event = data as DownloadEvent;
      const known = snapshot.models?.some((model) => model.name === event.name) ?? false;
      if (!snapshot.models || !known) return { snapshot, refetch: ["models", "engines"] }; // PyTorch is in the second
      const models = applyDownload(snapshot.models, event);
      const finished = event.state === "completed" || event.state === "cancelled" || event.state === "deleted";
      return { snapshot: { ...snapshot, models }, refetch: finished ? ["models", "engines", "meetings"] : [] };
    }
    case "settings": // the language of meetings decides which models they need
      return { snapshot: { ...snapshot, settings: data as Settings }, refetch: ["models", "meetings"] };
    case "hardware": // which model suits this PC goes by it too
      return { snapshot, refetch: ["engines", "models", "meetings"] };
    case "microphones":
      return { snapshot, refetch: ["microphones"] };
    case "history": {
      const kind = (data as { event?: string }).event;
      return { snapshot, refetch: kind === "changed" || kind === "deleted_all" ? ["history"] : [] };
    }
    default:
      return { snapshot, refetch: [] };
  }
}
