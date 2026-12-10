import { QueryClient, queryOptions } from "@tanstack/react-query";
import { api } from "./api";
import type { AgentSetup, AppInfo, Dictionary, Engines, HistoryEntry, HistoryUsage, LiveMeeting, MeetingOverview, MeetingSearch, Microphone, Model, Settings, TelemetryStatus } from "./types";

export const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: Infinity, retry: 1, refetchOnWindowFocus: false } },
});

/** History opens on this many of the newest dictations, so it is up at once; the rest load as the list is scrolled. */
export const HISTORY_PAGE = 30;

/** What the pages read from the core; the shell fetches each once, the events keep them current. */
export const queries = {
  settings: queryOptions({ queryKey: ["settings"], queryFn: () => api.get<Settings>("/api/settings") }),
  app: queryOptions({ queryKey: ["app"], queryFn: () => api.get<AppInfo>("/api/app") }),
  models: queryOptions({ queryKey: ["models"], queryFn: () => api.get<Model[]>("/api/models") }),
  microphones: queryOptions({ queryKey: ["microphones"], queryFn: () => api.get<Microphone[]>("/api/microphones") }),
  dictionary: queryOptions({ queryKey: ["dictionary"], queryFn: () => api.get<Dictionary>("/api/dictionary") }),
  meetings: queryOptions({ queryKey: ["meetings"], queryFn: () => api.get<MeetingOverview>("/api/meetings") }),
  liveMeeting: queryOptions({
    queryKey: ["meeting-live"],
    queryFn: async () => (await api.get<{ meeting: LiveMeeting | null }>("/api/meetings/live")).meeting,
  }),
  // Under "history", so a new or deleted dictation fetches it again.
  usage: queryOptions({ queryKey: ["history", "usage"], queryFn: () => api.get<HistoryUsage>("/api/history/usage") }),
  telemetry: queryOptions({ queryKey: ["telemetry"], queryFn: () => api.get<TelemetryStatus>("/api/telemetry") }),
  // Its own copy of the counts, read once: what orders controls by use must not move them while the window is open.
  usageOrder: queryOptions({ queryKey: ["telemetry", "order"], queryFn: () => api.get<TelemetryStatus>("/api/telemetry") }),
  agentSetup: queryOptions({ queryKey: ["agent-setup"], queryFn: () => api.get<AgentSetup>("/api/agents/setup") }),
  // Asked again each time: a meeting saved since the last search has lines the old answer lacks.
  meetingSearch: (search: string, limit: number) =>
    queryOptions({
      queryKey: ["meeting-search", search, limit],
      queryFn: () => api.get<MeetingSearch>(`/api/meeting-search?q=${encodeURIComponent(search)}&limit=${limit}`),
      staleTime: 0,
      gcTime: 60_000,
    }),
  engines: (model: string) => queryOptions({ queryKey: ["engines", model], queryFn: () => api.get<Engines>(`/api/engines?model=${encodeURIComponent(model)}`) }),
  history: (search: string, limit: number) =>
    queryOptions({
      queryKey: ["history", search, limit],
      queryFn: () => api.get<HistoryEntry[]>(`/api/history?query=${encodeURIComponent(search)}&limit=${limit}`),
    }),
};

/** Every page's data, fetched once the window is up so no page fills in after it opens. */
export function prefetchPages(client: QueryClient): void {
  void client.prefetchQuery(queries.models);
  void client.prefetchQuery(queries.microphones);
  void client.prefetchQuery(queries.dictionary);
  void client.prefetchQuery(queries.meetings);
  void client.prefetchQuery(queries.liveMeeting);
  void client.prefetchQuery(queries.history("", HISTORY_PAGE));
  void client.prefetchQuery(queries.usage);
  const model = client.getQueryData<Settings>(["settings"])?.model_size;
  if (model) void client.prefetchQuery(queries.engines(model));
}
