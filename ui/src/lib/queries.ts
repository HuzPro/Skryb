import { infiniteQueryOptions, QueryClient, queryOptions } from "@tanstack/react-query";
import { api } from "./api";
import type { AgentSetup, AppInfo, CoachBrief, CoachState, CoachStatus, Dictionary, Engines, HistoryEntry, HistoryUsage, LiveMeeting, MeetingOverview, MeetingSearch, Microphone, Model, Settings, TelemetryStatus } from "./types";

export const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: Infinity, retry: 1, refetchOnWindowFocus: false } },
});

/** History fetches 100 entries per page; older pages load lazily as the list is scrolled. */
export const HISTORY_PAGE = 100;
export const HISTORY_MAX_PAGES = 10;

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
  coachStatus: queryOptions({ queryKey: ["coach-status"], queryFn: () => api.get<CoachStatus>("/api/coach/status") }),
  coachDraft: queryOptions({ queryKey: ["coach-draft"], queryFn: () => api.get<CoachBrief>("/api/coach/draft") }),
  meetingCoach: (id: string) =>
    queryOptions({
      queryKey: ["meeting-coach", id],
      queryFn: () => api.get<CoachState>(`/api/meetings/${encodeURIComponent(id)}/coach`),
      staleTime: 0,
    }),
  // Asked again each time: a meeting saved since the last search has lines the old answer lacks.
  meetingSearch: (search: string, limit: number) =>
    queryOptions({
      queryKey: ["meeting-search", search, limit],
      queryFn: () => api.get<MeetingSearch>(`/api/meeting-search?q=${encodeURIComponent(search)}&limit=${limit}`),
      staleTime: 0,
      gcTime: 60_000,
    }),
  engines: (model: string) => queryOptions({ queryKey: ["engines", model], queryFn: () => api.get<Engines>(`/api/engines?model=${encodeURIComponent(model)}`) }),
  historyList: (search: string) =>
    infiniteQueryOptions({
      queryKey: ["history", "list", search],
      initialPageParam: 0,
      maxPages: HISTORY_MAX_PAGES,
      queryFn: ({ pageParam }) =>
        api.get<HistoryEntry[]>(`/api/history?query=${encodeURIComponent(search)}&limit=${HISTORY_PAGE}&offset=${pageParam}`),
      getNextPageParam: (lastPage, _allPages, lastOffset) => (lastPage.length < HISTORY_PAGE ? undefined : lastOffset + lastPage.length),
    }),
  historyEntry: (id: string) =>
    queryOptions({
      queryKey: ["history", "entry", id],
      queryFn: () => api.get<HistoryEntry>(`/api/history/${encodeURIComponent(id)}`),
      staleTime: 30_000,
    }),
};

/** The name people read for a model, once the list of models is in. */
export function modelLabel(client: QueryClient, name: string): string {
  return client.getQueryData<Model[]>(["models"])?.find((model) => model.name === name)?.label ?? name;
}

/** Every page's data, fetched once the window is up so no page fills in after it opens. */
export function prefetchPages(client: QueryClient): void {
  void client.prefetchQuery(queries.models);
  void client.prefetchQuery(queries.microphones);
  // The first setup has no other pages, and the core has nothing for them before it is done.
  if (client.getQueryData<AppInfo>(["app"])?.first_run) return;
  void client.prefetchQuery(queries.dictionary);
  void client.prefetchQuery(queries.meetings);
  void client.prefetchQuery(queries.liveMeeting);
  void client.prefetchQuery(queries.coachStatus);
  void client.prefetchQuery(queries.coachDraft);
  void client.prefetchInfiniteQuery(queries.historyList(""));
  void client.prefetchQuery(queries.usage);
  const model = client.getQueryData<Settings>(["settings"])?.model_size;
  if (model) void client.prefetchQuery(queries.engines(model));
}
