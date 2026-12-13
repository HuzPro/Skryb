import { useQueryClient } from "@tanstack/react-query";
import { withEntry } from "./english";
import { applyMeetingEvent } from "./meetings";
import { useServerEvent } from "./sse";
import type { DownloadState, LiveMeeting, MeetingEvent, MeetingOverview, MeetingTranscript } from "./types";

// Progress updates the cached list in place; a finished, failed or cancelled download fetches it again.
const IN_FLIGHT = new Set(["queued", "downloading", "paused"]);

/** Folds `meeting` and meeting-model `download` events into the query cache; mounted once, by the shell. */
export function useMeetingEvents(): void {
  const client = useQueryClient();
  useServerEvent((name, data) => {
    if (name === "download") {
      const download = data as { name: string; state: string; bytes_done: number; bytes_total: number; error: string };
      const overview = client.getQueryData<MeetingOverview>(["meetings"]);
      if (!overview?.models.some((model) => model.name === download.name)) return;
      if (!IN_FLIGHT.has(download.state)) {
        void client.invalidateQueries({ queryKey: ["meetings"] });
        return;
      }
      const progress = { ...download, state: download.state as DownloadState };
      client.setQueryData<MeetingOverview>(["meetings"], {
        ...overview,
        models: overview.models.map((model) => (model.name === download.name ? { ...model, download: progress } : model)),
      });
      return;
    }
    if (name !== "meeting") return;
    const event = data as MeetingEvent;
    const live = client.getQueryData<LiveMeeting | null>(["meeting-live"]);
    // A saved meeting's line sent again with its English: that meeting's page shows it.
    const saved = event.type === "entry" && client.getQueryData<MeetingTranscript>(["meeting", event.id]);
    if (event.type === "entry" && saved) client.setQueryData<MeetingTranscript>(["meeting", event.id], withEntry(saved, event.entry));
    // A line or status from a meeting this window has not seen start yet: fetch it whole.
    else if ((event.type === "status" || event.type === "entry") && live?.id !== event.id) void client.invalidateQueries({ queryKey: ["meeting-live"] });
    client.setQueryData<LiveMeeting | null>(["meeting-live"], (current) => applyMeetingEvent(current ?? null, event));
    if (event.type === "started" || event.type === "saved") void client.invalidateQueries({ queryKey: ["meetings"] });
    if (event.type === "names") client.setQueryData<MeetingTranscript>(["meeting", event.id], (saved) => (saved ? { ...saved, names: event.names } : saved));
  });
}
