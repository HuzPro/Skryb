import { useQueryClient, type QueryClient } from "@tanstack/react-query";
import { useServerEvent } from "./sse";
import type { CoachEvent, CoachState } from "./types";

/** Fold one `coach` SSE event into the React Query cache. */
export function applyCoachEvent(client: QueryClient, event: CoachEvent): void {
  if (event.type === "status") {
    client.setQueryData(["coach-status"], event.status);
    return;
  }
  if (event.type === "draft") {
    client.setQueryData(["coach-draft"], event.draft);
    return;
  }
  if (event.type === "state") {
    client.setQueryData<CoachState>(["meeting-coach", event.id], event.coach);
    return;
  }
  if (event.type === "summary") {
    client.setQueryData<CoachState | undefined>(["meeting-coach", event.id], (current) => {
      if (!current) return current;
      return {
        ...current,
        summarizing: event.status === "generating",
        summary_error: event.status === "error" ? event.error : "",
      };
    });
    if (event.status === "ready") {
      void client.invalidateQueries({ queryKey: ["meeting-summary", event.id] });
      void client.invalidateQueries({ queryKey: ["meeting-coach", event.id] });
    }
  }
}

/** Mounted once by the shell alongside `useMeetingEvents`. */
export function useCoachEvents(): void {
  const client = useQueryClient();
  useServerEvent((name, data) => {
    if (name !== "coach") return;
    applyCoachEvent(client, data as CoachEvent);
  });
}
