import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  CheckCircle2,
  Circle,
  CircleDot,
  LoaderCircle,
  Pause,
  PencilLine,
  Play,
  Plus,
  Sparkles,
  X,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState, type ClipboardEvent, type KeyboardEvent } from "react";
import { Link } from "react-router";
import { api, errorText } from "../lib/api";
import { appendPoints, briefCounts, formatCoachCost, hasCoachRecord, parsePastedPoints, togglePointStatus } from "../lib/coach";
import { inTurn } from "../lib/draft";
import { queries } from "../lib/queries";
import type { CoachBrief, CoachPoint, CoachPointStatus, CoachRunStatus, CoachState, CoachSuggestionKind } from "../lib/types";
import { cn } from "../lib/utils";
import { formatDuration } from "../pages/history";
import { useMeetingPlayer } from "../pages/meeting-player";
import { Card, InlineError } from "./parts";
import { useOpenTranscript } from "./transcript-tools";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Input } from "./ui/input";

const SAVE_DELAY_MS = 500;

const SUGGESTION_META: Record<CoachSuggestionKind, { label: string; variant: "primary" | "warning" | "destructive" }> = {
  ask: { label: "Ask", variant: "primary" },
  steer: { label: "Say", variant: "warning" },
  watch: { label: "Careful", variant: "destructive" },
};

function runStatusMeta(status: CoachRunStatus): { label: string; variant: "default" | "success" | "primary" | "warning" | "destructive" } {
  switch (status) {
    case "watching":
      return { label: "Following", variant: "success" };
    case "thinking":
      return { label: "Thinking…", variant: "primary" };
    case "paused":
      return { label: "Paused", variant: "default" };
    case "cap_reached":
      return { label: "Limit reached", variant: "warning" };
    case "error":
      return { label: "Stopped", variant: "destructive" };
    case "saved":
      return { label: "Saved", variant: "default" };
    default:
      return { label: "Off", variant: "default" };
  }
}

function PointIcon({ status }: { status: CoachPointStatus }) {
  if (status === "covered") return <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-success" aria-hidden />;
  if (status === "partial") return <CircleDot className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />;
  return <Circle className="mt-0.5 size-4 shrink-0 text-muted-foreground/70" aria-hidden />;
}

/** Shared editable brief form used before a meeting starts and inside the mid-meeting brief editor. */
function BriefFields({
  context,
  points,
  onContextChange,
  onPointsChange,
  compact = false,
}: {
  context: string;
  points: CoachPoint[];
  onContextChange: (context: string) => void;
  onPointsChange: (points: CoachPoint[]) => void;
  compact?: boolean;
}) {
  const [draftPoint, setDraftPoint] = useState("");

  const commitDraftPoint = () => {
    const items = parsePastedPoints(draftPoint);
    if (!items.length) return;
    onPointsChange(appendPoints(points, items));
    setDraftPoint("");
  };

  const onInputKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter" && !event.nativeEvent.isComposing) {
      event.preventDefault();
      commitDraftPoint();
    }
  };

  const onInputPaste = (event: ClipboardEvent<HTMLInputElement>) => {
    const pasted = event.clipboardData.getData("text/plain");
    if (!/[\r\n]/.test(pasted)) return;
    event.preventDefault();
    const items = parsePastedPoints(pasted);
    if (items.length) onPointsChange(appendPoints(points, items));
  };

  const editPointText = (id: string, text: string) => {
    onPointsChange(points.map((point) => (point.id === id ? { ...point, text } : point)));
  };

  const removePoint = (id: string) => {
    onPointsChange(points.filter((point) => point.id !== id));
  };

  return (
    <div className="flex flex-col gap-3">
      <div>
        <label htmlFor={compact ? "live-brief-context" : "idle-brief-context"} className="mb-1 block text-[12px] font-medium text-muted-foreground">
          What do you want from this meeting?
        </label>
        <textarea
          id={compact ? "live-brief-context" : "idle-brief-context"}
          rows={compact ? 2 : 3}
          value={context}
          onChange={(event) => onContextChange(event.target.value)}
          placeholder="Who you're talking to, and how you'd like it to go"
          className="block w-full resize-y rounded-lg border border-input bg-card px-3 py-2 text-[13px] leading-snug text-foreground outline-none transition-colors placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/35"
        />
      </div>

      <div>
        <div className="mb-1 flex items-center justify-between">
          <span className="text-[12px] font-medium text-muted-foreground">Things to bring up</span>
          {points.length > 0 ? <span className="text-[11.5px] text-muted-foreground tabular-nums">{points.length}</span> : null}
        </div>
        {points.length > 0 ? (
          <ul className="mb-2 flex flex-col gap-1">
            {points.map((point, index) => (
              <li key={point.id} className="group flex items-center gap-1.5 rounded-lg border border-edge/80 bg-muted/35 px-2.5 py-1">
                <span className="w-4 shrink-0 text-[11.5px] text-muted-foreground tabular-nums">{index + 1}.</span>
                <input
                  type="text"
                  aria-label={`Point ${index + 1}`}
                  value={point.text}
                  onChange={(event) => editPointText(point.id, event.target.value)}
                  className="min-w-0 flex-1 bg-transparent text-[13px] text-foreground outline-none"
                />
                <button
                  type="button"
                  aria-label={`Remove point ${index + 1}`}
                  onClick={() => removePoint(point.id)}
                  className="grid size-5 shrink-0 place-items-center rounded-md text-muted-foreground opacity-70 transition-colors hover:bg-accent hover:text-foreground hover:opacity-100"
                >
                  <X className="size-3.5" />
                </button>
              </li>
            ))}
          </ul>
        ) : null}

        <div className="flex items-center gap-1.5">
          <Input
            aria-label="Add something to bring up"
            placeholder="Add one, or paste a list"
            value={draftPoint}
            onChange={(event) => setDraftPoint(event.target.value)}
            onKeyDown={onInputKeyDown}
            onPaste={onInputPaste}
            className="h-8 flex-1 text-[13px]"
          />
          <Button size="icon-sm" variant="outline" aria-label="Add" disabled={!draftPoint.trim()} onClick={commitDraftPoint}>
            <Plus />
          </Button>
        </div>
      </div>
    </div>
  );
}

/** Pre-meeting brief card shown on Meetings Home before recording starts; auto-saves immediately like Notes. */
export function BriefEditorCard() {
  const client = useQueryClient();
  const statusQuery = useQuery(queries.coachStatus);
  const draftQuery = useQuery(queries.coachDraft);
  const status = statusQuery.data;

  const [brief, setBrief] = useState<CoachBrief | null>(null);
  const [saveNote, setSaveNote] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const [problem, setProblem] = useState("");
  const latest = useRef<{ brief: CoachBrief | null; savedJson: string }>({ brief: null, savedJson: "" });

  useEffect(() => {
    if (!draftQuery.data) return;
    const incomingJson = JSON.stringify(draftQuery.data);
    const localJson = latest.current.brief ? JSON.stringify(latest.current.brief) : "";
    if (latest.current.brief && localJson !== latest.current.savedJson) return;
    latest.current.savedJson = incomingJson;
    latest.current.brief = draftQuery.data;
    setBrief(draftQuery.data);
  }, [draftQuery.data]);

  const flush = useMemo(
    () =>
      inTurn(async () => {
        const current = latest.current.brief;
        if (!current) return;
        const serialized = JSON.stringify(current);
        if (serialized === latest.current.savedJson) return;
        setSaveNote("saving");
        setProblem("");
        try {
          const saved = await api.put<CoachBrief>("/api/coach/draft", current);
          latest.current.savedJson = JSON.stringify(saved);
          client.setQueryData(["coach-draft"], saved);
          setSaveNote("saved");
        } catch (error) {
          setSaveNote("error");
          setProblem(errorText(error));
        }
      }),
    [client],
  );

  useEffect(() => {
    if (!brief || JSON.stringify(brief) === latest.current.savedJson) return;
    const timer = setTimeout(() => void flush(), SAVE_DELAY_MS);
    return () => clearTimeout(timer);
  }, [brief, flush]);

  const update = (next: CoachBrief) => {
    latest.current.brief = next;
    setBrief(next);
  };

  const current = brief ?? { context: "", points: [] };
  const hasContent = Boolean(current.context.trim() || current.points.length > 0);

  return (
    <Card className="px-4 py-4">
      <div className="mb-2.5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <h2 className="text-[13px] font-semibold text-muted-foreground">Before you start</h2>
          {status?.ready && hasContent ? <Badge variant="success">Coach ready</Badge> : null}
        </div>
        <div className="flex items-center gap-2">
          {saveNote === "saving" ? <span className="text-[11.5px] text-muted-foreground">Saving…</span> : null}
          {saveNote === "saved" ? <span className="text-[11.5px] text-muted-foreground">Saved</span> : null}
          {hasContent ? (
            <button
              type="button"
              onClick={() => update({ context: "", points: [] })}
              className="text-[12px] text-muted-foreground transition-colors hover:text-foreground"
            >
              Clear
            </button>
          ) : null}
        </div>
      </div>

      <BriefFields
        context={current.context}
        points={current.points}
        onContextChange={(context) => update({ ...current, context })}
        onPointsChange={(points) => update({ ...current, points })}
      />

      {problem ? <InlineError>{problem}</InlineError> : null}

      <div className="mt-3 text-[12px] text-muted-foreground">
        {!status?.configured ? (
          <span>
            Add a Claude API key in{" "}
            <Link to="/updates" draggable={false} className="font-medium text-primary hover:underline">
              Settings
            </Link>{" "}
            to have Claude help you during the meeting.
          </span>
        ) : !status.enabled ? (
          <span>
            The coach is off. You can turn it on in{" "}
            <Link to="/updates" draggable={false} className="font-medium text-primary hover:underline">
              Settings
            </Link>
            .
          </span>
        ) : hasContent ? (
          <span>The coach uses this as soon as the meeting starts.</span>
        ) : (
          <span>Leave this empty and Claude stays out of the meeting.</span>
        )}
      </div>
    </Card>
  );
}

/** Glanceable live coach panel shown at the top of the sidebar during a live recorded meeting. */
export function LiveCoachCard({ meetingId }: { meetingId: string }) {
  const client = useQueryClient();
  const statusQuery = useQuery(queries.coachStatus);
  const coachQuery = useQuery(queries.meetingCoach(meetingId));
  const transcript = useOpenTranscript();

  const status = statusQuery.data;
  const coach = coachQuery.data;

  const [editingBrief, setEditingBrief] = useState(false);
  const [editContext, setEditContext] = useState("");
  const [editPoints, setEditPoints] = useState<CoachPoint[]>([]);
  const [quickPoint, setQuickPoint] = useState("");
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [problem, setProblem] = useState("");

  const openEditor = () => {
    setEditContext(coach?.context ?? "");
    setEditPoints(coach?.points ?? []);
    setEditingBrief(true);
    setProblem("");
  };

  const runAction = async (name: string, work: () => Promise<CoachState>) => {
    setBusyAction(name);
    setProblem("");
    try {
      const next = await work();
      client.setQueryData(["meeting-coach", meetingId], next);
    } catch (error) {
      setProblem(errorText(error));
    } finally {
      setBusyAction(null);
    }
  };

  const saveEditedBrief = async () => {
    await runAction("brief", () =>
      api.put<CoachState>(`/api/meetings/${encodeURIComponent(meetingId)}/coach/brief`, {
        context: editContext,
        points: editPoints,
      }),
    );
    setEditingBrief(false);
  };

  const addQuickPoint = async () => {
    const items = parsePastedPoints(quickPoint);
    if (!items.length || !coach) return;
    setQuickPoint("");
    const nextPoints = appendPoints(coach.points, items);
    await runAction("add-point", () =>
      api.put<CoachState>(`/api/meetings/${encodeURIComponent(meetingId)}/coach/brief`, {
        context: coach.context,
        points: nextPoints,
      }),
    );
  };

  const togglePoint = (point: CoachPoint) =>
    void runAction(`point-${point.id}`, () =>
      api.post<CoachState>(`/api/meetings/${encodeURIComponent(meetingId)}/coach/points/${encodeURIComponent(point.id)}/status`, {
        status: togglePointStatus(point.status),
      }),
    );

  const dismiss = (suggestionId: string) =>
    void runAction(`dismiss-${suggestionId}`, () =>
      api.post<CoachState>(`/api/meetings/${encodeURIComponent(meetingId)}/coach/suggestions/${encodeURIComponent(suggestionId)}/dismiss`),
    );

  const nudgeNow = () => void runAction("nudge", () => api.post<CoachState>(`/api/meetings/${encodeURIComponent(meetingId)}/coach/nudge`));
  const pause = () => void runAction("pause", () => api.post<CoachState>(`/api/meetings/${encodeURIComponent(meetingId)}/coach/pause`));
  const resume = () => void runAction("resume", () => api.post<CoachState>(`/api/meetings/${encodeURIComponent(meetingId)}/coach/resume`));

  const badge = runStatusMeta(coach?.status ?? "idle");
  const counts = briefCounts(coach?.points ?? []);
  const thinking = coach?.status === "thinking";
  const active = coach?.active ?? false;
  const ready = status?.ready ?? false;
  const errorMessage = problem || coach?.error || "";

  return (
    <Card className="shrink-0 px-4 py-4 @max-[959px]:col-span-2">
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <h2 className="text-[13px] font-semibold text-muted-foreground">Coach</h2>
          <Badge variant={badge.variant}>
            {thinking ? <LoaderCircle className="size-3 animate-spin" /> : null}
            {badge.label}
          </Badge>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <Button
            size="sm"
            variant="outline"
            disabled={!ready || thinking || busyAction !== null}
            onClick={nudgeNow}
            title="Have Claude read the meeting now"
          >
            <Sparkles />
            Ask now
          </Button>
          {active ? (
            <Button size="icon-sm" variant="ghost" aria-label="Pause coach" title="Pause coach" disabled={busyAction !== null} onClick={pause}>
              <Pause />
            </Button>
          ) : (
            <Button
              size="icon-sm"
              variant="ghost"
              aria-label="Start coach"
              title="Start coach"
              disabled={!ready || busyAction !== null}
              onClick={resume}
            >
              <Play />
            </Button>
          )}
          <Button
            size="icon-sm"
            variant="ghost"
            aria-label={editingBrief ? "Close" : "Change what you want from this meeting"}
            title={editingBrief ? "Close" : "Change what you want from this meeting"}
            onClick={() => (editingBrief ? setEditingBrief(false) : openEditor())}
          >
            <PencilLine />
          </Button>
        </div>
      </div>

      {editingBrief ? (
        <div className="mt-3 border-t pt-3">
          <BriefFields
            context={editContext}
            points={editPoints}
            onContextChange={setEditContext}
            onPointsChange={setEditPoints}
            compact
          />
          <div className="mt-3 flex justify-end gap-2">
            <Button size="sm" variant="ghost" onClick={() => setEditingBrief(false)}>
              Cancel
            </Button>
            <Button size="sm" disabled={busyAction === "brief"} onClick={() => void saveEditedBrief()}>
              Save
            </Button>
          </div>
        </div>
      ) : (
        <>
          {coach && coach.suggestions.length > 0 ? (
            <div className="mt-3 flex flex-col gap-1.5" aria-live="polite">
              {coach.suggestions.map((item) => {
                const meta = SUGGESTION_META[item.kind];
                return (
                  <div
                    key={item.id}
                    className="flex items-start gap-2 rounded-lg border border-edge bg-selected/65 px-2.5 py-2"
                  >
                    <Badge variant={meta.variant} className="mt-0.5">
                      {meta.label}
                    </Badge>
                    <p className="min-w-0 flex-1 text-[13px] font-medium leading-snug text-foreground">{item.text}</p>
                    <button
                      type="button"
                      aria-label="Dismiss suggestion"
                      title="Dismiss"
                      onClick={() => dismiss(item.id)}
                      className="grid size-5 shrink-0 place-items-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
                    >
                      <X className="size-3.5" />
                    </button>
                  </div>
                );
              })}
            </div>
          ) : null}

          {coach?.context ? (
            <p className="mt-3 line-clamp-2 text-[12px] leading-snug text-muted-foreground">{coach.context}</p>
          ) : null}

          <div className="mt-3">
            {counts.total > 0 ? (
              <>
                <div className="mb-1.5 flex items-center justify-between text-[11.5px] font-medium text-muted-foreground">
                  <span>Things to bring up</span>
                  <span className="tabular-nums">
                    {counts.covered} of {counts.total} done
                  </span>
                </div>
                <ul className="flex flex-col gap-1">
                  {coach!.points.map((point) => (
                    <li key={point.id} className="flex items-start gap-2 rounded-lg px-1.5 py-1 transition-colors hover:bg-accent/55">
                      <button
                        type="button"
                        onClick={() => togglePoint(point)}
                        aria-label={`Mark “${point.text}” as ${togglePointStatus(point.status) === "covered" ? "done" : "not done"}`}
                        className="flex min-w-0 flex-1 items-start gap-2 text-left outline-none"
                      >
                        <PointIcon status={point.status} />
                        <span className="min-w-0 flex-1">
                          <span
                            className={cn(
                              "block text-[13px] leading-snug",
                              point.status === "covered" ? "text-muted-foreground line-through" : "text-foreground",
                            )}
                          >
                            {point.text}
                          </span>
                          {point.note ? <span className="mt-0.5 block text-[11.5px] text-muted-foreground">{point.note}</span> : null}
                        </span>
                      </button>
                      {point.entry_time !== null ? (
                        <button
                          type="button"
                          onClick={() => transcript?.showMoment(point.entry_time!)}
                          title="Show this moment"
                          className="shrink-0 rounded-md px-1.5 py-0.5 text-[11.5px] text-primary tabular-nums transition-colors hover:bg-accent"
                        >
                          {formatDuration(point.entry_time)}
                        </button>
                      ) : null}
                    </li>
                  ))}
                </ul>
              </>
            ) : !coach?.context && !coach?.suggestions.length ? (
              <p className="text-[12.5px] text-muted-foreground">
                {ready
                  ? "Add something you want to bring up, and Claude will keep track of it."
                  : "Set up the coach in Settings and Claude can help you here."}
              </p>
            ) : null}

            <div className="mt-2.5 flex items-center gap-1.5">
              <Input
                aria-label="Add something to bring up"
                placeholder="Add something to bring up"
                value={quickPoint}
                onChange={(event) => setQuickPoint(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.nativeEvent.isComposing) {
                    event.preventDefault();
                    void addQuickPoint();
                  }
                }}
                className="h-7 flex-1 text-[12.5px]"
              />
              <Button size="icon-sm" variant="ghost" aria-label="Add" disabled={!quickPoint.trim()} onClick={() => void addQuickPoint()}>
                <Plus />
              </Button>
            </div>
          </div>
        </>
      )}

      {errorMessage ? (
        <InlineError>
          {errorMessage}{" "}
          {errorMessage.includes("Settings") ? (
            <Link to="/updates" draggable={false} className="underline">
              Open Settings
            </Link>
          ) : null}
        </InlineError>
      ) : null}

      <div className="mt-3 flex items-center justify-between border-t pt-2.5 text-[11.5px] text-muted-foreground tabular-nums">
        <span>{coach ? formatCoachCost(coach.usage) : "No checks yet"}</span>
        {!ready ? (
          <Link to="/updates" draggable={false} className="font-medium text-primary hover:underline">
            Coach settings
          </Link>
        ) : null}
      </div>
    </Card>
  );
}

/** Brief and final checklist card shown on saved meetings that used the coach; renders nothing otherwise. */
export function SavedCoachCard({ meetingId }: { meetingId: string }) {
  const client = useQueryClient();
  const coachQuery = useQuery(queries.meetingCoach(meetingId));
  const transcript = useOpenTranscript();
  const player = useMeetingPlayer();
  const coach = coachQuery.data;

  if (!hasCoachRecord(coach)) return null;
  const counts = briefCounts(coach!.points);
  const playable = Boolean(player && !player.problem);

  const togglePoint = async (point: CoachPoint) => {
    const next = await api.post<CoachState>(
      `/api/meetings/${encodeURIComponent(meetingId)}/coach/points/${encodeURIComponent(point.id)}/status`,
      { status: togglePointStatus(point.status) },
    );
    client.setQueryData(["meeting-coach", meetingId], next);
  };

  return (
    <Card className="shrink-0 px-4 py-4 @max-[959px]:col-span-2">
      <div className="mb-2 flex items-center justify-between gap-2">
        <h2 className="text-[13px] font-semibold text-muted-foreground">What you wanted from it</h2>
        {counts.total > 0 ? (
          <Badge variant={counts.covered === counts.total ? "success" : "default"}>
            {counts.covered} of {counts.total} done
          </Badge>
        ) : null}
      </div>

      {coach!.context ? <p className="mb-2.5 text-[12.5px] leading-snug text-muted-foreground">{coach!.context}</p> : null}

      {counts.total > 0 ? (
        <ul className="flex flex-col gap-1">
          {coach!.points.map((point) => (
            <li key={point.id} className="flex items-start gap-2 rounded-lg px-1.5 py-1 transition-colors hover:bg-accent/55">
              <button
                type="button"
                onClick={() => void togglePoint(point)}
                aria-label={`Mark “${point.text}” as ${togglePointStatus(point.status) === "covered" ? "done" : "not done"}`}
                className="flex min-w-0 flex-1 items-start gap-2 text-left outline-none"
              >
                <PointIcon status={point.status} />
                <span className="min-w-0 flex-1">
                  <span
                    className={cn(
                      "block text-[13px] leading-snug",
                      point.status === "covered" ? "text-muted-foreground line-through" : "text-foreground",
                    )}
                  >
                    {point.text}
                  </span>
                  {point.note ? <span className="mt-0.5 block text-[11.5px] text-muted-foreground">{point.note}</span> : null}
                </span>
              </button>
              {point.entry_time !== null ? (
                <button
                  type="button"
                  onClick={() => {
                    transcript?.showMoment(point.entry_time!);
                    if (playable) player?.playFrom(point.entry_time!);
                  }}
                  title={playable ? "Play from here" : "Show this moment"}
                  className="shrink-0 rounded-md px-1.5 py-0.5 text-[11.5px] text-primary tabular-nums transition-colors hover:bg-accent"
                >
                  {formatDuration(point.entry_time)}
                </button>
              ) : null}
            </li>
          ))}
        </ul>
      ) : null}

      {coach!.usage.checks > 0 ? (
        <div className="mt-2.5 border-t pt-2 text-[11.5px] text-muted-foreground tabular-nums">
          {formatCoachCost(coach!.usage)}
        </div>
      ) : null}
    </Card>
  );
}
