import { useQuery, useQueryClient } from "@tanstack/react-query";
import { LoaderCircle, RefreshCw, Sparkles } from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ClipboardEvent, type KeyboardEvent, type ReactNode } from "react";
import { useLocation } from "react-router";
import { api, errorText } from "../lib/api";
import { inTurn } from "../lib/draft";
import { markdownBlocks, type Block, type Span } from "../lib/markdown";
import { joinLines, noteForHit, parseNotes, pasteLines, serializeNotes, splitLine, withText, type Caret, type NoteLine, type Notes } from "../lib/notes";
import { onBeforeClose } from "../lib/platform";
import { queries } from "../lib/queries";
import type { DictionarySave } from "../lib/store";
import { cn } from "../lib/utils";
import { SaveCue } from "../pages/dictionary";
import { formatDuration } from "../pages/history";
import { useMeetingPlayer } from "../pages/meeting-player";
import { CopyButton } from "./copy-button";
import { Card, InlineError } from "./parts";
import { useOpenTranscript, type Landing } from "./transcript-tools";
import { Button } from "./ui/button";

/** Notes go to the core this long after the last change, so a burst of typing is one save. */
const SAVE_DELAY_MS = 600;
const LANDED_MS = 2400;
const IDLE: DictionarySave = { state: "idle", error: "", retry: false };

const notesPath = (meetingId: string) => `/api/meetings/${encodeURIComponent(meetingId)}/notes`;

/**
 * A meeting's notes as the page edits them. They save themselves shortly after each change, when the page is
 * left and before the window closes; nothing is written until the file has been read, so a slow read never
 * costs the notes already in it.
 */
function useNotes(meetingId: string) {
  const [notes, setNotes] = useState<Notes | null>(null);
  const [save, setSave] = useState<DictionarySave>(IDLE);
  // Saves read the newest notes and the meeting's newest id (it is renamed when a named recording is saved).
  const latest = useRef({ id: meetingId, notes, saved: "" });
  latest.current.id = meetingId;
  const loaded = useQuery({ queryKey: ["meeting-notes", meetingId], queryFn: () => api.get<{ text: string }>(notesPath(meetingId)), staleTime: 0, gcTime: 0 });
  useEffect(() => {
    const now = latest.current;
    // What is being typed wins over a second read of the file.
    if (!loaded.data || (now.notes && serializeNotes(now.notes) !== now.saved)) return;
    now.saved = loaded.data.text;
    now.notes = parseNotes(loaded.data.text);
    setNotes(now.notes);
  }, [loaded.data]);

  const flush = useMemo(
    () =>
      inTurn(async () => {
        const now = latest.current;
        const text = now.notes ? serializeNotes(now.notes) : now.saved;
        if (text === now.saved) return;
        setSave({ state: "saving", error: "", retry: false });
        try {
          await api.put(notesPath(now.id), { text });
          now.saved = text;
          setSave({ state: "saved", error: "", retry: false });
        } catch (error) {
          setSave({ state: "failed", error: `That didn't save. ${errorText(error)}`, retry: true });
        }
      }),
    [],
  );
  useEffect(() => {
    if (!notes || serializeNotes(notes) === latest.current.saved) return;
    const timer = setTimeout(() => void flush(), SAVE_DELAY_MS);
    return () => clearTimeout(timer);
  }, [notes, meetingId, flush]);
  useEffect(() => {
    const forget = onBeforeClose(flush);
    return () => {
      forget();
      void flush();
    };
  }, [flush]);

  const edit = (change: (lines: NoteLine[]) => NoteLine[]) => {
    const now = latest.current;
    if (!now.notes) return;
    now.notes = { ...now.notes, lines: change(now.notes.lines) };
    setNotes(now.notes);
  };
  return { notes, edit, save, retry: () => void flush(), problem: loaded.isError ? errorText(loaded.error) : "" };
}

/** A meeting's summary, when an agent has saved one; asked for again whenever the window comes back to the front. */
function useSummary(meetingId: string, wanted: boolean): string {
  const summary = useQuery({
    queryKey: ["meeting-summary", meetingId],
    queryFn: () => api.get<{ text: string }>(`/api/meetings/${encodeURIComponent(meetingId)}/summary`),
    enabled: wanted,
    staleTime: 0,
    gcTime: 0,
    retry: false,
  });
  const { refetch } = summary;
  useEffect(() => {
    if (!wanted) return;
    const again = () => void refetch();
    window.addEventListener("focus", again);
    return () => window.removeEventListener("focus", again);
  }, [wanted, refetch]);
  return summary.data?.text.trim() ? summary.data.text : "";
}

function spans(parts: Span[]): ReactNode {
  return parts.map((part, at) =>
    part.style === "bold" ? (
      <strong key={at} className="font-semibold">{part.text}</strong>
    ) : part.style === "italic" ? (
      <em key={at}>{part.text}</em>
    ) : part.style === "code" ? (
      <code key={at} className="rounded-[4px] bg-muted px-1 font-mono text-[12px]">{part.text}</code>
    ) : (
      part.text
    ),
  );
}

function MarkdownBlock({ block }: { block: Block }) {
  if (block.kind === "rule") return <hr className="my-3" />;
  if (block.kind === "paragraph") return <p dir="auto" className="mb-2 last:mb-0">{spans(block.spans)}</p>;
  if (block.kind === "heading") {
    const Heading = block.level <= 2 ? "h3" : "h4";
    const size = block.level === 1 ? "text-[15px]" : block.level === 2 ? "text-[13.5px]" : "text-[12.5px] text-muted-foreground";
    return <Heading dir="auto" className={cn("mt-4 mb-1 font-semibold first:mt-0", size)}>{spans(block.spans)}</Heading>;
  }
  return (
    <ul className="mb-2 flex flex-col gap-1 last:mb-0">
      {block.items.map((item, at) => (
        <li key={at} dir="auto" className="flex gap-2" style={{ paddingInlineStart: item.depth * 16 }}>
          <span aria-hidden={item.number === null} className="min-w-3 shrink-0 text-muted-foreground tabular-nums">{item.number ?? "•"}</span>
          <span className="min-w-0">{spans(item.spans)}</span>
        </li>
      ))}
    </ul>
  );
}

/** A summary an agent saved, drawn plainly: headings, lists, bold and paragraphs. */
export function Markdown({ text }: { text: string }) {
  const blocks = useMemo(() => markdownBlocks(text), [text]);
  return (
    <div className="selectable text-[13px] leading-relaxed">
      {blocks.map((block, at) => (
        <MarkdownBlock key={at} block={block} />
      ))}
    </div>
  );
}

type Tab = "summary" | "notes";
const TABS: { value: Tab; label: string }[] = [
  { value: "summary", label: "Summary" },
  { value: "notes", label: "Notes" },
];

/**
 * Notes beside the transcript. Each line shows the meeting time at which it was started; clicking that time
 * shows the moment in the transcript and, once the meeting is saved, plays from it. While recording, a new
 * line is stamped with the time since the meeting started (`recordingSince`); afterwards with the playhead's
 * time once something has been played, or not at all. A saved summary sits behind a second tab.
 */
export function NotesCard({ meetingId, recordingSince, withSummary = false, className }: { meetingId: string; recordingSince: string | null; withSummary?: boolean; className?: string }) {
  const client = useQueryClient();
  const { notes, edit, save, retry, problem } = useNotes(meetingId);
  const summary = useSummary(meetingId, withSummary);
  const coachStatus = useQuery({ ...queries.coachStatus, enabled: withSummary }).data;
  const coachState = useQuery({ ...queries.meetingCoach(meetingId), enabled: withSummary }).data;
  const [summaryRequestError, setSummaryRequestError] = useState("");
  const [startingSummary, setStartingSummary] = useState(false);
  const transcript = useOpenTranscript();
  const player = useMeetingPlayer();
  const location = useLocation();
  const landing = (location.state as Landing | null)?.note;
  const [picked, setPicked] = useState<Tab | null>(null);
  const tab: Tab = summary ? (picked ?? (landing ? "notes" : "summary")) : "notes";
  const summarizing = startingSummary || (coachState?.summarizing ?? false);
  const summaryError = summaryRequestError || coachState?.summary_error || "";
  const canSummarize = withSummary && (coachStatus?.configured ?? false);

  const generateSummary = async () => {
    setSummaryRequestError("");
    setStartingSummary(true);
    try {
      await api.post(`/api/meetings/${encodeURIComponent(meetingId)}/coach/summary`);
      setPicked("summary");
      void client.invalidateQueries({ queryKey: ["meeting-coach", meetingId] });
    } catch (error) {
      setSummaryRequestError(errorText(error));
    } finally {
      setStartingSummary(false);
    }
  };
  const body = useRef<HTMLDivElement>(null);
  const caret = useRef<Caret | null>(null);
  const lines = notes?.lines ?? [];
  const last = lines.length - 1;

  const now = (): number | null => (recordingSince ? Math.max(0, (Date.now() - Date.parse(recordingSince)) / 1000) : player && player.lineId !== null ? player.position() : null);
  const field = (at: number) => body.current?.querySelector<HTMLTextAreaElement>(`[data-note="${at}"] textarea`) ?? null;
  // The caret is put where an edit left it once the lines are drawn again.
  useLayoutEffect(() => {
    const wanted = caret.current;
    const target = wanted && field(wanted.at);
    if (!wanted || !target) return;
    caret.current = null;
    target.focus();
    target.setSelectionRange(wanted.offset, wanted.offset);
  });
  const change = (edited: (lines: NoteLine[]) => { lines: NoteLine[]; caret: Caret }) =>
    edit((current) => {
      const next = edited(current);
      caret.current = next.caret;
      return next.lines;
    });

  // A search result that was a note: its line is brought into view and marked for a moment.
  const landed = useRef("");
  const loaded = notes !== null;
  useEffect(() => {
    if (!landing || !loaded || tab !== "notes" || landed.current === location.key) return;
    landed.current = location.key;
    const at = noteForHit(lines, landing.start, landing.snippet);
    const row = at === null ? null : body.current?.querySelector<HTMLElement>(`[data-note="${at}"]`);
    if (!row) return;
    row.scrollIntoView({ block: "nearest" });
    row.setAttribute("data-landed", "");
    const timer = setTimeout(() => row.removeAttribute("data-landed"), LANDED_MS);
    return () => clearTimeout(timer);
    // Once per visit, when the notes arrive: `lines` is left out so later edits don't land again.
  }, [landing, loaded, tab, location.key]);

  const keys = (event: KeyboardEvent<HTMLTextAreaElement>, at: number) => {
    const { selectionStart: from, selectionEnd: to, value } = event.currentTarget;
    const collapsed = from === to;
    if (event.key === "Enter" && !event.nativeEvent.isComposing) {
      const time = now();
      change((current) => splitLine(collapsed ? current : withText(current, at, value.slice(0, from) + value.slice(to), time), at, from, time));
    } else if (event.key === "Backspace" && collapsed && from === 0 && at > 0) change((current) => joinLines(current, at));
    else if (event.key === "Delete" && collapsed && from === value.length && at < last) change((current) => joinLines(current, at + 1));
    else if (event.key === "ArrowUp" && collapsed && from === 0 && at > 0) change((current) => ({ lines: current, caret: { at: at - 1, offset: current[at - 1]?.text.length ?? 0 } }));
    else if (event.key === "ArrowDown" && collapsed && from === value.length && at < last) change((current) => ({ lines: current, caret: { at: at + 1, offset: 0 } }));
    else return;
    event.preventDefault();
  };
  const typed = (at: number, value: string) => {
    const time = now();
    // Dropped or composed text can carry line breaks that Enter never sees.
    if (/[\r\n]/.test(value)) change((current) => pasteLines(current, at, 0, current[at]?.text.length ?? 0, value, time));
    else edit((current) => withText(current, at, value, time));
  };
  const pasted = (event: ClipboardEvent<HTMLTextAreaElement>, at: number) => {
    const text = event.clipboardData.getData("text/plain");
    if (!/[\r\n]/.test(text)) return;
    event.preventDefault();
    const { selectionStart: from, selectionEnd: to } = event.currentTarget;
    const time = now();
    change((current) => pasteLines(current, at, from, to, text, time));
  };

  const playable = Boolean(player && !player.problem);
  const hint = recordingSince
    ? "Each note gets the time you started it. Click the time to see what was being said."
    : playable
      ? "Click a time to play from there. A new note gets the time the player is at."
      : "Click a time to see what was being said.";
  return (
    <Card className={cn("notes-card flex flex-col overflow-hidden", className)}>
      <div className="flex min-h-[19px] shrink-0 items-center gap-4 px-4 pt-4 pb-2.5">
        {summary ? (
          <div role="tablist" aria-label="Summary and notes" className="flex gap-4">
            {TABS.map(({ value, label }) => (
              <button
                key={value}
                role="tab"
                id={`meeting-tab-${value}`}
                aria-selected={tab === value}
                aria-controls="meeting-tab-panel"
                onClick={() => setPicked(value)}
                className={cn(
                  "rounded-sm text-[13px] font-semibold text-muted-foreground outline-none transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/40",
                  tab === value && "text-foreground underline decoration-primary decoration-2 underline-offset-[6px]",
                )}
              >
                {label}
              </button>
            ))}
          </div>
        ) : (
          <h2 className="text-[13px] font-semibold text-muted-foreground">Notes</h2>
        )}
        <div className="ml-auto flex min-w-0 items-center gap-2">
          {tab === "notes" ? <SaveCue save={save} onRetry={retry} /> : null}
          {withSummary && (tab === "summary" || lines.some((line) => line.text.trim())) ? (
            <CopyButton small label={tab === "summary" ? "Copy the summary" : "Copy the notes"} read={() => (tab === "summary" || !notes ? summary : serializeNotes(notes))} />
          ) : null}
          {canSummarize && (!summary || tab === "summary") ? (
            <Button
              size="sm"
              variant="outline"
              disabled={summarizing}
              onClick={() => void generateSummary()}
              className="h-6 px-2 text-[11.5px]"
            >
              {summarizing ? <LoaderCircle className="animate-spin" /> : summary ? <RefreshCw /> : <Sparkles />}
              {summarizing ? "Summarising…" : summary ? "Summarise again" : "Summarise"}
            </Button>
          ) : null}
        </div>
      </div>
      {summaryError ? (
        <div className="px-4 pb-2">
          <InlineError>{summaryError}</InlineError>
        </div>
      ) : null}
      {tab === "summary" ? (
        <div role="tabpanel" id="meeting-tab-panel" aria-labelledby="meeting-tab-summary" tabIndex={0} className="min-h-0 flex-1 overflow-y-auto px-4 pt-1 pb-4 outline-none">
          <Markdown text={summary} />
        </div>
      ) : (
        <>
          <div
            ref={body}
            role={summary ? "tabpanel" : undefined}
            id="meeting-tab-panel"
            aria-labelledby={summary ? "meeting-tab-notes" : undefined}
            // A click below the last line writes on it, as in any text box.
            onMouseDown={(event) => {
              if (event.target !== event.currentTarget || last < 0) return;
              event.preventDefault();
              change((current) => ({ lines: current, caret: { at: last, offset: current[last]?.text.length ?? 0 } }));
            }}
            className="min-h-0 flex-1 cursor-text overflow-y-auto px-4"
          >
            {problem ? <InlineError>{problem}</InlineError> : null}
            {lines.map((line, at) => {
              const stamp = line.stamp;
              const time = stamp === null ? "" : formatDuration(stamp);
              const action = playable ? `Play from ${time}` : `Show ${time} in the transcript`;
              return (
                <div key={at} data-note={at} className="-mx-1.5 grid grid-cols-[50px_minmax(0,1fr)] items-start gap-x-2 rounded-md px-1.5">
                  {stamp === null ? (
                    <span />
                  ) : (
                    <button
                      type="button"
                      aria-label={action}
                      title={action}
                      disabled={!transcript}
                      onClick={() => {
                        transcript?.showMoment(stamp);
                        if (playable) player?.playFrom(stamp);
                      }}
                      className="mt-[3px] -ml-1 h-[22px] cursor-pointer justify-self-start rounded-md px-1 text-[11.5px] leading-[22px] text-primary tabular-nums outline-none transition-colors hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/40"
                    >
                      {time}
                    </button>
                  )}
                  <textarea
                    rows={1}
                    dir="auto"
                    spellCheck={false}
                    aria-label={stamp === null ? `Note ${at + 1}` : `Note ${at + 1}, at ${time}`}
                    placeholder={last === 0 ? "Type a note" : undefined}
                    value={line.text}
                    onChange={(event) => typed(at, event.target.value)}
                    onKeyDown={(event) => keys(event, at)}
                    onPaste={(event) => pasted(event, at)}
                    className="block w-full resize-none bg-transparent py-0.5 text-[13.5px] leading-[22px] outline-none [field-sizing:content] placeholder:text-muted-foreground"
                  />
                </div>
              );
            })}
          </div>
          {/* A narrow window gives the room to the lines. */}
          <p className="shrink-0 px-4 pt-2 pb-3 text-[12px] text-muted-foreground max-[1199px]:hidden">{hint}</p>
        </>
      )}
    </Card>
  );
}
