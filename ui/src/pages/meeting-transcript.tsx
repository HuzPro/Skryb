import { useQueryClient, type QueryClient } from "@tanstack/react-query";
import { ArrowDown, ArrowUp, ArrowUpToLine, Pencil, PencilLine, Play, Plus, Trash2, Undo2, UsersRound, X } from "lucide-react";
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from "react";
import { Interlinear, useTranslationStatus } from "../components/english";
import { Card, ContextMenu, InlineError, type MenuItem } from "../components/parts";
import { TranscriptTools } from "../components/transcript-tools";
import { Button } from "../components/ui/button";
import { api, errorText } from "../lib/api";
import { awaitingEnglish, englishOf, hasArabic } from "../lib/english";
import { colourOf, inOrder, labelOf, talkShares, turnsOf } from "../lib/meetings";
import { useStore } from "../lib/store";
import { changedRun, neighbour, placesToFix, spanOf, type Span } from "../lib/transcript";
import type { Dictionary, LiveMeeting, MeetingEntry, MeetingTranscript } from "../lib/types";
import { cn } from "../lib/utils";
import { applyAcceptedSuggestion, termProblem } from "./dictionary";
import { formatDuration } from "./history";
import { PlayerBar, useMeetingPlayer } from "./meeting-player";

/** What the core answers every change to a saved meeting with: the whole transcript, and for a replace how many lines it changed. */
export type TranscriptView = MeetingTranscript & { changed?: number };

/** Shows a changed transcript wherever the window holds that meeting: its own page, and Home while it still shows the meeting just saved. */
export function applyView(client: QueryClient, id: string, view: MeetingTranscript): void {
  client.setQueryData<MeetingTranscript>(["meeting", id], (saved) => saved && { ...saved, ...view });
  client.setQueryData<LiveMeeting | null>(["meeting-live"], (live) => (live && live.id === id && live.status === "Saved" ? { ...live, ...view } : live));
}

/** Show English for a meeting: whether it is on and running, asking the core once for the English its Arabic lines are missing. */
export function useEnglish(meetingId: string | undefined, entries: MeetingEntry[]): { showEnglish: boolean; translating: boolean } {
  const showEnglish = useStore().settings?.saved.show_english ?? false;
  const translation = useTranslationStatus();
  const translating = showEnglish && Boolean(translation?.installed) && !translation?.error;
  const waiting = translating ? awaitingEnglish(entries) : 0;
  const asked = useRef("");
  useEffect(() => {
    if (!meetingId || !waiting || asked.current === meetingId) return;
    asked.current = meetingId;
    // Refused while the model is still downloading; the Model page says so.
    void api.post(`/api/meetings/${encodeURIComponent(meetingId)}/english`).catch(() => undefined);
  }, [meetingId, waiting]);
  return { showEnglish, translating };
}

/** The line open as a text box: where its caret starts, and its text when a save failed and it opened again. */
interface Editing {
  id: number;
  caret?: [number, number];
  text?: string;
}

interface Editor {
  /** Closes line `id`'s box: `text` is saved when it changed, null leaves the line alone; `next` opens the line after it. */
  close: (id: number, text: string | null, next?: boolean) => void;
  replay: (id: number) => void;
}

/** What a saved meeting's lines show on top of their text; a meeting still being recorded has none of it. */
interface Marks {
  playing: number | null;
  selection: Span | null;
  editing: Editing | null;
  editor: Editor;
  /** Shown under one line: the offer to fix a word everywhere. */
  under: { id: number; node: ReactNode } | null;
}

/** A real text box the size of its text, in the line's own font and place. Skryb's dictation types into it like any other. */
function EditBox({ line, editing, editor }: { line: MeetingEntry; editing: Editing; editor: Editor }) {
  const box = useRef<HTMLTextAreaElement>(null);
  useLayoutEffect(() => {
    const element = box.current;
    if (!element) return;
    element.focus({ preventScroll: true });
    const [from, to] = editing.caret ?? [element.value.length, element.value.length];
    element.setSelectionRange(from, to);
  }, [editing]);
  return (
    <textarea
      ref={box}
      rows={1}
      dir="auto"
      spellCheck={false}
      aria-label="Line text"
      defaultValue={editing.text ?? line.text}
      placeholder="Leave this empty to delete the line. You can undo it."
      onKeyDown={(event) => {
        if (event.nativeEvent.isComposing) return;
        if (event.key === "Escape") editor.close(line.id, null);
        else if (event.key === "Enter") editor.close(line.id, event.currentTarget.value, event.ctrlKey || event.metaKey);
        else if (event.code === "Space" && event.ctrlKey) editor.replay(line.id);
        else return;
        event.preventDefault();
      }}
      // Another window taking the focus leaves the box open; clicking away inside this one saves it.
      onBlur={(event) => document.hasFocus() && editor.close(line.id, event.currentTarget.value)}
      className="block w-full resize-none overflow-hidden bg-transparent p-0 outline-none [field-sizing:content] placeholder:text-muted-foreground"
    />
  );
}

const Line = memo(function Line({
  line,
  showEnglish,
  translating,
  editable,
  playing,
  selected,
  editing,
  editor,
  under,
}: {
  line: MeetingEntry;
  showEnglish: boolean;
  translating: boolean;
  editable: boolean;
  playing: boolean;
  selected: boolean;
  editing: Editing | null;
  editor: Editor | undefined;
  under: ReactNode;
}) {
  const [heardShown, setHeardShown] = useState(false);
  const english = showEnglish ? englishOf(line) : null;
  const edited = editable && line.edited && line.heard;
  const mark = edited ? (
    <button
      type="button"
      data-find-skip
      aria-expanded={heardShown}
      title="See what Skryb heard"
      onClick={() => setHeardShown(!heardShown)}
      className={cn("align-baseline text-[11.5px] text-muted-foreground hover:text-foreground hover:underline", !english && "ms-1.5")}
    >
      edited
    </button>
  ) : null;
  return (
    <>
      <div
        data-line={line.id}
        tabIndex={editable ? (playing ? 0 : -1) : undefined}
        aria-current={playing || undefined}
        className={cn(
          "group/line relative -mx-1.5 rounded-md px-1.5 transition-colors",
          english && !editing ? "mb-2.5 last:mb-0" : "mb-1 last:mb-0",
          // The pencil's own room, so it never sits on the words.
          editable && "scroll-my-16 cursor-pointer pr-7 outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/40",
          selected && "bg-selected hover:bg-selected",
          playing && "bg-[color-mix(in_oklab,var(--speaker)_16%,transparent)] hover:bg-[color-mix(in_oklab,var(--speaker)_22%,transparent)]",
          // A bar in the speaker's colour marks the playing line where the tint alone is faint, as on Me's grey.
          playing && !editing && "before:absolute before:inset-y-1 before:left-0 before:w-0.5 before:rounded-full before:bg-[var(--speaker)]",
          editing && "cursor-text bg-card ring-1 ring-primary hover:bg-card",
        )}
      >
        {editing && editor ? (
          <EditBox line={line} editing={editing} editor={editor} />
        ) : english ? (
          <>
            <Interlinear line={english} />
            {mark}
          </>
        ) : (
          <p dir="auto" className="max-w-[95ch]">
            {line.text}
            {mark}
            {translating && hasArabic(line.text) ? (
              <span dir="ltr" data-find-skip className="block text-[12px] text-muted-foreground">
                Translating…
              </span>
            ) : null}
          </p>
        )}
        {edited && heardShown && !editing ? (
          <div dir="ltr" data-find-skip className="flex flex-wrap items-baseline gap-x-3 pb-0.5 text-[12.5px] text-muted-foreground">
            <span className="min-w-0">
              Skryb heard “<bdi>{line.heard}</bdi>”
            </span>
            <Button variant="link" data-action="revert" className="text-[12.5px]">
              Put it back
            </Button>
          </div>
        ) : null}
        {editable && !editing ? (
          // Out of the Tab order, which would otherwise stop at every line: Enter and F2 edit the playing line.
          <button
            type="button"
            data-action="edit"
            tabIndex={-1}
            aria-label="Edit line"
            title="Edit line (Enter)"
            className="absolute top-px right-1 grid size-5 place-items-center rounded text-muted-foreground opacity-0 transition-opacity hover:text-foreground group-hover/line:opacity-100 group-focus-visible/line:opacity-100"
          >
            <Pencil className="size-3" />
          </button>
        ) : null}
      </div>
      {under}
    </>
  );
});

/**
 * The transcript's lines, one heading per change of speaker. A turn is keyed by its first line and a line by its id, as
 * the speaker a line belongs to can change under it. With `marks` each line is one a click plays and Enter edits.
 */
export function Turns({
  lines,
  names,
  showEnglish,
  translating,
  onNameClick,
  marks,
}: {
  lines: MeetingEntry[];
  names: Record<string, string>;
  showEnglish: boolean;
  translating: boolean;
  onNameClick: (key: string) => void;
  marks?: Marks;
}) {
  const turns = useMemo(() => turnsOf(lines), [lines]);
  let at = -1;
  return turns.map((turn) => (
    <div
      key={turn.lines[0]!.id}
      style={{ ["--speaker" as string]: colourOf(turn.key) }}
      className="grid grid-cols-1 gap-x-5 gap-y-0.5 border-b py-2.5 last:border-b-0 min-[1200px]:grid-cols-[180px_minmax(0,1fr)]"
    >
      <div className="flex items-baseline gap-2 min-[1200px]:flex-col min-[1200px]:items-end min-[1200px]:gap-0">
        <button onClick={() => onNameClick(turn.key)} className="max-w-full truncate text-[13px] font-semibold text-[var(--speaker)] hover:underline">
          {labelOf(turn.key, names)}
        </button>
        <div className="flex h-5 items-center">
          <time className="text-[11.5px] text-muted-foreground tabular-nums">{formatDuration(turn.start)}</time>
        </div>
      </div>
      <div className="selectable text-[13.5px] leading-relaxed">
        {turn.lines.map((line) => {
          at += 1;
          return (
            <Line
              key={line.id}
              line={line}
              showEnglish={showEnglish}
              translating={translating}
              editable={Boolean(marks)}
              playing={marks?.playing === line.id}
              selected={Boolean(marks?.selection && at >= marks.selection.from && at <= marks.selection.to)}
              editing={marks?.editing?.id === line.id ? marks.editing : null}
              editor={marks?.editor}
              under={marks?.under?.id === line.id ? marks.under.node : null}
            />
          );
        })}
      </div>
    </div>
  ));
}

/** A word fixed in one line: the offer to fix it in the rest of the meeting, then to teach it to dictation and meetings. */
interface Offer {
  id: number;
  find: string;
  replace: string;
  places: number;
  stage: "fix" | "term" | "added";
  /** Lines the fix changed. */
  changed?: number;
}

function FixOffer({ offer, onFix, onAddTerm, onDismiss }: { offer: Offer; onFix: () => void; onAddTerm: () => void; onDismiss: () => void }) {
  const one = offer.places === 1;
  return (
    <div role="status" className="mb-1.5 flex flex-wrap items-center gap-x-3 text-[12.5px] text-muted-foreground">
      {offer.stage === "fix" ? (
        <>
          <span>
            “<bdi>{offer.find}</bdi>” is in {offer.places.toLocaleString()} other {one ? "place" : "places"}.
          </span>
          <Button variant="link" className="text-[12.5px]" onClick={onFix}>
            <span>
              Change {one ? "it" : "them"} to “<bdi>{offer.replace}</bdi>”
            </span>
          </Button>
        </>
      ) : offer.stage === "term" ? (
        <>
          <span>
            Changed in {(offer.changed ?? 0).toLocaleString()} {offer.changed === 1 ? "line" : "lines"}.
          </span>
          <Button variant="link" className="text-[12.5px]" title="Skryb will spell it this way from now on" onClick={onAddTerm}>
            <span>
              Always write “<bdi>{offer.find}</bdi>” as “<bdi>{offer.replace}</bdi>”
            </span>
          </Button>
        </>
      ) : (
        <span>
          Skryb will write “<bdi>{offer.find}</bdi>” as “<bdi>{offer.replace}</bdi>” from now on. You can change that in the Dictionary.
        </span>
      )}
      <button type="button" aria-label="Dismiss" title="Dismiss" onClick={onDismiss} className="grid size-5 place-items-center rounded hover:bg-accent hover:text-foreground">
        <X className="size-3.5" />
      </button>
    </div>
  );
}

const EDITING_KEYS = "Enter to save, Ctrl+Enter to save and go to the next line, Ctrl+Space to hear it again, Esc to cancel";
// Scrolling the playing line back into view takes about this long; scrolling within it is not the reader's.
const OWN_SCROLL_MS = 700;

/**
 * A saved meeting: its transcript as the surface for playing and correcting it, and the player docked under it.
 * A click plays from a line, Shift-click selects up to another, and Enter, F2, a double-click or the pencil opens a
 * line as a text box. Every change is sent as it is made; the core answers with the whole transcript.
 */
export function SavedTranscript({
  transcript,
  meetingId,
  onNameClick,
  empty,
  startAtEnd = false,
}: {
  transcript: MeetingTranscript;
  meetingId: string;
  onNameClick: (key: string) => void;
  empty: ReactNode;
  /** Opens on the last line: the meeting just saved was being read there. */
  startAtEnd?: boolean;
}) {
  const client = useQueryClient();
  const { dispatchDictionary, flushDictionary } = useStore();
  const lines = useMemo(() => inOrder(transcript.entries), [transcript.entries]);
  const { showEnglish, translating } = useEnglish(meetingId, transcript.entries);
  const [picked, setPicked] = useState<{ anchor: number; to: number } | null>(null);
  const selection = useMemo(() => (picked ? spanOf(lines, picked.anchor, picked.to) : null), [lines, picked]);
  const player = useMeetingPlayer();
  if (!player) throw new Error("A saved transcript needs a <MeetingPlayer> around its page.");
  const { select } = player;
  useEffect(() => select(selection), [select, selection]);
  const [editing, setEditing] = useState<Editing | null>(null);
  // The box open now, known at once: closing it twice (Enter, then the blur that follows) saves once.
  const open = useRef<number | null>(null);
  const [offer, setOffer] = useState<Offer | null>(null);
  const [menu, setMenu] = useState<{ id: number; x: number; y: number; speakers: boolean } | null>(null);
  const closeMenu = useCallback(() => setMenu(null), []);
  const [problem, setProblem] = useState("");
  const [away, setAway] = useState<"up" | "down" | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const ownScrollUntil = useRef(0);
  const path = `/api/meetings/${encodeURIComponent(meetingId)}`;
  const rowOf = (id: number | null) => (id === null ? null : (box.current?.querySelector<HTMLElement>(`[data-line="${id}"]`) ?? null));

  const send = async (request: Promise<TranscriptView>): Promise<TranscriptView | undefined> => {
    setProblem("");
    try {
      const view = await request;
      applyView(client, meetingId, view);
      return view;
    } catch (error) {
      setProblem(errorText(error));
      return undefined;
    }
  };
  const change = (to: string, body?: unknown) => {
    setOffer(null);
    return send(api.post<TranscriptView>(path + to, body));
  };

  const edit = (id: number, how: { caret?: [number, number]; text?: string; play?: boolean } = {}) => {
    if (!lines.some((line) => line.id === id)) return;
    open.current = id;
    setEditing({ id, caret: how.caret, text: how.text });
    setAway(null);
    if (how.play) player.playLine(id, true);
    else player.cue(id);
  };
  const saveText = async (line: MeetingEntry, text: string) => {
    const view = await send(api.post<TranscriptView>(`${path}/lines/${line.id}/text`, { text }));
    if (!view) {
      // What was typed is not lost with the save: its box opens again.
      if (open.current === null) edit(line.id, { text });
      return;
    }
    const run = changedRun(line.text, text);
    const places = run ? placesToFix(view.entries, run.find, run.replace) : 0;
    // An offer made under another line waits there while the lines after it are corrected.
    setOffer((last) => (run && places ? { id: line.id, ...run, places, stage: "fix" } : last?.id === line.id ? null : last));
  };
  const close = async (id: number, typed: string | null, next = false) => {
    if (open.current !== id) return;
    open.current = null;
    setEditing(null);
    const line = lines.find((entry) => entry.id === id);
    const after = next ? neighbour(lines, id, 1) : null;
    const text = typed?.replace(/\s*\n\s*/g, " ").trim();
    const changed = line && text !== undefined && text !== line.text;
    const saved = !changed ? undefined : text ? saveText(line, text) : send(api.del<TranscriptView>(`${path}/lines/${id}`));
    // ponytail: a line deleted regroups the turns, which would remount a box opened meanwhile, so the next opens after it.
    if (changed && !text) await saved;
    if (after) edit(after.id, { play: true });
  };
  const fixEverywhere = async () => {
    if (!offer) return;
    const view = await send(api.post<TranscriptView>(`${path}/replace`, { find: offer.find, replace: offer.replace }));
    if (view) setOffer({ ...offer, stage: "term", changed: view.changed ?? 0 });
  };
  /** People and terms saves through the dictionary, whole; anything of its own still waiting goes first. */
  const addTerm = async () => {
    if (!offer) return;
    setProblem("");
    try {
      await flushDictionary();
      const fresh = await api.get<Dictionary>("/api/dictionary");
      const written = offer.replace.toLowerCase();
      // A fix of capitals alone is an entry with nothing heard in its place.
      const people =
        offer.find.toLowerCase() !== written
          ? applyAcceptedSuggestion(fresh.people, { heard: offer.find, written: offer.replace, times: 1 })
          : fresh.people.some((term) => term.written.toLowerCase() === written)
            ? fresh.people
            : [...fresh.people, { written: offer.replace, note: "", heard_as: [], phonetic: false }];
      const at = people.findIndex((term) => term.written.toLowerCase() === written);
      const refused = termProblem(people, people[at]!, at);
      if (refused) throw new Error(refused);
      const next = { ...fresh, people };
      await api.put("/api/dictionary", next);
      dispatchDictionary({ type: "loaded", value: next });
      client.setQueryData(["dictionary"], next);
      setOffer({ ...offer, stage: "added" });
    } catch (error) {
      setProblem(errorText(error));
    }
  };

  const play = (id: number) => {
    setPicked(null);
    setAway(null);
    player.playLine(id);
  };
  const step = (by: number) => {
    setAway(null);
    player.step(by);
  };
  const undo = () => void (transcript.undoable && change("/undo"));

  // -- the transcript's own clicks, on whichever line they land ------------------------------
  const lineOf = (target: EventTarget): number | null => {
    const row = (target as HTMLElement).closest<HTMLElement>("[data-line]");
    return row ? Number(row.dataset.line) : null;
  };
  const onClick = (event: MouseEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement;
    const id = lineOf(target);
    if (id === null) return;
    const action = target.closest<HTMLElement>("[data-action]")?.dataset.action;
    if (action === "edit") return edit(id);
    if (action === "revert") return void change(`/lines/${id}/revert`);
    if (target.closest("button, textarea")) return;
    if (event.shiftKey) {
      // Shift held the focus where it was, so a box still open is closed, and saved, by hand.
      if (open.current !== null) (document.activeElement as HTMLElement | null)?.blur();
      return setPicked({ anchor: picked?.anchor ?? player.lineId ?? id, to: id });
    }
    // A click that ends a text selection, or the second click of a double-click, doesn't play.
    if (event.detail <= 1 && window.getSelection()?.isCollapsed !== false) play(id);
  };
  const onDoubleClick = (event: MouseEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement;
    const id = lineOf(target);
    if (id === null || target.closest("button, textarea")) return;
    // The word the double-click selected stays selected in the box, without the space after it.
    const range = window.getSelection()?.rangeCount ? window.getSelection()!.getRangeAt(0) : null;
    const words = rowOf(id)?.querySelector(":scope > p")?.firstChild;
    const inText = range && words && range.startContainer === words && range.endContainer === words;
    const selected = inText ? range.toString() : "";
    edit(id, { caret: inText ? [range.startOffset, range.startOffset + selected.trimEnd().length] : undefined });
  };
  const onContextMenu = (event: MouseEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement;
    if (target.closest("textarea")) return;
    // The Menu key and Shift+F10 open it with no pointer: then it is the playing line's, under that line.
    const byKeyboard = event.button !== 2 && !(event.nativeEvent as PointerEvent).pointerType;
    const row = byKeyboard ? (rowOf(player.lineId) ?? target.closest<HTMLElement>("[data-line]")) : target.closest<HTMLElement>("[data-line]");
    if (!row) return;
    event.preventDefault();
    const place = row.getBoundingClientRect();
    setMenu({ id: Number(row.dataset.line), speakers: false, x: byKeyboard ? place.left + 12 : event.clientX, y: byKeyboard ? place.bottom : event.clientY });
  };

  // -- keys, anywhere on the page but in a text box, a menu or a dialog -----------------------
  const keys = useRef<(event: KeyboardEvent) => void>(() => undefined);
  // Whether the focus is where a click left it. Tab makes it the keyboard's, and a control it reaches keeps its own keys.
  const clicked = useRef(false);
  keys.current = (event) => {
    const target = event.target;
    if (event.key === "Tab") clicked.current = false;
    if (!(target instanceof Element) || event.defaultPrevented || target.closest('input, textarea, select, [contenteditable], [role="menu"], [role="dialog"], [role="listbox"]')) return;
    // A button that was clicked still has the focus, and Space is play again rather than that button a second time.
    const control = target.closest<HTMLElement>('button, a, [role="combobox"]');
    const command = event.ctrlKey || event.metaKey;
    if (command && !event.shiftKey && !event.altKey && event.key.toLowerCase() === "z") undo();
    else if (command || event.altKey || (control && !clicked.current)) return;
    else if (event.key === " ") player.toggle();
    else if (event.key === "ArrowLeft") player.skip(-5);
    else if (event.key === "ArrowRight") player.skip(5);
    else if (event.key === "ArrowUp") step(-1);
    else if (event.key === "ArrowDown") step(1);
    else if (event.key === "[") player.stepRate(-1);
    else if (event.key === "]") player.stepRate(1);
    else if ((event.key === "Enter" || event.key === "F2") && player.lineId !== null) edit(player.lineId);
    else if (event.key === "Escape" && picked) setPicked(null);
    else return;
    event.preventDefault();
    control?.blur();
  };
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => keys.current(event);
    const onPointer = () => void (clicked.current = true);
    window.addEventListener("keydown", onKey);
    window.addEventListener("pointerdown", onPointer, true);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("pointerdown", onPointer, true);
    };
  }, []);

  // -- following the playing line ------------------------------------------------------------
  useLayoutEffect(() => {
    if (startAtEnd) box.current?.scrollTo({ top: box.current.scrollHeight, behavior: "instant" });
  }, [startAtEnd]);
  const playingId = player.lineId;
  useEffect(() => {
    const row = box.current?.querySelector(`[data-line="${playingId}"]`);
    if (!row || !box.current) return;
    const view = box.current.getBoundingClientRect();
    const place = row.getBoundingClientRect();
    // Playback that arrives where the reader has scrolled to is followed again.
    if (away) return void (place.bottom > view.top && place.top < view.bottom && setAway(null));
    ownScrollUntil.current = performance.now() + OWN_SCROLL_MS;
    // A jump across the meeting lands at once; gliding there would outlast the time this scroll is known as its own.
    const far = place.bottom < view.top - view.height || place.top > view.bottom + view.height;
    row.scrollIntoView({ block: "nearest", behavior: far ? "instant" : "auto" });
  }, [playingId, away, editing]);
  // Scrolled away by hand, the transcript stops following until the playing line is back in view.
  const onScroll = () => {
    const row = rowOf(player.lineId);
    if (!row || !box.current || performance.now() < ownScrollUntil.current) return;
    const view = box.current.getBoundingClientRect();
    const place = row.getBoundingClientRect();
    setAway(place.bottom < view.top ? "up" : place.top > view.bottom ? "down" : null);
  };

  const editor = useRef<Editor>({ close: () => undefined, replay: () => undefined });
  editor.current.close = (id, text, next) => void close(id, text, next);
  editor.current.replay = (id) => player.playLine(id, true);

  const menuLine = menu ? lines.find((line) => line.id === menu.id) : undefined;
  const items: MenuItem[] = !menu || !menuLine
    ? []
    : menu.speakers
      ? [
          ...talkShares(transcript.entries, transcript.names)
            .filter(({ key }) => key !== menuLine.key)
            .map(({ key }) => ({ label: labelOf(key, transcript.names), swatch: colourOf(key), onSelect: () => void change(`/lines/${menu.id}/speaker`, { key }) })),
          { label: "New speaker", icon: Plus, onSelect: () => void change(`/lines/${menu.id}/speaker`, { key: "new" }) },
        ]
      : [
          { label: "Edit", icon: PencilLine, shortcut: "Enter", onSelect: () => edit(menu.id) },
          { label: "Play from here", icon: Play, onSelect: () => play(menu.id) },
          { label: "Change speaker…", icon: UsersRound, onSelect: () => setMenu({ ...menu, speakers: true }) },
          ...(lines[0]?.id === menu.id ? [] : [{ label: "Join with line above", icon: ArrowUpToLine, onSelect: () => void change(`/lines/${menu.id}/join`) }]),
          ...(menuLine.edited ? [{ label: "Put back what Skryb heard", icon: Undo2, onSelect: () => void change(`/lines/${menu.id}/revert`) }] : []),
          { label: "Delete", icon: Trash2, danger: true, onSelect: () => (setOffer(null), void send(api.del<TranscriptView>(`${path}/lines/${menu.id}`))) },
        ];

  return (
    <>
      <Card className="relative flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
        <div className="relative flex min-h-0 flex-1 flex-col">
          {/* With each turn's own padding, the first line starts 16 px in, level with the side cards' headings. */}
          <div
            ref={box}
            onScroll={onScroll}
            onClick={onClick}
            onDoubleClick={onDoubleClick}
            onContextMenu={onContextMenu}
            // Shift-click selects lines, not the text between two clicks.
            onMouseDown={(event) => event.shiftKey && lineOf(event.target) !== null && !(event.target as HTMLElement).closest("textarea") && event.preventDefault()}
            // The scrollbar's room is kept when a short meeting has none, so the player's strip always ends where the lines do.
            className="min-h-0 flex-1 overflow-y-auto px-4 py-1.5 [scrollbar-gutter:stable] motion-safe:scroll-smooth"
          >
            {lines.length ? (
              <Turns
                lines={lines}
                names={transcript.names}
                showEnglish={showEnglish}
                translating={translating}
                onNameClick={onNameClick}
                marks={{
                  playing: player.lineId,
                  selection,
                  editing,
                  editor: editor.current,
                  under: offer ? { id: offer.id, node: <FixOffer offer={offer} onFix={() => void fixEverywhere()} onAddTerm={() => void addTerm()} onDismiss={() => setOffer(null)} /> } : null,
                }}
              />
            ) : (
              <div className="grid h-full place-items-center py-16 text-center text-[13px] text-muted-foreground">{empty}</div>
            )}
          </div>
          {/* A jump to a match or a moment is the reader's own scroll: the playing line is let go of until it is back in view. */}
          <TranscriptTools
            box={box}
            entries={transcript.entries}
            meetingId={meetingId}
            onJump={() => {
              ownScrollUntil.current = 0;
              onScroll();
            }}
          />
          {away ? (
            <Button size="sm" onClick={() => setAway(null)} className="enter-pop absolute bottom-4 left-1/2 -translate-x-1/2 rounded-full shadow-lg">
              {away === "up" ? <ArrowUp /> : <ArrowDown />}
              Back to playing line
            </Button>
          ) : null}
        </div>
        {problem ? (
          <div className="border-t px-4 py-2">
            <InlineError>{problem}</InlineError>
          </div>
        ) : null}
        {lines.length ? (
          <PlayerBar
            player={player}
            lines={lines}
            names={transcript.names}
            selection={selection}
            onClearSelection={() => setPicked(null)}
            undoable={transcript.undoable ?? 0}
            onUndo={undo}
            note={editing ? EDITING_KEYS : null}
          />
        ) : null}
      </Card>
      {/* Outside the card: Glass blurs what is behind a card, which would pin the menu to the card and clip it. */}
      {menu && menuLine ? (
        <ContextMenu
          key={String(menu.speakers)}
          x={menu.x}
          y={menu.y}
          label={menu.speakers ? "Change speaker" : "Line"}
          items={items}
          onClose={closeMenu}
        />
      ) : null}
    </>
  );
}
