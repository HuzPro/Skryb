import { ChevronDown, ChevronUp, Search, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore, type KeyboardEvent as ReactKeyboardEvent, type RefObject } from "react";
import { useLocation } from "react-router";
import { clipFrom, findMatches, firstMatchFrom, lineAt, occurrences, placeInLine, sameMatch, stepMatch, type FindMatch } from "../lib/search";
import type { MeetingEntry } from "../lib/types";
import { Button } from "./ui/button";

/** What the meeting page's own player offers; `position` is seconds into the meeting, null while nothing plays. */
export interface Playback {
  playing: string | null;
  toggle: (key: string, start: number, end: number) => void;
  position: () => number | null;
}

/** What the cards beside the transcript may ask of it: the notes play and show a moment through this. */
export interface OpenTranscript {
  playing: string | null;
  position: () => number | null;
  /** Scrolls to the line being said then and marks it; with `play`, plays on from that moment, or stops if it already is. */
  showMoment: (seconds: number, play: boolean) => void;
}

/** Where a link into a meeting lands: on a line, or on the line being said at a moment. */
export interface Landing {
  line?: number | null;
  moment?: number | null;
  /** A note to show in the notes pane: its stamp and its words. */
  note?: { start: number | null; snippet: string };
}

/** What the player calls the stretch played from a note's stamp. */
export function momentKey(seconds: number): string {
  return `moment-${Math.floor(seconds)}`;
}

// One transcript is on screen at a time; the cards beside it are not its children, so they find it here.
let open: OpenTranscript | null = null;
const watchers = new Set<() => void>();

function publish(next: OpenTranscript | null): void {
  open = next;
  for (const watcher of watchers) watcher();
}

function watch(watcher: () => void): () => void {
  watchers.add(watcher);
  return () => watchers.delete(watcher);
}

/** The transcript on screen, for the cards beside it; null while there is none. */
export function useOpenTranscript(): OpenTranscript | null {
  return useSyncExternalStore(watch, () => open);
}

const LANDED_MS = 2400;
const FIND = "find";
const FIND_CURRENT = "find-current";
// A match this close to the pane's top would sit under the find bar.
const CLEAR_OF_BAR = 56;
const highlights = typeof CSS !== "undefined" && "highlights" in CSS ? CSS.highlights : null;

function centre(scroller: HTMLElement, target: DOMRect, behavior: ScrollBehavior): void {
  const frame = scroller.getBoundingClientRect();
  scroller.scrollTo({ top: scroller.scrollTop + target.top - frame.top - (scroller.clientHeight - target.height) / 2, behavior });
}

/** Every stretch of text under `line` that holds `needle`, in reading order; a word's gloss is not what was said, so it is passed over. */
function rangesIn(line: HTMLElement, needle: string): Range[] {
  const ranges: Range[] = [];
  const walker = document.createTreeWalker(line, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (node.parentElement?.closest("[data-find-skip]")) continue;
    for (const [start, end] of occurrences(node.nodeValue ?? "", needle)) {
      const range = new Range();
      range.setStart(node, start);
      range.setEnd(node, end);
      ranges.push(range);
    }
  }
  return ranges;
}

/**
 * Lives inside the transcript's card. Ctrl+F opens a find bar over it; a link from a search result lands on
 * its line; and the notes beside it show and play a moment through `useOpenTranscript`. It reads the lines
 * drawn on the page by their `data-line`, so how a line is drawn is none of its business.
 */
export function TranscriptTools({ box, entries, meetingId, playback }: { box: RefObject<HTMLDivElement | null>; entries: MeetingEntry[]; meetingId?: string; playback: Playback }) {
  const latest = useRef({ entries, playback });
  latest.current = { entries, playback };
  const landedLine = useRef<{ line: HTMLElement; timer: ReturnType<typeof setTimeout> } | null>(null);

  /** Scrolls line `id` to the middle of the pane and marks it for a moment; false when the page has no such line. */
  const show = useCallback(
    (id: number, behavior: ScrollBehavior): boolean => {
      const scroller = box.current;
      const line = scroller?.querySelector<HTMLElement>(`[data-line="${id}"]`);
      if (!scroller || !line) return false;
      centre(scroller, line.getBoundingClientRect(), behavior);
      if (landedLine.current) {
        clearTimeout(landedLine.current.timer);
        landedLine.current.line.removeAttribute("data-landed");
      }
      // Read between taking the mark off and putting it back, so a line marked twice fades twice.
      void line.offsetWidth;
      line.setAttribute("data-landed", "");
      landedLine.current = { line, timer: setTimeout(() => line.removeAttribute("data-landed"), LANDED_MS) };
      return true;
    },
    [box],
  );
  useEffect(() => () => clearTimeout(landedLine.current?.timer), []);

  useEffect(() => {
    if (!meetingId) return publish(null);
    publish({
      playing: playback.playing,
      position: () => latest.current.playback.position(),
      showMoment: (seconds, play) => {
        const now = latest.current;
        const line = lineAt(now.entries, seconds);
        if (line) show(line.id, "smooth");
        const clip = play ? clipFrom(now.entries, seconds) : null;
        if (clip) now.playback.toggle(momentKey(seconds), clip.start, clip.end);
      },
    });
  }, [meetingId, playback.playing, show]);
  useEffect(() => () => publish(null), []);

  // A link from a search result: land once per visit, as soon as its line is on the page.
  const location = useLocation();
  const landed = useRef("");
  useEffect(() => {
    const landing = location.state as Landing | null;
    if (!landing || landed.current === location.key || !entries.length) return;
    const id = landing.line ?? (landing.moment == null ? null : lineAt(entries, landing.moment)?.id);
    if (id == null) return;
    // After the pane has put itself at the newest line, which a live meeting does as it opens.
    const timer = setTimeout(() => {
      if (show(id, "instant")) landed.current = location.key;
    }, 0);
    return () => clearTimeout(timer);
  }, [location, entries, show]);

  // -- find in this meeting --------------------------------------------------------------
  const [finding, setFinding] = useState(false);
  const [query, setQuery] = useState("");
  const [current, setCurrent] = useState(-1);
  // Goes up each time the reader asks for a match, so the pane scrolls to it; lines arriving meanwhile don't move it.
  const [asked, setAsked] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  const opener = useRef<Element | null>(null);
  const needle = finding ? query.trim() : "";
  const matches = useMemo(() => findMatches(entries, needle), [entries, needle]);
  const was = useRef<{ needle: string; matches: FindMatch[]; current: number }>({ needle: "", matches: [], current: -1 });

  useEffect(() => {
    const before = was.current;
    const fresh = before.needle !== needle;
    const next = fresh ? firstMatchFrom(matches, latest.current.entries, topLine(box.current)) : sameMatch(matches, before.matches[before.current], before.current);
    was.current = { needle, matches, current: next };
    setCurrent(next);
    if (fresh) setAsked((count) => count + 1);
  }, [matches, needle, box]);

  const go = (by: 1 | -1) => {
    const next = stepMatch(current, matches.length, by);
    was.current.current = next;
    setCurrent(next);
    setAsked((count) => count + 1);
  };

  const revealed = useRef(0);
  useEffect(() => {
    const scroller = box.current;
    if (!scroller || !needle) return;
    let marked: HTMLElement | null = null;
    const paint = () => {
      const target = matches[current];
      const place = placeInLine(matches, current);
      const others = highlights ? new Highlight() : null;
      let range: Range | null = null;
      let line: HTMLElement | null = null;
      for (const element of scroller.querySelectorAll<HTMLElement>("[data-line]")) {
        const ranges = rangesIn(element, needle);
        if (target && element.dataset.line === String(target.id)) {
          line = element;
          range = ranges[place] ?? null;
        }
        for (const found of ranges) if (found !== range) others?.add(found);
      }
      if (others) highlights?.set(FIND, others);
      if (range) highlights?.set(FIND_CURRENT, new Highlight(range));
      else highlights?.delete(FIND_CURRENT);
      // A match in English that isn't on the page, or with no way to paint it: the line itself is marked.
      const outlined = range && highlights ? null : line;
      if (marked !== outlined) marked?.removeAttribute("data-find-line");
      outlined?.setAttribute("data-find-line", "");
      marked = outlined;
      if (revealed.current === asked || !line) return;
      revealed.current = asked;
      const spot = (range ?? line).getBoundingClientRect();
      const frame = scroller.getBoundingClientRect();
      if (spot.top < frame.top + CLEAR_OF_BAR || spot.bottom > frame.bottom - 24) centre(scroller, spot, "instant");
    };
    paint();
    // Lines arrive, and their English after them: what is drawn changes under the highlights.
    let frame = 0;
    const observer = new MutationObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(paint);
    });
    observer.observe(scroller, { childList: true, subtree: true, characterData: true });
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
      highlights?.delete(FIND);
      highlights?.delete(FIND_CURRENT);
      marked?.removeAttribute("data-find-line");
    };
  }, [box, needle, matches, current, asked]);

  useEffect(() => {
    if (!meetingId) return;
    const keys = (event: KeyboardEvent) => {
      if (!(event.ctrlKey || event.metaKey) || event.altKey || event.shiftKey || event.key.toLowerCase() !== "f") return;
      event.preventDefault();
      if (document.activeElement !== input.current) opener.current = document.activeElement;
      setFinding(true);
      // Already open: back to the box with its words selected, as a browser does.
      input.current?.focus();
      input.current?.select();
    };
    window.addEventListener("keydown", keys);
    return () => window.removeEventListener("keydown", keys);
  }, [meetingId]);
  useEffect(() => {
    if (!finding) return;
    input.current?.focus();
    input.current?.select();
  }, [finding]);

  const close = () => {
    setFinding(false);
    const back = opener.current;
    opener.current = null;
    if (back instanceof HTMLElement && back.isConnected) back.focus();
  };
  const keys = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") close();
    else if (event.key === "Enter" && event.target === input.current) go(event.shiftKey ? -1 : 1);
    else return;
    event.preventDefault();
  };

  if (!finding || !meetingId) return null;
  const count = matches.length ? `${current + 1} of ${matches.length.toLocaleString()}` : needle ? "No matches" : "";
  return (
    <div
      role="search"
      aria-label="Find in this meeting"
      onKeyDown={keys}
      className="surface enter-pop absolute top-2 right-4 z-10 flex items-center gap-0.5 rounded-lg border border-edge bg-popover py-1 pr-1 pl-2.5 shadow-lg focus-within:border-ring"
    >
      <Search className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
      <input
        ref={input}
        aria-label="Find in this meeting"
        placeholder="Find in this meeting"
        spellCheck={false}
        value={query}
        onChange={(event) => setQuery(event.target.value)}
        className="ml-1.5 h-7 w-48 min-w-0 bg-transparent text-[13px] outline-none placeholder:text-muted-foreground"
      />
      <span aria-live="polite" className="mr-1 min-w-[76px] text-right text-[12px] whitespace-nowrap text-muted-foreground tabular-nums">
        {count}
      </span>
      <Button variant="ghost" size="icon" aria-label="Previous match" title="Previous match (Shift+Enter)" disabled={!matches.length} onClick={() => go(-1)}>
        <ChevronUp />
      </Button>
      <Button variant="ghost" size="icon" aria-label="Next match" title="Next match (Enter)" disabled={!matches.length} onClick={() => go(1)}>
        <ChevronDown />
      </Button>
      <Button variant="ghost" size="icon" aria-label="Close find" title="Close (Esc)" onClick={close}>
        <X />
      </Button>
    </div>
  );
}

/** The first line with any of itself in view, by its id; null with no lines drawn. */
function topLine(scroller: HTMLElement | null): number | null {
  if (!scroller) return null;
  const top = scroller.getBoundingClientRect().top;
  for (const line of scroller.querySelectorAll<HTMLElement>("[data-line]")) {
    if (line.getBoundingClientRect().bottom > top + 4) return Number(line.dataset.line);
  }
  return null;
}
