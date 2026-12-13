import { useQueryClient } from "@tanstack/react-query";
import { FastForward, Pause, Play, Rewind, Undo2, X } from "lucide-react";
import { createContext, memo, useContext, useEffect, useMemo, useRef, useState, type PointerEvent, type ReactNode } from "react";
import { Button } from "../components/ui/button";
import { Select } from "../components/ui/select";
import { Switch } from "../components/ui/switch";
import { api } from "../lib/api";
import { colourOf, inOrder, labelOf } from "../lib/meetings";
import { useServerEvent } from "../lib/sse";
import { LEAD_SECONDS, lineAt, neighbour, nextRate, RATES, stripSegments, type Segment, type Span } from "../lib/transcript";
import type { AppInfo, MeetingEntry } from "../lib/types";
import { cn } from "../lib/utils";
import { formatDuration } from "./history";

const SKIP_SECONDS = 5;
const NO_RECORDING = "This meeting has no recording, so it can't be played. Its text can still be edited.";
const NOT_PLAYABLE = "This meeting's recording could not be played.";

function remembered(key: string): unknown {
  try {
    return JSON.parse(localStorage.getItem(`skryb.meeting.${key}`) ?? "null");
  } catch {
    return null;
  }
}

function remember(key: string, value: unknown): void {
  try {
    localStorage.setItem(`skryb.meeting.${key}`, JSON.stringify(value));
  } catch {
    // Without storage the choice lasts until the window closes.
  }
}

/** Where playback stops by itself, and which lines the playhead can be said to be on meanwhile. */
interface Scope {
  stopAt: number | null;
  from: number;
  to: number;
  /** One line played alone is the playing line throughout, lead-in and tail included. */
  only: number | null;
  /** It ran to its stop: the next Play moves on rather than resuming. */
  ended: boolean;
}

/** On to the end of the meeting, from a line that starts at `from` when it was started on one. */
function toTheEnd(from = -Infinity): Scope {
  return { stopAt: null, from, to: Infinity, only: null, ended: false };
}

function lineAlone(line: MeetingEntry): Scope {
  return { stopAt: line.end + LEAD_SECONDS, from: line.start, to: line.start, only: line.id, ended: false };
}

export interface Player {
  playing: boolean;
  /** The line the playhead is on, playing or paused; null until something has been played. */
  lineId: number | null;
  /** Seconds in the meeting: the recording's length, or the last line's end until that is known. */
  duration: number;
  /** Why it can't be played; "" when it can. */
  problem: string;
  rate: number;
  lineByLine: boolean;
  toggle: () => void;
  /** Plays from a line: that line alone when `alone` (Line by line, by default), else on to the end of the selection it is in or of the meeting. */
  playLine: (id: number, alone?: boolean) => void;
  playSelection: () => void;
  /** Puts the playhead on a line about to be edited: playback already on it stops at its end, any other stops now. */
  cue: (id: number) => void;
  /** The line after (1) or before (-1) the playing one. */
  step: (by: number) => void;
  seek: (time: number) => void;
  skip: (seconds: number) => void;
  /** The second of the meeting the playhead is on, read when asked; nothing renders with it. */
  position: () => number;
  /** Plays from a second of the meeting, also before anything has played. */
  playFrom: (seconds: number) => void;
  /** The lines chosen to play together, or none. Chosen around the playhead, their end is where playback now stops; cleared, it runs on. */
  select: (span: Span | null) => void;
  setRate: (rate: number) => void;
  stepRate: (by: number) => void;
  setLineByLine: (on: boolean) => void;
  /** Calls `paint` with the playhead's time on every frame while playing and after every jump; returns how to stop. */
  onTime: (paint: (time: number) => void) => () => void;
}

/**
 * One <audio> for the meeting, streamed in ranges so a seek is instant. Everything played is a playhead and an optional
 * stop: a line, a selection, or on to the end. The time never goes through React state; `onTime` painters write it to the page.
 */
function usePlayer(meetingId: string | null, lines: MeetingEntry[]): Player {
  const client = useQueryClient();
  const audio = useRef<HTMLAudioElement | null>(null);
  const painters = useRef(new Set<(time: number) => void>());
  const scope = useRef<Scope>(toTheEnd());
  const chosen = useRef<Span | null>(null);
  const [playing, setPlaying] = useState(false);
  const [lineId, setLineId] = useState<number | null>(null);
  const [length, setLength] = useState(0);
  const [problem, setProblem] = useState("");
  const [rate, setRateState] = useState(() => {
    const saved = remembered("speed");
    return typeof saved === "number" && RATES.includes(saved) ? saved : 1;
  });
  const [lineByLine, setLineByLineState] = useState(() => remembered("line-by-line") === true);
  const duration = useMemo(() => Math.max(length, ...lines.map((line) => line.end), 0), [length, lines]);
  // What the controls below read when they are used: they are made once, and outlive the render that made them.
  const now = useRef({ lines, lineByLine, lineId, rate, duration });
  now.current = { lines, lineByLine, lineId, rate, duration };

  const controls = useMemo(() => {
    const show = (id: number | null) => {
      if (id === now.current.lineId) return;
      now.current.lineId = id;
      setLineId(id);
    };
    const paint = () => {
      const element = audio.current;
      if (!element) return;
      const time = element.currentTime;
      for (const painter of painters.current) painter(time);
      const { lines: all } = now.current;
      const { only, from, to } = scope.current;
      show(only ?? all[lineAt(all, Math.min(Math.max(time + LEAD_SECONDS, from), to))]?.id ?? null);
    };
    const tick = () => {
      const element = audio.current;
      const stop = scope.current.stopAt;
      if (element && !element.paused && stop !== null && element.currentTime >= stop) {
        scope.current.ended = true;
        element.pause();
      }
      paint();
    };
    /** Where playback from `time` stops: the end of the line there with Line by line on, else of the selection it is in. */
    const rescope = (time: number) => {
      const { lines: all, lineByLine: byLine } = now.current;
      const span = chosen.current;
      const line = all[lineAt(all, time + LEAD_SECONDS)];
      if (byLine && line) scope.current = lineAlone(line);
      else if (span && time + LEAD_SECONDS >= span.start && time < span.end) scope.current = { stopAt: span.end + LEAD_SECONDS, from: span.start, to: span.lastStart, only: null, ended: false };
      else scope.current = toTheEnd();
    };
    const start = (time?: number) => {
      const element = audio.current;
      // Dictation's microphone would record the playback.
      if (!element || client.getQueryData<AppInfo>(["app"])?.state === "recording") return;
      if (time !== undefined) element.currentTime = Math.max(0, time);
      // A recording that can't be played says so through its error event.
      void element.play().catch(() => undefined);
    };
    const playLine = (id: number, alone = now.current.lineByLine) => {
      const span = chosen.current;
      const line = now.current.lines.find((entry) => entry.id === id);
      if (!line) return;
      if (alone) scope.current = lineAlone(line);
      else if (span && line.start >= span.start && line.start <= span.lastStart) scope.current = { stopAt: span.end + LEAD_SECONDS, from: line.start, to: span.lastStart, only: null, ended: false };
      else scope.current = toTheEnd(line.start);
      show(id);
      start(line.start - LEAD_SECONDS);
    };
    const playSelection = () => {
      const span = chosen.current;
      if (!span) return;
      scope.current = { stopAt: span.end + LEAD_SECONDS, from: span.start, to: span.lastStart, only: null, ended: false };
      start(span.start - LEAD_SECONDS);
    };
    const step = (by: number) => {
      const next = neighbour(now.current.lines, now.current.lineId, by);
      if (next) playLine(next.id);
    };
    const seek = (time: number) => {
      const element = audio.current;
      if (!element) return;
      const to = Math.min(Math.max(0, time), now.current.duration);
      element.currentTime = to;
      rescope(to);
      paint();
    };
    const setRate = (next: number) => {
      if (audio.current) {
        audio.current.defaultPlaybackRate = next;
        audio.current.playbackRate = next;
      }
      remember("speed", next);
      setRateState(next);
    };
    return {
      paint,
      tick,
      rescope,
      playLine,
      playSelection,
      step,
      seek,
      setRate,
      toggle: () => {
        const element = audio.current;
        if (!element) return;
        if (!element.paused) return element.pause();
        const { lineByLine: byLine, lineId: at } = now.current;
        if (byLine && (scope.current.ended || at === null)) return step(1);
        if (chosen.current && scope.current.ended) return playSelection();
        if (scope.current.ended || element.ended) rescope(element.ended ? 0 : element.currentTime);
        start(element.ended ? 0 : undefined);
      },
      cue: (id: number) => {
        const element = audio.current;
        const line = now.current.lines.find((entry) => entry.id === id);
        if (!element || !line) return;
        const onIt = !element.paused && element.currentTime + LEAD_SECONDS >= line.start && element.currentTime < line.end;
        scope.current = lineAlone(line);
        if (!onIt) {
          element.pause();
          element.currentTime = Math.max(0, line.start - LEAD_SECONDS);
        }
        paint();
      },
      skip: (seconds: number) => audio.current && seek(audio.current.currentTime + seconds),
      position: () => audio.current?.currentTime ?? 0,
      playFrom: (seconds: number) => {
        const from = Math.min(Math.max(0, seconds), now.current.duration);
        rescope(from);
        start(from);
      },
      select: (span: Span | null) => {
        const moved = span?.start !== chosen.current?.start || span?.end !== chosen.current?.end;
        chosen.current = span;
        if (moved && audio.current && scope.current.only === null) rescope(audio.current.currentTime);
      },
      stepRate: (by: number) => setRate(nextRate(now.current.rate, by)),
      setLineByLine: (on: boolean) => {
        now.current.lineByLine = on;
        remember("line-by-line", on);
        setLineByLineState(on);
        if (audio.current) rescope(audio.current.currentTime);
      },
      onTime: (painter: (time: number) => void) => {
        painters.current.add(painter);
        painter(audio.current?.currentTime ?? 0);
        return () => void painters.current.delete(painter);
      },
    };
  }, [client]);

  // One element per meeting; leaving the page or the meeting stops it and lets go of the recording.
  useEffect(() => {
    if (!meetingId) return;
    const path = `/api/meetings/${encodeURIComponent(meetingId)}/audio.wav`;
    const element = new Audio();
    element.preload = "metadata";
    element.defaultPlaybackRate = now.current.rate;
    element.playbackRate = now.current.rate;
    element.src = api.streamUrl(path);
    audio.current = element;
    scope.current = toTheEnd();
    let frame = 0;
    // The stop is checked every frame, as `timeupdate` comes four times a second; a hidden window gets no frames, so it checks too.
    const everyFrame = () => {
      controls.tick();
      if (!element.paused) frame = requestAnimationFrame(everyFrame);
    };
    const listeners: [string, () => void][] = [
      ["play", () => (setPlaying(true), (frame = requestAnimationFrame(everyFrame)))],
      ["pause", () => (setPlaying(false), cancelAnimationFrame(frame), controls.paint())],
      ["ended", () => void (scope.current.ended = true)],
      ["timeupdate", controls.tick],
      ["seeked", controls.paint],
      ["durationchange", () => setLength(Number.isFinite(element.duration) ? element.duration : 0)],
      ["error", () => void api.refusal(path).then((refused) => setProblem(refused?.status === 404 ? NO_RECORDING : (refused?.message ?? NOT_PLAYABLE)), () => setProblem(NOT_PLAYABLE))],
    ];
    for (const [name, listener] of listeners) element.addEventListener(name, listener);
    return () => {
      for (const [name, listener] of listeners) element.removeEventListener(name, listener);
      cancelAnimationFrame(frame);
      element.pause();
      element.removeAttribute("src");
      element.load();
      audio.current = null;
      now.current.lineId = null;
      setPlaying(false);
      setLineId(null);
      setLength(0);
      setProblem("");
    };
  }, [meetingId, controls]);

  // The microphone must not record the meeting playing back: it pauses the moment dictation starts.
  useServerEvent((name, data) => {
    if (name === "app" && (data as AppInfo).state === "recording") audio.current?.pause();
  });

  return useMemo(() => ({ playing, lineId, duration, problem, rate, lineByLine, ...controls }), [playing, lineId, duration, problem, rate, lineByLine, controls]);
}

const PlayerContext = createContext<Player | null>(null);

/**
 * Owns the player for a meeting's page, so the transcript, the side cards and anything else on the page share one.
 * `meetingId` is null while the meeting is not a saved one: there is nothing to play, and `useMeetingPlayer` says so.
 */
export function MeetingPlayer({ meetingId, entries, children }: { meetingId: string | null; entries: MeetingEntry[]; children: ReactNode }) {
  const lines = useMemo(() => inOrder(entries), [entries]);
  const player = usePlayer(meetingId, lines);
  return <PlayerContext.Provider value={meetingId ? player : null}>{children}</PlayerContext.Provider>;
}

/**
 * The player of the saved meeting on this page, or null when there is none to play. `position()` is the second playing
 * now and `playFrom(seconds)` plays from one; a component re-renders when the playing line changes, not every frame.
 */
export function useMeetingPlayer(): Player | null {
  return useContext(PlayerContext);
}

const Segments = memo(function Segments({ segments, total }: { segments: Segment[]; total: number }) {
  return (
    <div className="absolute inset-0 overflow-hidden rounded-[inherit]">
      {segments.map((segment) => (
        <span
          key={`${segment.start}-${segment.key}`}
          className="absolute inset-y-0 min-w-px"
          style={{ left: `${(segment.start / total) * 100}%`, width: `${((segment.end - segment.start) / total) * 100}%`, background: colourOf(segment.key) }}
        />
      ))}
    </div>
  );
});

/** Who spoke when, in the speakers' colours, with the playhead on it. Click or drag to move the playhead; the arrow keys move it five seconds. */
function Strip({ player, lines, names, selection, className }: { player: Player; lines: MeetingEntry[]; names: Record<string, string>; selection: Span | null; className?: string }) {
  const total = player.duration;
  const segments = useMemo(() => stripSegments(lines, total), [lines, total]);
  const track = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLDivElement>(null);
  const ahead = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<{ x: number; time: number } | null>(null);
  const off = Boolean(player.problem) || !total;
  const { onTime } = player;
  useEffect(
    () =>
      onTime((time) => {
        const at = `${total ? Math.min(100, (time / total) * 100) : 0}%`;
        if (head.current) head.current.style.left = at;
        if (ahead.current) ahead.current.style.left = at;
        const second = String(Math.floor(time));
        if (track.current && track.current.getAttribute("aria-valuenow") !== second) {
          track.current.setAttribute("aria-valuenow", second);
          track.current.setAttribute("aria-valuetext", formatDuration(time));
        }
      }),
    [onTime, total],
  );
  const point = (event: PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const x = Math.min(Math.max(0, event.clientX - box.left), box.width);
    return { x, time: (x / box.width) * total };
  };
  const speaker = hover ? lines[lineAt(lines, hover.time)] : undefined;
  return (
    <div
      ref={track}
      role="slider"
      tabIndex={off ? -1 : 0}
      aria-label="Place in the meeting"
      aria-valuemin={0}
      aria-valuemax={Math.round(total)}
      aria-disabled={off}
      onPointerDown={(event) => {
        if (off || event.button !== 0) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        player.seek(point(event).time);
      }}
      onPointerMove={(event) => {
        if (off) return;
        const at = point(event);
        setHover(at);
        if (event.buttons & 1 && event.currentTarget.hasPointerCapture(event.pointerId)) player.seek(at.time);
      }}
      onPointerLeave={() => setHover(null)}
      className={cn("relative h-4 touch-none rounded-[5px] bg-muted outline-none focus-visible:ring-2 focus-visible:ring-ring/50", off ? "opacity-50" : "cursor-pointer", className)}
    >
      {total ? <Segments segments={segments} total={total} /> : null}
      {/* What is still to come is dimmed, so how far in the playhead is reads at a glance. */}
      <div ref={ahead} className="pointer-events-none absolute inset-y-0 right-0 rounded-r-[inherit] bg-card/30" />
      {selection && total ? (
        <div
          className="pointer-events-none absolute -inset-y-[3px] rounded-[4px] bg-foreground/10 ring-[1.5px] ring-foreground"
          style={{ left: `${(selection.start / total) * 100}%`, width: `${((selection.end - selection.start) / total) * 100}%` }}
        />
      ) : null}
      {off ? null : <div ref={head} className="pointer-events-none absolute -inset-y-1 w-0.5 -translate-x-1/2 rounded-full bg-foreground shadow-[0_0_0_1px_var(--card)]" />}
      {hover ? (
        <div
          className="surface-float pointer-events-none absolute bottom-full z-10 mb-2 -translate-x-1/2 rounded-md border border-edge bg-popover px-2 py-0.5 text-[11.5px] whitespace-nowrap shadow-lg tabular-nums"
          style={{ left: `clamp(3rem, ${hover.x}px, calc(100% - 3rem))` }}
        >
          {formatDuration(hover.time)}
          {speaker && hover.time <= speaker.end ? <span style={{ color: colourOf(speaker.key) }}> · {labelOf(speaker.key, names)}</span> : null}
        </div>
      ) : null}
    </div>
  );
}

/**
 * The player, docked under the transcript on the transcript's own two columns: the transport under the names, the
 * strip and the rest under the text. Narrower than 1200 px it is the strip with one row of controls below it.
 */
export function PlayerBar({
  player,
  lines,
  names,
  selection,
  onClearSelection,
  undoable,
  onUndo,
  note,
}: {
  player: Player;
  lines: MeetingEntry[];
  names: Record<string, string>;
  selection: Span | null;
  onClearSelection: () => void;
  undoable: number;
  onUndo: () => void;
  /** A line of help for what is going on in the transcript, shown where there is room. */
  note?: ReactNode;
}) {
  const clock = useRef<HTMLSpanElement>(null);
  const { onTime } = player;
  useEffect(
    () =>
      onTime((time) => {
        if (clock.current) clock.current.textContent = formatDuration(time);
      }),
    [onTime],
  );
  const off = Boolean(player.problem);
  const count = selection ? selection.to - selection.from + 1 : 0;
  return (
    // The right padding is the transcript's 16 px and its 10 px scrollbar, so the strip ends where the lines above do.
    <div className="grid grid-cols-1 gap-x-5 gap-y-2 border-t py-2.5 pr-[26px] pl-4 min-[1200px]:grid-cols-[180px_minmax(0,1fr)]">
      <Strip player={player} lines={lines} names={names} selection={selection} className="min-[1200px]:col-start-2 min-[1200px]:row-start-1" />
      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-2 min-[1200px]:contents">
        <div className="flex items-center gap-1 min-[1200px]:col-start-1 min-[1200px]:row-span-2 min-[1200px]:row-start-1 min-[1200px]:self-center min-[1200px]:justify-self-end">
          <Button variant="ghost" size="icon" disabled={off} aria-label="Back 5 seconds" title="Back 5 seconds (←)" onClick={() => player.skip(-SKIP_SECONDS)}>
            <Rewind />
          </Button>
          <Button size="icon" disabled={off} aria-label={player.playing ? "Pause" : "Play"} title={player.playing ? "Pause (Space)" : "Play (Space)"} onClick={player.toggle} className="size-8 rounded-full">
            {player.playing ? <Pause className="fill-current" /> : <Play className="ml-px fill-current" />}
          </Button>
          <Button variant="ghost" size="icon" disabled={off} aria-label="Forward 5 seconds" title="Forward 5 seconds (→)" onClick={() => player.skip(SKIP_SECONDS)}>
            <FastForward />
          </Button>
        </div>
        <div className="flex min-w-0 flex-1 flex-wrap items-center gap-x-3 gap-y-2 min-[1200px]:col-start-2">
          {off ? (
            <span className="min-w-0 flex-1 text-[12.5px] text-muted-foreground">{player.problem}</span>
          ) : (
            <span className="shrink-0 text-[12px] tabular-nums">
              <span ref={clock}>0:00</span>
              <span className="text-muted-foreground"> / {formatDuration(player.duration)}</span>
            </span>
          )}
          {selection && !off ? (
            <span className="flex shrink-0 items-center gap-1">
              <Button size="sm" variant="outline" onClick={player.playSelection} title={`Play the ${count === 1 ? "selected line" : `${count} selected lines`}, ${formatDuration(selection.end - selection.start)}`}>
                <Play className="fill-current" />
                Play selection
              </Button>
              <Button variant="ghost" size="icon" aria-label="Clear the selection" title="Clear the selection (Esc)" onClick={onClearSelection}>
                <X />
              </Button>
            </span>
          ) : null}
          {off ? null : <span className="min-w-0 flex-1 truncate text-[12px] text-muted-foreground">{note}</span>}
          <label className="flex shrink-0 items-center gap-2 text-[12.5px]" title="Stop at the end of each line. Space or ↓ plays the next one.">
            <Switch aria-label="Line by line" disabled={off} checked={player.lineByLine} onCheckedChange={player.setLineByLine} />
            Line by line
          </label>
          <span title="Speed ([ slower, ] faster)">
            <Select
              label="Speed"
              disabled={off}
              className="h-7 w-[76px] text-[12.5px]"
              value={String(player.rate)}
              options={RATES.map((rate) => ({ value: String(rate), label: `${rate}×` }))}
              onChange={(value) => player.setRate(Number(value))}
            />
          </span>
          <Button variant="outline" size="sm" disabled={!undoable} title="Undo the last change to this meeting (Ctrl+Z)" onClick={onUndo}>
            <Undo2 />
            Undo
          </Button>
        </div>
      </div>
    </div>
  );
}
