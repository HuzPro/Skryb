import type { MeetingEntry } from "./types";

/** A speech detector sets a line's times and can clip its first and last sound, so a line plays from this early to this late. */
export const LEAD_SECONDS = 0.2;
export const RATES = [0.75, 1, 1.25, 1.5, 1.75, 2];
/** A word fixed in one line is offered for the rest of the meeting only when the change is this short. */
const MOST_WORDS = 4;
const WORD_CHARACTER = /[\p{L}\p{N}_]/u;

/** Where in `lines` (in time order) the line being said at `time` is: the last to have started, -1 before the first. */
export function lineAt(lines: MeetingEntry[], time: number): number {
  let low = 0;
  let high = lines.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (lines[middle]!.start <= time) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}

/** The line `step` lines after line `id` (before it when negative); from no line, the first. Null past either end. */
export function neighbour(lines: MeetingEntry[], id: number | null, step: number): MeetingEntry | null {
  const at = lines.findIndex((line) => line.id === id);
  return (at < 0 ? lines[0] : lines[at + step]) ?? null;
}

/** A run of whole lines: where it sits in the lines, and the seconds it covers. */
export interface Span {
  from: number;
  to: number;
  start: number;
  end: number;
  /** When its last line starts: the playhead is on that line from here on. */
  lastStart: number;
}

/** The whole lines from line `a` to line `b`, whichever was said first; null once either is gone. */
export function spanOf(lines: MeetingEntry[], a: number, b: number): Span | null {
  const first = lines.findIndex((line) => line.id === a);
  const second = lines.findIndex((line) => line.id === b);
  if (first < 0 || second < 0) return null;
  const from = Math.min(first, second);
  const to = Math.max(first, second);
  const chosen = lines.slice(from, to + 1);
  return { from, to, start: chosen[0]!.start, end: Math.max(...chosen.map((line) => line.end)), lastStart: chosen.at(-1)!.start };
}

export interface Segment {
  key: string;
  start: number;
  end: number;
}

/** Who spoke when, for a strip `total` seconds long: one speaker's lines run together when the pause between them is too short to draw. */
export function stripSegments(lines: MeetingEntry[], total: number): Segment[] {
  const tooShort = total / 1000;
  const segments: Segment[] = [];
  for (const line of lines) {
    const end = Math.max(line.start, line.end);
    const last = segments.at(-1);
    if (last && last.key === line.key && line.start - last.end <= tooShort) last.end = Math.max(last.end, end);
    else segments.push({ key: line.key, start: line.start, end });
  }
  return segments;
}

/** The speed one step up or down from `rate`, staying between the slowest and the fastest. */
export function nextRate(rate: number, step: number): number {
  const at = RATES.indexOf(rate);
  return RATES[Math.min(RATES.length - 1, Math.max(0, (at < 0 ? RATES.indexOf(1) : at) + step))]!;
}

/** `a` and `b` without the punctuation both start with and both end with, so “quote desk,” against “QuoteDesk,” is the words alone. */
function withoutSharedEdges(a: string, b: string): [string, string] {
  const first = Array.from(a);
  const second = Array.from(b);
  const shortest = Math.min(first.length, second.length);
  let head = 0;
  while (head < shortest && first[head] === second[head] && !WORD_CHARACTER.test(first[head]!)) head += 1;
  let tail = 0;
  while (tail < shortest - head && first.at(-1 - tail) === second.at(-1 - tail) && !WORD_CHARACTER.test(first.at(-1 - tail)!)) tail += 1;
  return [first.slice(head, first.length - tail).join(""), second.slice(head, second.length - tail).join("")];
}

/** `text` without the punctuation around it: “good!” is “good”, and “sign-ups,” is “sign-ups”. */
function bare(text: string): string {
  return text.replace(/^[^\p{L}\p{N}_]+|[^\p{L}\p{N}_]+$/gu, "");
}

/**
 * What an edit swapped, when it swapped one short run of words for another: at most four words on each side,
 * neither empty, and more than punctuation changed. Null for anything else, such as words added or two places changed.
 */
export function changedRun(before: string, after: string): { find: string; replace: string } | null {
  const old = before.trim().split(/\s+/);
  const now = after.trim().split(/\s+/);
  let head = 0;
  while (head < old.length && head < now.length && old[head] === now[head]) head += 1;
  let tail = 0;
  while (tail < old.length - head && tail < now.length - head && old.at(-1 - tail) === now.at(-1 - tail)) tail += 1;
  const gone = old.slice(head, old.length - tail);
  const came = now.slice(head, now.length - tail);
  if (!gone.length || !came.length || gone.length > MOST_WORDS || came.length > MOST_WORDS) return null;
  const [find, replace] = withoutSharedEdges(gone.join(" "), came.join(" "));
  if (!bare(find) || !bare(replace) || bare(find) === bare(replace)) return null;
  return { find, replace };
}

/** `find` as whole words, any case: the rule the core's replace-everywhere uses. */
function wholeWords(find: string): RegExp {
  return new RegExp(`(?<![\\p{L}\\p{N}_])${find.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![\\p{L}\\p{N}_])`, "giu");
}

/** How many places in the meeting still say `find` and would change to `replace`; a place that already reads `replace` is not one. */
export function placesToFix(entries: MeetingEntry[], find: string, replace: string): number {
  if (!find.trim()) return 0;
  const pattern = wholeWords(find);
  return entries.reduce((sum, entry) => sum + [...entry.text.matchAll(pattern)].filter((match) => match[0] !== replace).length, 0);
}
