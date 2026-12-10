import type { MeetingEntry, SearchHit } from "./types";

/** The core wraps each match in a snippet in these two characters. */
export const MATCH_START = "\u0002";
export const MATCH_END = "\u0003";

export interface SnippetPart {
  text: string;
  match: boolean;
}

/** A snippet as stretches to draw, the matched ones marked; a marker with no partner still never reaches the page. */
export function snippetParts(snippet: string): SnippetPart[] {
  const parts: SnippetPart[] = [];
  let match = false;
  for (const piece of snippet.split(/([\u0002\u0003])/)) {
    if (piece === MATCH_START) match = true;
    else if (piece === MATCH_END) match = false;
    else if (piece) parts.push({ text: piece, match });
  }
  return parts;
}

/** A snippet's words alone, as a search hit carries them to the page it opens. */
export function plainSnippet(snippet: string): string {
  return snippet.replace(/[\u0002\u0003]/g, "");
}

export interface HitGroup {
  meeting: string;
  hits: SearchHit[];
}

/** Hits under their meetings: meetings in the order their best hit came, each meeting's hits best first, none twice. */
export function groupHits(hits: SearchHit[]): HitGroup[] {
  const groups = new Map<string, HitGroup>();
  const seen = new Set<string>();
  for (const hit of hits) {
    // A line is one hit however often it is found; two notes are told apart by what they say.
    const key = JSON.stringify([hit.meeting, hit.field, hit.entry_id ?? [hit.start, hit.snippet]]);
    if (seen.has(key)) continue;
    seen.add(key);
    const group = groups.get(hit.meeting) ?? { meeting: hit.meeting, hits: [] };
    group.hits.push(hit);
    groups.set(hit.meeting, group);
  }
  return [...groups.values()];
}

/** Where `needle` occurs in `text`, ignoring case, as [start, end) pairs that never overlap. */
export function occurrences(text: string, needle: string): [number, number][] {
  const found: [number, number][] = [];
  if (!needle) return found;
  // ponytail: a letter whose lower case is longer (Turkish İ) would shift every offset, so such text is matched as written.
  const fold = (value: string) => (value.toLowerCase().length === value.length ? value.toLowerCase() : value);
  const [hay, want] = [fold(text), fold(needle)];
  for (let at = hay.indexOf(want); at >= 0; at = hay.indexOf(want, at + want.length)) found.push([at, at + want.length]);
  return found;
}

/** One place the words being looked for stand in a meeting: in a line as written, or in its English. */
export interface FindMatch {
  id: number;
  field: "text" | "english";
  start: number;
  end: number;
}

/** Lines in the order the transcript shows them. */
function inOrder(entries: MeetingEntry[]): MeetingEntry[] {
  return [...entries].sort((a, b) => a.start - b.start || a.id - b.id);
}

/** Every match in the meeting, top to bottom: within a line, those in what was said and then those in its English. */
export function findMatches(entries: MeetingEntry[], query: string): FindMatch[] {
  const needle = query.trim();
  if (!needle) return [];
  return inOrder(entries).flatMap((entry) => [
    ...occurrences(entry.text, needle).map(([start, end]): FindMatch => ({ id: entry.id, field: "text", start, end })),
    ...occurrences(entry.english ?? "", needle).map(([start, end]): FindMatch => ({ id: entry.id, field: "english", start, end })),
  ]);
}

/** The match after (`by` 1) or before (-1) the current one, going round at either end; -1 with no matches. */
export function stepMatch(current: number, count: number, by: 1 | -1): number {
  return count ? (((current + by) % count) + count) % count : -1;
}

/** Where a search starts: the first match on or below the first line in view, else the last match there is. */
export function firstMatchFrom(matches: FindMatch[], entries: MeetingEntry[], topLine: number | null): number {
  if (!matches.length) return -1;
  const order = new Map(inOrder(entries).map((entry, at) => [entry.id, at]));
  const from = topLine === null ? 0 : (order.get(topLine) ?? 0);
  const found = matches.findIndex((match) => (order.get(match.id) ?? 0) >= from);
  return found >= 0 ? found : matches.length - 1;
}

/** Where the same match is after the lines changed, as when a line arrives while searching; else the nearest one still there. */
export function sameMatch(matches: FindMatch[], was: FindMatch | undefined, at: number): number {
  if (!matches.length) return -1;
  const found = was ? matches.findIndex((match) => match.id === was.id && match.field === was.field && match.start === was.start) : -1;
  return found >= 0 ? found : Math.min(Math.max(at, 0), matches.length - 1);
}

/** How many of a line's matches come before match `at`: which of the line's highlighted stretches is the current one. */
export function placeInLine(matches: FindMatch[], at: number): number {
  const match = matches[at];
  return match ? matches.slice(0, at).filter((other) => other.id === match.id).length : -1;
}

/** The line being said `seconds` into the meeting: the last one started by then, else the first line. */
export function lineAt(entries: MeetingEntry[], seconds: number): MeetingEntry | null {
  const lines = inOrder(entries);
  return lines.findLast((entry) => entry.start <= seconds) ?? lines[0] ?? null;
}

/** The stretch to play from `seconds`: on to the end of the line being said `least` seconds later; null past the meeting's end. */
export function clipFrom(entries: MeetingEntry[], seconds: number, least = 20): { start: number; end: number } | null {
  const lines = inOrder(entries);
  const last = Math.max(0, ...lines.map((entry) => entry.end));
  const start = Math.max(0, seconds);
  if (start >= last) return null;
  const end = lines.find((entry) => entry.end >= start + least)?.end ?? last;
  return { start, end };
}

const SNIPPET_BEFORE = 5;
const SNIPPET_WORDS = 12;

/** `text` with each of `ranges` wrapped as the core wraps a match, cut to about twelve words around the first. */
export function snippetOf(text: string, ranges: [number, number][]): string {
  let marked = "";
  let from = 0;
  for (const [start, end] of ranges) {
    marked += text.slice(from, start) + MATCH_START + text.slice(start, end) + MATCH_END;
    from = end;
  }
  const words = (marked + text.slice(from)).split(/\s+/).filter(Boolean);
  const first = Math.max(0, words.findIndex((word) => word.includes(MATCH_START)));
  const begin = Math.max(0, Math.min(first - SNIPPET_BEFORE, words.length - SNIPPET_WORDS));
  return words.slice(begin, begin + SNIPPET_WORDS).join(" ");
}

/**
 * Hits in the meeting being recorded, from the lines this window holds: the core's search reads saved
 * meetings, and a line said a minute ago should still be found. Newest first.
 */
export function liveHits(meeting: string, entries: MeetingEntry[], names: Record<string, string>, query: string): SearchHit[] {
  const needle = query.trim();
  if (!needle) return [];
  return inOrder(entries)
    .reverse()
    .flatMap((entry) =>
      (["text", "english"] as const).flatMap((field): SearchHit[] => {
        const text = (field === "text" ? entry.text : entry.english) ?? "";
        const found = occurrences(text, needle);
        if (!found.length) return [];
        return [{ meeting, entry_id: entry.id, key: entry.key, speaker: names[entry.key] ?? "", start: entry.start, field, snippet: snippetOf(text, found) }];
      }),
    );
}
