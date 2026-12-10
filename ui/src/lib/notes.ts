/**
 * A meeting's `notes.md`: one note per line, a stamped line starting with the meeting time as `[HH:MM:SS] `.
 * The page shows the stamp as its own button, so nobody types brackets; what is written back is the same
 * file, byte for byte, wherever the user changed nothing.
 */

/** One line of the file. `prefix` is what stands before `text` in the file, kept as it was written. */
export interface NoteLine {
  /** Seconds into the meeting; null for a line with no stamp. */
  stamp: number | null;
  text: string;
  prefix: string;
}

export interface Notes {
  lines: NoteLine[];
  /** How the file ends its lines; a file edited in Notepad keeps its CRLF. */
  eol: "\n" | "\r\n";
}

/** Where the caret goes after an edit that adds or removes a line. */
export interface Caret {
  at: number;
  offset: number;
}

// The contract's `^\[(\d{2,}):(\d{2}):(\d{2})\] ?(.*)$`, with the stamp and its space captured as written.
// ponytail: ASCII digits only; Python's \d also takes Arabic-Indic digits, and such a line stays plain text here.
const STAMPED = /^(\[(\d{2,}):(\d{2}):(\d{2})\] ?)(.*)$/s;
const BLANK: NoteLine = { stamp: null, text: "", prefix: "" };

export function parseLine(raw: string): NoteLine {
  const found = STAMPED.exec(raw);
  if (!found) return { stamp: null, text: raw, prefix: "" };
  return { stamp: Number(found[2]) * 3600 + Number(found[3]) * 60 + Number(found[4]), text: found[5] ?? "", prefix: found[1] ?? "" };
}

/** `[00:12:34] ` for 754 seconds; hours grow past two digits rather than wrap. */
export function stampPrefix(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const two = (value: number) => String(value).padStart(2, "0");
  return `[${two(Math.floor(total / 3600))}:${two(Math.floor((total % 3600) / 60))}:${two(total % 60)}] `;
}

export function parseNotes(text: string): Notes {
  const parts = text.split("\n");
  const crlf = parts.length > 1 && parts.slice(0, -1).every((part) => part.endsWith("\r"));
  const lines = crlf ? parts.map((part, at) => (at < parts.length - 1 ? part.slice(0, -1) : part)) : parts;
  return { lines: lines.map(parseLine), eol: crlf ? "\r\n" : "\n" };
}

export function serializeNotes(notes: Notes): string {
  return notes.lines.map((line) => line.prefix + line.text).join(notes.eol);
}

/** A line started at `now`: stamped with it, unless what was typed or pasted carries a stamp of its own or there is no clock. */
function started(text: string, now: number | null): NoteLine {
  const own = parseLine(text);
  if (own.stamp !== null || now === null || !text) return own;
  const prefix = stampPrefix(now);
  return { stamp: Math.max(0, Math.floor(now)), text, prefix };
}

function replaced(lines: NoteLine[], at: number, ...put: NoteLine[]): NoteLine[] {
  return [...lines.slice(0, at), ...put, ...lines.slice(at + 1)];
}

/**
 * Line `at` after its text became `text`. The first character typed into an empty line stamps it with `now`,
 * the meeting time; with no clock (`now` null) the line keeps the stamp it had. Editing a line later never moves its stamp.
 */
export function withText(lines: NoteLine[], at: number, text: string, now: number | null): NoteLine[] {
  const line = lines[at];
  if (!line) return lines;
  if (!line.text && text && (now !== null || line.stamp === null)) return replaced(lines, at, started(text, now));
  return replaced(lines, at, line.stamp === null ? parseLine(text) : { ...line, text });
}

/**
 * Enter at `offset` in line `at`. What is left of the caret keeps the line's stamp; what is right of it starts a
 * new line at `now`. At the very start of a line with text, an empty line opens above and the stamp stays with the text.
 */
export function splitLine(lines: NoteLine[], at: number, offset: number, now: number | null): { lines: NoteLine[]; caret: Caret } {
  const line = lines[at];
  if (!line) return { lines, caret: { at, offset } };
  if (offset <= 0 && line.text) return { lines: replaced(lines, at, BLANK, line), caret: { at: at + 1, offset: 0 } };
  const rest = line.text.slice(offset);
  return { lines: replaced(lines, at, { ...line, text: line.text.slice(0, offset) }, rest ? started(rest, now) : BLANK), caret: { at: at + 1, offset: 0 } };
}

/**
 * Backspace at the start of line `at` (or Delete at the end of the one before): the two become one line.
 * It keeps the upper line's stamp, or the lower one's when the upper line was empty and had none.
 */
export function joinLines(lines: NoteLine[], at: number): { lines: NoteLine[]; caret: Caret } {
  const upper = lines[at - 1];
  const lower = lines[at];
  if (!upper || !lower) return { lines, caret: { at, offset: 0 } };
  const kept = upper.text || upper.stamp !== null ? upper : lower;
  const joined = { ...kept, text: upper.text + lower.text };
  return { lines: [...lines.slice(0, at - 1), joined, ...lines.slice(at + 1)], caret: { at: at - 1, offset: upper.text.length } };
}

/** Text pasted over the selection `from`..`to` of line `at`: each pasted line break starts a line of its own, at `now`. */
export function pasteLines(lines: NoteLine[], at: number, from: number, to: number, pasted: string, now: number | null): { lines: NoteLine[]; caret: Caret } {
  const line = lines[at];
  if (!line) return { lines, caret: { at, offset: 0 } };
  const before = line.text.slice(0, from);
  const after = line.text.slice(to);
  const pieces = pasted.split(/\r\n|\r|\n/);
  const first = pieces[0] ?? "";
  if (pieces.length === 1) return { lines: withText(lines, at, before + first + after, now), caret: { at, offset: from + first.length } };
  const head = withText(lines, at, before + first, now)[at] ?? line;
  const tail = pieces.slice(1).map((piece, index) => started(index === pieces.length - 2 ? piece + after : piece, now));
  // The caret sits where the pasted text ends, before whatever stood right of the selection.
  const offset = Math.max(0, (tail.at(-1)?.text.length ?? 0) - after.length);
  return { lines: replaced(lines, at, head, ...tail), caret: { at: at + tail.length, offset } };
}

/** The note line a search hit points at: the one with the hit's stamp and words, else its words, else its stamp; null when the notes no longer hold it. */
export function noteForHit(lines: NoteLine[], start: number | null, snippet: string): number | null {
  // The snippet is a stretch of the line, possibly cut short at either end with an ellipsis.
  const words = snippet.replace(/[\u0002\u0003]/g, "").replace(/^[\s.…]+|[\s.…]+$/g, "").toLocaleLowerCase();
  const wanted = start === null ? null : Math.floor(start);
  const holds = (line: NoteLine) => Boolean(words) && line.text.toLocaleLowerCase().includes(words);
  const tries = [(line: NoteLine) => line.stamp === wanted && holds(line), holds, (line: NoteLine) => wanted !== null && line.stamp === wanted];
  for (const fits of tries) {
    const found = lines.findIndex(fits);
    if (found >= 0) return found;
  }
  return null;
}
