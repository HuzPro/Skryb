import { describe, expect, it } from "vitest";
import { joinLines, noteForHit, parseLine, parseNotes, pasteLines, serializeNotes, splitLine, stampPrefix, withText, type NoteLine } from "./notes";

const roundTrip = (text: string) => serializeNotes(parseNotes(text));
const lines = (text: string) => parseNotes(text).lines;
const written = (edited: NoteLine[]) => serializeNotes({ lines: edited, eol: "\n" });

describe("reading notes.md", () => {
  it("reads a stamped line as its time in seconds and its text, without the brackets", () => {
    expect(parseLine("[00:12:34] pricing goes up in January")).toEqual({ stamp: 754, text: "pricing goes up in January", prefix: "[00:12:34] " });
    expect(parseLine("[01:02:03] ایک اور بات")).toMatchObject({ stamp: 3723, text: "ایک اور بات" });
    expect(parseLine("[100:00:01] a very long workshop")).toMatchObject({ stamp: 360001 });
  });

  it("keeps a line with no stamp, or with something that only looks like one, as plain text", () => {
    for (const raw of ["a line typed with no stamp", "", "   ", "[12:34] too short", "[0:12:34] one digit", " [00:12:34] indented", "[00:12:34 unclosed", "kal [00:12:34] tak"]) {
      expect(parseLine(raw)).toEqual({ stamp: null, text: raw, prefix: "" });
    }
  });

  it("reads a stamp written with no space after it, and an empty stamped line", () => {
    expect(parseLine("[00:00:05]no space")).toEqual({ stamp: 5, text: "no space", prefix: "[00:00:05]" });
    expect(parseLine("[00:00:05] ")).toEqual({ stamp: 5, text: "", prefix: "[00:00:05] " });
    expect(parseLine("[00:00:05]")).toEqual({ stamp: 5, text: "", prefix: "[00:00:05]" });
  });
});

describe("writing notes.md back", () => {
  it("writes the same file it read, whatever is in it", () => {
    const files = [
      "",
      "\n",
      "one line",
      "[00:12:34] pricing goes up in January\n[00:15:02] Rania owns the follow-up\na line typed with no stamp is kept as it is",
      "[00:00:01] duplicate\n[00:00:01] duplicate\n\n\n[00:00:01] duplicate\n",
      "[00:00:05]no space after the stamp\n[00:99:99] minutes and seconds past sixty\n[000:01:02] three digits of hours",
      "[00:00:12] المحل يفتح الساعة تسع\n[00:05:00] kal tak sheet bhejni hai\n[00:12:40] نادیہ کو budget بھیجنا ہے\n   leading spaces\ttab",
      "[00:00:01] typed in Notepad\r\n[00:00:02] with its line endings\r\n\r\nlast line\r\n",
      "mixed endings\r\nstay as they are\nline three\r\n",
      "[00:00:01] [00:00:02] a stamp inside the text",
    ];
    for (const file of files) expect(roundTrip(file)).toBe(file);
  });

  it("writes back a file of thousands of lines unchanged", () => {
    const file = Array.from({ length: 5000 }, (_, at) => (at % 7 === 0 ? "" : at % 3 === 0 ? `plain line ${at}` : `${stampPrefix(at * 3)}note ${at} يكتب هنا`)).join("\n");
    expect(roundTrip(file)).toBe(file);
    expect(lines(file)).toHaveLength(5000);
  });

  it("writes a new stamp as two-digit hours, minutes and seconds", () => {
    expect(stampPrefix(0)).toBe("[00:00:00] ");
    expect(stampPrefix(754.9)).toBe("[00:12:34] ");
    expect(stampPrefix(3723)).toBe("[01:02:03] ");
    expect(stampPrefix(360001)).toBe("[100:00:01] ");
    expect(stampPrefix(-4)).toBe("[00:00:00] ");
  });
});

describe("typing a note", () => {
  it("stamps a line with the meeting time when its first character is typed", () => {
    const typed = withText(lines(""), 0, "p", 754.6);
    expect(typed).toEqual([{ stamp: 754, text: "p", prefix: "[00:12:34] " }]);
    expect(written(typed)).toBe("[00:12:34] p");
  });

  it("leaves the stamp where it is while the rest of the line is typed, minutes later", () => {
    const typed = withText(withText(lines(""), 0, "p", 754), 0, "pricing goes up", 1300);
    expect(written(typed)).toBe("[00:12:34] pricing goes up");
  });

  it("gives a line no stamp when there is no meeting time to take", () => {
    expect(written(withText(lines(""), 0, "bought after the call", null))).toBe("bought after the call");
  });

  it("never touches the other lines, stamped or not", () => {
    const before = lines("[00:00:10] first\nsecond\n");
    const after = withText(before, 2, "third", 95);
    expect(written(after)).toBe("[00:00:10] first\nsecond\n[00:01:35] third");
    expect(after[0]).toBe(before[0]);
    expect(after[1]).toBe(before[1]);
  });

  it("stamps a line again when it was emptied and started over, and keeps its stamp when there is no clock", () => {
    const emptied = withText(lines("[00:00:10] wrong"), 0, "", 50);
    expect(written(emptied)).toBe("[00:00:10] ");
    expect(written(withText(emptied, 0, "r", 61))).toBe("[00:01:01] r");
    expect(written(withText(emptied, 0, "r", null))).toBe("[00:00:10] r");
  });

  it("takes a stamp typed by hand as the line's stamp", () => {
    const typed = withText(lines("[00:20:0"), 0, "[00:20:00] agreed on two beds", null);
    expect(typed[0]).toEqual({ stamp: 1200, text: "agreed on two beds", prefix: "[00:20:00] " });
  });
});

describe("Enter, Backspace and paste in the notes", () => {
  it("starts an empty line on Enter at the end, stamped only once something is typed on it", () => {
    const { lines: after, caret } = splitLine(lines("[00:00:10] first"), 0, 5, 80);
    expect(written(after)).toBe("[00:00:10] first\n");
    expect(caret).toEqual({ at: 1, offset: 0 });
    expect(written(withText(after, 1, "s", 82))).toBe("[00:00:10] first\n[00:01:22] s");
  });

  it("keeps the stamp with the first half and stamps the second half now when Enter splits a line", () => {
    const { lines: after } = splitLine(lines("[00:00:10] budget two beds"), 0, 7, 80);
    expect(written(after)).toBe("[00:00:10] budget \n[00:01:20] two beds");
  });

  it("opens an empty line above on Enter at the start of a line, and the stamp stays with its text", () => {
    const { lines: after, caret } = splitLine(lines("[00:00:10] first"), 0, 0, 80);
    expect(written(after)).toBe("\n[00:00:10] first");
    expect(caret).toEqual({ at: 1, offset: 0 });
  });

  it("joins a line to the one above on Backspace at its start, keeping the upper line's stamp", () => {
    const { lines: after, caret } = joinLines(lines("[00:00:10] first\n[00:00:20]  second"), 1);
    expect(written(after)).toBe("[00:00:10] first second");
    expect(caret).toEqual({ at: 0, offset: 5 });
  });

  it("keeps the lower line's stamp when the line above was empty and unstamped", () => {
    expect(written(joinLines(lines("\n[00:00:20] second"), 1).lines)).toBe("[00:00:20] second");
  });

  it("does nothing on Backspace at the start of the first line", () => {
    const before = lines("[00:00:10] first");
    expect(joinLines(before, 0).lines).toBe(before);
  });

  it("makes each pasted line a note of its own, stamped now, with the caret after the last", () => {
    const { lines: after, caret } = pasteLines(lines("[00:00:10] ab"), 0, 1, 1, "X\nkal tak\r\nآخری سطر", 125);
    expect(written(after)).toBe("[00:00:10] aX\n[00:02:05] kal tak\n[00:02:05] آخری سطرb");
    expect(caret).toEqual({ at: 2, offset: "آخری سطر".length });
  });

  it("keeps the stamps of pasted lines that carry their own, and leaves pasted blank lines blank", () => {
    const { lines: after } = pasteLines(lines(""), 0, 0, 0, "[00:01:00] one\n\n[00:02:00] two\n[00:02:00] two", 999);
    expect(written(after)).toBe("[00:01:00] one\n\n[00:02:00] two\n[00:02:00] two");
  });

  it("replaces the selection when one line of text is pasted over it", () => {
    const { lines: after, caret } = pasteLines(lines("[00:00:10] old words here"), 0, 4, 9, "new", 500);
    expect(written(after)).toBe("[00:00:10] old new here");
    expect(caret).toEqual({ at: 0, offset: 7 });
  });
});

describe("finding the note a search result points at", () => {
  const notes = lines("[00:02:10] Bake Board first\nbudget for the seed swap\n[00:18:30] budget: two beds this season\n[00:18:30] budget: two beds this season\n[00:12:40] نادیہ کو budget بھیجنا ہے");

  it("picks the line with the result's stamp and words, the first of two that are the same", () => {
    expect(noteForHit(notes, 1110, "\u0002budget\u0003: two beds this season")).toBe(2);
    expect(noteForHit(notes, 760, "نادیہ کو \u0002budget\u0003 بھیجنا ہے")).toBe(4);
  });

  it("finds an unstamped note by its words", () => {
    expect(noteForHit(notes, null, "\u0002budget\u0003 for the seed swap")).toBe(1);
  });

  it("falls back to the stamp when the words were edited since, and gives up when neither is there", () => {
    expect(noteForHit(notes, 130, "\u0002Bake\u0003 Board came first")).toBe(0);
    expect(noteForHit(notes, 4000, "\u0002nothing\u0003 like this")).toBeNull();
    expect(noteForHit([], null, "")).toBeNull();
  });
});
