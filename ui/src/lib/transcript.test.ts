import { describe, expect, it } from "vitest";
import { inOrder } from "./meetings";
import { changedRun, lineAt, neighbour, nextRate, placesToFix, spanOf, stripSegments } from "./transcript";
import type { MeetingEntry } from "./types";

const line = (id: number, key: string, start: number, end: number, text: string): MeetingEntry => {
  const [track, speaker] = key.split(":");
  return { id, track: track as "me" | "them", speaker: Number(speaker), start, end, text, key };
};

const SAID = [
  "All right, let's jump in. Bake Board first, then the seed swap.",
  "Sounds good. I pulled the sign-ups from quote desk this morning.",
  "Haan theek hai, main kal tak woh sheet bhej dunga.",
  "خلنا نراجع الـ budget قبل الاجتماع، ترى الوقت ضيق.",
  "",
  "“Quote desk” is down again 🙃, so the quote desk numbers are late.",
  "Sounds good. I pulled the sign-ups from quote desk this morning.",
];

/** An hour and a half of talk: four voices and the microphone, each line 1.5 s with a 0.3 s pause after it. */
const meeting = (count: number): MeetingEntry[] =>
  Array.from({ length: count }, (_, at) => line(at, at % 5 === 4 ? "me:0" : `them:${Math.floor(at / 3) % 4}`, at * 1.8, at * 1.8 + 1.5, SAID[at % SAID.length]!));

describe("the line under the playhead", () => {
  const lines = meeting(3000);

  it("is the last line to have started, and none before the first line starts", () => {
    expect(lineAt(lines, -1)).toBe(-1);
    expect(lineAt(lines, 0)).toBe(0);
    expect(lineAt(lines, 1.79)).toBe(0);
    expect(lineAt(lines, 1.8)).toBe(1);
    expect(lineAt(lines, 1.8 * 2999 + 0.5)).toBe(2999);
    expect(lineAt(lines, 99_999)).toBe(2999);
    expect(lineAt([], 5)).toBe(-1);
  });

  it("stays on a line through the pause after it, until the next one starts", () => {
    expect(lineAt(lines, 1.8 * 40 + 1.6)).toBe(40);
  });

  it("is the later of two lines that overlap, as when both sides talk at once", () => {
    const both = inOrder([line(1, "them:0", 10, 20, "Go on."), line(2, "me:0", 12, 14, "Sorry, one thing.")]);
    expect(both[lineAt(both, 13)]?.id).toBe(2);
    expect(both[lineAt(both, 11)]?.id).toBe(1);
  });
});

describe("the next and the previous line", () => {
  const lines = inOrder([line(7, "them:0", 0, 2, "One."), line(3, "me:0", 2, 4, "Two."), line(9, "them:1", 4, 6, "Three.")]);

  it("goes by the order lines were said, not by their ids", () => {
    expect(neighbour(lines, 7, 1)?.id).toBe(3);
    expect(neighbour(lines, 9, -1)?.id).toBe(3);
  });

  it("stops at either end of the meeting", () => {
    expect(neighbour(lines, 9, 1)).toBeNull();
    expect(neighbour(lines, 7, -1)).toBeNull();
  });

  it("starts at the first line when no line is playing, or the playing one was deleted", () => {
    expect(neighbour(lines, null, 1)?.id).toBe(7);
    expect(neighbour(lines, 404, -1)?.id).toBe(7);
    expect(neighbour([], null, 1)).toBeNull();
  });
});

describe("a selection of lines", () => {
  const lines = meeting(3000);

  it("covers whole lines from the first chosen to the last, whichever was clicked first", () => {
    const span = spanOf(lines, 12, 9);
    expect(span).toEqual({ from: 9, to: 12, start: 9 * 1.8, end: 12 * 1.8 + 1.5, lastStart: 12 * 1.8 });
    expect(spanOf(lines, 9, 12)).toEqual(span);
  });

  it("can be a single line", () => {
    expect(spanOf(lines, 5, 5)).toEqual({ from: 5, to: 5, start: 9, end: 10.5, lastStart: 9 });
  });

  it("ends where its longest line ends, when an earlier line outlasts the last one", () => {
    const both = inOrder([line(1, "them:0", 10, 20, "Go on."), line(2, "me:0", 12, 14, "Sorry, one thing.")]);
    expect(spanOf(both, 1, 2)?.end).toBe(20);
  });

  it("is gone once one of its ends is deleted", () => {
    expect(spanOf(lines, 9, 99_999)).toBeNull();
  });
});

describe("the strip of who spoke when", () => {
  it("runs one speaker's lines together when the pause between them is too short to see, and keeps a real pause", () => {
    const lines = [line(0, "them:0", 0, 10, "a"), line(1, "them:0", 10.5, 20, "b"), line(2, "them:0", 60, 70, "c"), line(3, "me:0", 70, 80, "d")];
    expect(stripSegments(lines, 3600)).toEqual([
      { key: "them:0", start: 0, end: 20 },
      { key: "them:0", start: 60, end: 70 },
      { key: "me:0", start: 70, end: 80 },
    ]);
  });

  it("starts a new block at every change of speaker, including a line moved to another speaker mid-turn", () => {
    const lines = [line(0, "them:0", 0, 2, "a"), { ...line(1, "them:0", 2, 4, "b"), key: "me:0" }, line(2, "them:0", 4, 6, "c")];
    expect(stripSegments(lines, 6).map((segment) => segment.key)).toEqual(["them:0", "me:0", "them:0"]);
  });

  it("draws three thousand lines as far fewer blocks, none running backwards", () => {
    const segments = stripSegments(meeting(3000), 3000 * 1.8);
    expect(segments.length).toBeLessThan(3000);
    expect(segments.length).toBeGreaterThan(1000);
    expect(segments.every((segment) => segment.end >= segment.start)).toBe(true);
  });

  it("gives a line whose end is before its start no width, and an empty meeting no blocks", () => {
    expect(stripSegments([line(0, "them:0", 5, 3, "")], 60)).toEqual([{ key: "them:0", start: 5, end: 5 }]);
    expect(stripSegments([], 0)).toEqual([]);
  });
});

describe("playback speed", () => {
  it("steps through the speeds and stops at the slowest and the fastest", () => {
    expect(nextRate(1, 1)).toBe(1.25);
    expect(nextRate(1, -1)).toBe(0.75);
    expect(nextRate(0.75, -1)).toBe(0.75);
    expect(nextRate(2, 1)).toBe(2);
  });

  it("steps from normal speed when the remembered speed is not one it knows", () => {
    expect(nextRate(3.3, 1)).toBe(1.25);
  });
});

describe("what an edit changed", () => {
  it("finds the one run of words that was swapped for another", () => {
    expect(changedRun("I pulled the sign-ups from quote desk this morning.", "I pulled the sign-ups from QuoteDesk this morning.")).toEqual({ find: "quote desk", replace: "QuoteDesk" });
    expect(changedRun("Ask marta about it", "Ask Marta about it")).toEqual({ find: "marta", replace: "Marta" });
  });

  it("leaves out punctuation and quotes the old and the new words share", () => {
    expect(changedRun("Send it to quote desk, please.", "Send it to QuoteDesk, please.")).toEqual({ find: "quote desk", replace: "QuoteDesk" });
    expect(changedRun("He said “quote desk” twice", "He said “QuoteDesk” twice")).toEqual({ find: "quote desk", replace: "QuoteDesk" });
    expect(changedRun("Is it quote desk?", "Is it QuoteDesk?")).toEqual({ find: "quote desk", replace: "QuoteDesk" });
  });

  it("finds a word that was split in two, joined into one or given a hyphen", () => {
    expect(changedRun("I pulled the sign-ups from QuoteDesk this morning.", "I pulled the sign-ups from Quote Desk this morning.")).toEqual({ find: "QuoteDesk", replace: "Quote Desk" });
    expect(changedRun("Bake Board first, then the seed swap.", "Bakeboard first, then the seed swap.")).toEqual({ find: "Bake Board", replace: "Bakeboard" });
    expect(changedRun("About a dozen new sign ups a week", "About a dozen new sign-ups a week")).toEqual({ find: "sign ups", replace: "sign-ups" });
  });

  it("keeps punctuation that is part of the new word", () => {
    expect(changedRun("We wrote it in see plus plus", "We wrote it in C++")).toEqual({ find: "see plus plus", replace: "C++" });
  });

  it("works on Roman Urdu, Arabic and emoji", () => {
    expect(changedRun("Haan theek hai, main kal tak bhej dunga.", "Haan theek hai, main parson tak bhej dunga.")).toEqual({ find: "kal", replace: "parson" });
    expect(changedRun("خلنا نراجع الميزانيه قبل الاجتماع", "خلنا نراجع الميزانية قبل الاجتماع")).toEqual({ find: "الميزانيه", replace: "الميزانية" });
    expect(changedRun("Down again 🙃 so late", "Down again 🙂 so late")).toBeNull();
  });

  it("is nothing when words were only added or only removed", () => {
    expect(changedRun("Bake Board first", "Bake Board comes first")).toBeNull();
    expect(changedRun("Bake Board comes first", "Bake Board first")).toBeNull();
    expect(changedRun("", "Hello")).toBeNull();
  });

  it("is nothing when only punctuation or spacing changed, or nothing did", () => {
    expect(changedRun("Sounds good.", "Sounds good!")).toBeNull();
    expect(changedRun("Sounds   good.", " Sounds good. ")).toBeNull();
    expect(changedRun("Sounds good.", "Sounds good.")).toBeNull();
  });

  it("is nothing when the change runs past four words, as when two places were fixed", () => {
    expect(changedRun("so quote desk said the leger line rota is late", "so QuoteDesk said the LedgerLine rota is late")).toBeNull();
    expect(changedRun("one two three four five", "1 2 3 4 5")).toBeNull();
    expect(changedRun("one two three four", "1 2 3 4")).toEqual({ find: "one two three four", replace: "1 2 3 4" });
  });
});

describe("the other places a fixed word is still wrong", () => {
  const entries = meeting(3000);

  it("counts every whole-word match in any case, twice in a line that says it twice", () => {
    // Of every seven lines, two say it once and one says it twice.
    expect(placesToFix(entries.slice(0, 7), "quote desk", "QuoteDesk")).toBe(4);
    expect(placesToFix(entries, "QUOTE DESK", "QuoteDesk")).toBe(Math.floor(3000 / 7) * 4 + 1);
  });

  it("does not count the word inside a longer word, or a place that already reads right", () => {
    const lines = [line(0, "them:0", 0, 1, "The seed swap, seeds, and reseed."), line(1, "me:0", 1, 2, "Marta asked marta, MARTA and Martas.")];
    expect(placesToFix(lines, "seed", "bulb")).toBe(1);
    expect(placesToFix(lines, "marta", "Marta")).toBe(2);
  });

  it("matches Arabic and Roman Urdu words, and treats a word's own punctuation as plain text", () => {
    expect(placesToFix(entries.slice(0, 7), "الاجتماع", "الإجتماع")).toBe(1);
    expect(placesToFix(entries.slice(0, 7), "theek", "thik")).toBe(1);
    expect(placesToFix([line(0, "them:0", 0, 1, "Is it c++ or C++? (c++)")], "c++", "C++")).toBe(2);
  });

  it("is none for a blank search and for a meeting with nothing said", () => {
    expect(placesToFix(entries, "  ", "x")).toBe(0);
    expect(placesToFix([], "quote desk", "QuoteDesk")).toBe(0);
  });
});
