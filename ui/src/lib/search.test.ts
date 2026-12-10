import { describe, expect, it } from "vitest";
import {
  clipFrom,
  findMatches,
  firstMatchFrom,
  groupHits,
  lineAt,
  liveHits,
  occurrences,
  placeInLine,
  plainSnippet,
  sameMatch,
  snippetOf,
  snippetParts,
  stepMatch,
} from "./search";
import type { MeetingEntry, SearchHit } from "./types";

const line = (id: number, start: number, text: string, english?: string, end = start + 4): MeetingEntry => ({
  id,
  track: "them",
  speaker: 0,
  start,
  end,
  text,
  key: "them-0",
  ...(english === undefined ? {} : { english }),
});

const hit = (meeting: string, entry_id: number | null, snippet: string, more: Partial<SearchHit> = {}): SearchHit => ({
  meeting,
  entry_id,
  key: entry_id === null ? null : "them-0",
  speaker: entry_id === null ? "Note" : "Rania Haddad",
  start: 12,
  field: entry_id === null ? "note" : "text",
  snippet,
  ...more,
});

const stretches = (text: string, needle: string) => occurrences(text, needle).map(([start, end]) => text.slice(start, end));

// Out of order on purpose: the transcript shows lines by when they were said.
const meeting = [
  line(3, 20, "Budget is tight, the budget moved"),
  line(1, 5, "kal tak sheet bhejni hai", "send the sheet by tomorrow"),
  line(2, 12, "أرسل الفاتورة غدا", "Send the invoice tomorrow, budget allowing"),
];

describe("a search result's snippet", () => {
  it("is split into plain and matched stretches at the core's two marker characters", () => {
    expect(snippetParts("we moved the \u0002budget\u0003 to Friday")).toEqual([
      { text: "we moved the ", match: false },
      { text: "budget", match: true },
      { text: " to Friday", match: false },
    ]);
  });

  it("keeps every match when there are several, also side by side and in Arabic or Urdu", () => {
    expect(snippetParts("\u0002kal\u0003\u0002kal\u0003 tak")).toEqual([
      { text: "kal", match: true },
      { text: "kal", match: true },
      { text: " tak", match: false },
    ]);
    expect(snippetParts("أرسل \u0002الفاتورة\u0003 غدا")).toEqual([
      { text: "أرسل ", match: false },
      { text: "الفاتورة", match: true },
      { text: " غدا", match: false },
    ]);
    expect(snippetParts("نادیہ کو \u0002budget\u0003 بھیجنا ہے").filter((part) => part.match)).toEqual([{ text: "budget", match: true }]);
  });

  it("is one plain stretch with no markers, and nothing at all when empty", () => {
    expect(snippetParts("nothing was marked here")).toEqual([{ text: "nothing was marked here", match: false }]);
    expect(snippetParts("")).toEqual([]);
    expect(snippetParts("\u0002\u0003")).toEqual([]);
  });

  it("never lets a marker reach the page, even one with no partner", () => {
    expect(snippetParts("open \u0002never closed")).toEqual([
      { text: "open ", match: false },
      { text: "never closed", match: true },
    ]);
    for (const snippet of ["stray\u0003 end", "\u0003\u0002\u0002twice\u0003\u0003", "cut off \u0002"]) {
      expect(snippetParts(snippet).map((part) => part.text).join("")).toBe(plainSnippet(snippet));
      expect(plainSnippet(snippet)).not.toMatch(/[\u0002\u0003]/);
    }
  });
});

describe("search results under their meetings", () => {
  it("lists meetings in the order their best result came, each with its results in the order given", () => {
    const groups = groupHits([
      hit("2026-12-01 Harbor sailing plans", 4, "the \u0002budget\u0003 for sails"),
      hit("2026-11-20 Marta garden planning", 9, "\u0002budget\u0003: two beds"),
      hit("2026-12-01 Harbor sailing plans", 2, "no \u0002budget\u0003 yet"),
      hit("2026-11-20 Marta garden planning", null, "\u0002budget\u0003 for the seed swap", { start: null }),
    ]);
    expect(groups.map((group) => group.meeting)).toEqual(["2026-12-01 Harbor sailing plans", "2026-11-20 Marta garden planning"]);
    expect(groups.map((group) => group.hits.map((found) => found.entry_id))).toEqual([
      [4, 2],
      [9, null],
    ]);
  });

  it("shows a line once however often it comes back, but keeps its English as a result of its own", () => {
    const groups = groupHits([
      hit("Souq stall planning", 7, "أرسل \u0002الفاتورة\u0003 غدا"),
      hit("Souq stall planning", 7, "أرسل \u0002الفاتورة\u0003 غدا"),
      hit("Souq stall planning", 7, "send the \u0002invoice\u0003 tomorrow", { field: "english" }),
      hit("Harbor sailing plans", 7, "the \u0002invoice\u0003 for sails"),
    ]);
    expect(groups.map((group) => group.hits.length)).toEqual([2, 1]);
  });

  it("tells two notes apart by their stamp and words, and drops a note given twice", () => {
    const groups = groupHits([
      hit("Marta garden planning", null, "\u0002budget\u0003: two beds", { start: 1110 }),
      hit("Marta garden planning", null, "\u0002budget\u0003: two beds", { start: 1110 }),
      hit("Marta garden planning", null, "\u0002budget\u0003: two beds", { start: null }),
      hit("Marta garden planning", null, "\u0002budget\u0003 for the seed swap", { start: null }),
      hit("Marta garden planning", null, "", { start: null }),
      hit("Marta garden planning", null, "", { start: null }),
    ]);
    expect(groups).toHaveLength(1);
    expect(groups[0]?.hits).toHaveLength(4);
  });

  it("groups thousands of results, half of them repeats, without losing or doubling one", () => {
    const hits = Array.from({ length: 6000 }, (_, at) => hit(`Meeting ${Math.floor(at / 2) % 40}`, Math.floor(at / 2), `line ${at} \u0002kal\u0003`));
    const groups = groupHits(hits);
    expect(groups).toHaveLength(40);
    expect(groups.reduce((sum, group) => sum + group.hits.length, 0)).toBe(3000);
    expect(groupHits([])).toEqual([]);
  });
});

describe("finding words in a line", () => {
  it("finds every place they stand, whatever the capitals", () => {
    expect(occurrences("Budget budget BUDGET", "budget")).toEqual([
      [0, 6],
      [7, 13],
      [14, 20],
    ]);
    expect(stretches("Kal tak, KAL TAK, kal  tak", "kal tak")).toEqual(["Kal tak", "KAL TAK"]);
  });

  it("finds Arabic and Urdu as written", () => {
    expect(stretches("الفاتورة ثم الفاتورة", "الفاتورة")).toEqual(["الفاتورة", "الفاتورة"]);
    expect(stretches("نادیہ کو budget بھیجنا ہے", "بھیجنا")).toEqual(["بھیجنا"]);
  });

  it("never counts overlapping stretches twice", () => {
    expect(occurrences("aaaa", "aa")).toEqual([
      [0, 2],
      [2, 4],
    ]);
    expect(occurrences("aaa", "aa")).toEqual([[0, 2]]);
  });

  it("finds nothing for an empty search or in an empty line", () => {
    expect(occurrences("anything", "")).toEqual([]);
    expect(occurrences("", "budget")).toEqual([]);
  });

  it("still marks the right letters in a line with a letter that grows when lower-cased", () => {
    expect(stretches("İstanbul budget", "budget")).toEqual(["budget"]);
  });
});

describe("Find in a meeting", () => {
  it("lists matches top to bottom as the transcript shows them, in what was said and in its English", () => {
    expect(findMatches(meeting, "budget")).toEqual([
      { id: 2, field: "english", start: 27, end: 33 },
      { id: 3, field: "text", start: 0, end: 6 },
      { id: 3, field: "text", start: 21, end: 27 },
    ]);
    expect(findMatches(meeting, "الفاتورة")).toEqual([{ id: 2, field: "text", start: 5, end: 13 }]);
    expect(findMatches(meeting, "sheet").map((match) => [match.id, match.field])).toEqual([
      [1, "text"],
      [1, "english"],
    ]);
  });

  it("ignores spaces around what was typed, and finds nothing for blanks alone", () => {
    expect(findMatches(meeting, "  budget ")).toEqual(findMatches(meeting, "budget"));
    expect(findMatches(meeting, "   ")).toEqual([]);
    expect(findMatches(meeting, "")).toEqual([]);
    expect(findMatches([], "budget")).toEqual([]);
  });

  it("counts two lines that say the same thing as two matches, and lines said together in the order they came", () => {
    const same = [line(8, 40, "theek hai"), line(7, 40, "theek hai"), line(9, 44, ""), line(10, 48, "theek hai")];
    expect(findMatches(same, "theek").map((match) => match.id)).toEqual([7, 8, 10]);
  });

  it("finds every match in a transcript of thousands of lines", () => {
    const long = Array.from({ length: 4000 }, (_, at) => line(at, at * 3, at % 10 === 0 ? `invoice ${at} then the Invoice again` : `line ${at} kuch aur baat`));
    const matches = findMatches(long, "invoice");
    expect(matches).toHaveLength(800);
    expect(matches[0]).toEqual({ id: 0, field: "text", start: 0, end: 7 });
    expect(matches.at(-1)?.id).toBe(3990);
  });

  it("steps to the next and the previous match and goes round at either end", () => {
    expect(stepMatch(0, 3, 1)).toBe(1);
    expect(stepMatch(2, 3, 1)).toBe(0);
    expect(stepMatch(0, 3, -1)).toBe(2);
    expect(stepMatch(1, 3, -1)).toBe(0);
    expect(stepMatch(0, 1, 1)).toBe(0);
    expect(stepMatch(-1, 3, 1)).toBe(0);
  });

  it("has nowhere to step with no matches", () => {
    expect(stepMatch(0, 0, 1)).toBe(-1);
    expect(stepMatch(-1, 0, -1)).toBe(-1);
  });

  it("visits every match once on the way round", () => {
    const matches = findMatches(meeting, "budget");
    const visited: number[] = [];
    for (let at = 0, steps = 0; steps < matches.length; at = stepMatch(at, matches.length, 1), steps++) visited.push(at);
    expect(visited).toEqual([0, 1, 2]);
  });

  it("starts at the first match on or below the line at the top of the view", () => {
    const lines = [...meeting, line(4, 30, "nothing here")];
    const matches = findMatches(lines, "budget");
    expect(firstMatchFrom(matches, lines, null)).toBe(0);
    expect(firstMatchFrom(matches, lines, 1)).toBe(0);
    expect(firstMatchFrom(matches, lines, 3)).toBe(1);
    expect(firstMatchFrom(matches, lines, 4)).toBe(2);
    expect(firstMatchFrom(matches, lines, 99)).toBe(0);
    expect(firstMatchFrom([], lines, 3)).toBe(-1);
  });

  it("stays on the same match when a new line arrives while searching", () => {
    const before = findMatches(meeting, "budget");
    const after = findMatches([...meeting, line(0, 1, "budget first")], "budget");
    expect(sameMatch(after, before[1], 1)).toBe(2);
    expect(after[2]).toEqual(before[1]);
  });

  it("moves to the nearest match left when the one it was on is gone", () => {
    const matches = findMatches(meeting, "budget");
    const gone = { id: 50, field: "text" as const, start: 0, end: 6 };
    expect(sameMatch(matches, gone, 7)).toBe(2);
    expect(sameMatch(matches, gone, -1)).toBe(0);
    expect(sameMatch(matches, undefined, 1)).toBe(1);
    expect(sameMatch([], gone, 0)).toBe(-1);
  });

  it("knows which of a line's highlighted stretches is the current one", () => {
    const matches = findMatches(meeting, "budget");
    expect([0, 1, 2].map((at) => placeInLine(matches, at))).toEqual([0, 0, 1]);
    expect(placeInLine(matches, 7)).toBe(-1);
  });
});

describe("a note's stamp in the transcript", () => {
  const talk = [line(1, 0, "salaam", undefined, 10), line(2, 10, "kal tak", undefined, 25), line(4, 40, "theek hai", undefined, 70), line(3, 25, "budget", undefined, 40)];

  it("points at the line being said at that time", () => {
    expect(lineAt(talk, 13)?.id).toBe(2);
    expect(lineAt(talk, 25)?.id).toBe(3);
    expect(lineAt(talk, 5000)?.id).toBe(4);
  });

  it("points at the first line for a time before anyone spoke, and at nothing in an empty meeting", () => {
    expect(lineAt([line(5, 30, "late start")], 2)?.id).toBe(5);
    expect(lineAt([], 12)).toBeNull();
  });

  it("plays from the stamp to the end of the line being said twenty seconds later", () => {
    expect(clipFrom(talk, 12)).toEqual({ start: 12, end: 40 });
    expect(clipFrom(talk, 12, 5)).toEqual({ start: 12, end: 25 });
    expect(clipFrom(talk, -3)).toEqual({ start: 0, end: 25 });
  });

  it("plays to the end of the meeting when less than that is left, and nothing past the end", () => {
    expect(clipFrom(talk, 60)).toEqual({ start: 60, end: 70 });
    expect(clipFrom(talk, 70)).toBeNull();
    expect(clipFrom(talk, 4000)).toBeNull();
    expect(clipFrom([], 0)).toBeNull();
  });
});

describe("results from the meeting being recorded", () => {
  const names = { "them-0": "Rania Haddad" };
  const live = "2026-12-10 Souq stall planning";

  it("marks the match the way the core does and cuts a long line to twelve words around it", () => {
    const long = "one two three four five six seven eight nine ten budget twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty";
    expect(snippetOf(long, occurrences(long, "budget"))).toBe("six seven eight nine ten \u0002budget\u0003 twelve thirteen fourteen fifteen sixteen seventeen");
    expect(snippetOf(long, occurrences(long, "twenty"))).toBe("nine ten budget twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen \u0002twenty\u0003");
    expect(snippetOf(long, occurrences(long, "one"))).toBe("\u0002one\u0003 two three four five six seven eight nine ten budget twelve");
  });

  it("keeps a short line whole, with every match marked", () => {
    expect(snippetOf("the seed swap is on Friday", occurrences("the seed swap is on Friday", "seed swap"))).toBe("the \u0002seed swap\u0003 is on Friday");
    expect(snippetOf("kal kal tak", occurrences("kal kal tak", "KAL"))).toBe("\u0002kal\u0003 \u0002kal\u0003 tak");
    expect(snippetOf("أرسل الفاتورة غدا", occurrences("أرسل الفاتورة غدا", "الفاتورة"))).toBe("أرسل \u0002الفاتورة\u0003 غدا");
  });

  it("gives the newest line first, with the speaker's name and the time it was said", () => {
    const hits = liveHits(live, meeting, names, "budget");
    expect(hits).toEqual([
      { meeting: live, entry_id: 3, key: "them-0", speaker: "Rania Haddad", start: 20, field: "text", snippet: "\u0002Budget\u0003 is tight, the \u0002budget\u0003 moved" },
      { meeting: live, entry_id: 2, key: "them-0", speaker: "Rania Haddad", start: 12, field: "english", snippet: "Send the invoice tomorrow, \u0002budget\u0003 allowing" },
    ]);
  });

  it("gives a line found in what was said and in its English as two results, and an unnamed speaker no name", () => {
    const hits = liveHits(live, meeting, {}, "sheet");
    expect(hits.map((found) => [found.entry_id, found.field, found.speaker])).toEqual([
      [1, "text", ""],
      [1, "english", ""],
    ]);
  });

  it("gives nothing for a blank search or before anyone has spoken", () => {
    expect(liveHits(live, meeting, names, "  ")).toEqual([]);
    expect(liveHits(live, [], names, "budget")).toEqual([]);
    expect(liveHits(live, meeting, names, "zzz")).toEqual([]);
  });

  it("joins the core's results as one meeting's group", () => {
    const groups = groupHits([...liveHits(live, meeting, names, "budget"), hit("2026-11-20 Marta garden planning", 9, "\u0002budget\u0003: two beds")]);
    expect(groups.map((group) => [group.meeting, group.hits.length])).toEqual([
      [live, 2],
      ["2026-11-20 Marta garden planning", 1],
    ]);
  });
});
