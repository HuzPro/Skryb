import { describe, expect, it } from "vitest";
import { inlineSpans, markdownBlocks } from "./markdown";

describe("a meeting's summary", () => {
  it("reads headings by their level, with or without closing hashes", () => {
    expect(markdownBlocks("# Summary\n## Decisions ##\n###### Small print")).toEqual([
      { kind: "heading", level: 1, spans: [{ text: "Summary" }] },
      { kind: "heading", level: 2, spans: [{ text: "Decisions" }] },
      { kind: "heading", level: 6, spans: [{ text: "Small print" }] },
    ]);
  });

  it("joins the lines of a paragraph and starts a new one after an empty line", () => {
    expect(markdownBlocks("Marta wants two beds\nthis season.\n\n\nRania owns the follow-up.")).toEqual([
      { kind: "paragraph", spans: [{ text: "Marta wants two beds this season." }] },
      { kind: "paragraph", spans: [{ text: "Rania owns the follow-up." }] },
    ]);
  });

  it("reads bullets, with an indented bullet as a step under the one above", () => {
    expect(markdownBlocks("- seeds\n  - tomatoes\n\t* basil\n        + far too deep\n- tools")).toEqual([
      {
        kind: "list",
        items: [
          { depth: 0, number: null, spans: [{ text: "seeds" }] },
          { depth: 1, number: null, spans: [{ text: "tomatoes" }] },
          { depth: 1, number: null, spans: [{ text: "basil" }] },
          { depth: 2, number: null, spans: [{ text: "far too deep" }] },
          { depth: 0, number: null, spans: [{ text: "tools" }] },
        ],
      },
    ]);
  });

  it("keeps the numbers of a numbered list as they were written", () => {
    const [list] = markdownBlocks("1. order the soil\n2) book the van\n10. plant");
    expect(list).toMatchObject({ kind: "list", items: [{ number: "1." }, { number: "2)" }, { number: "10." }] });
  });

  it("carries a list item over onto its next line", () => {
    expect(markdownBlocks("- a long action item\n  carried over\n- next")).toEqual([
      {
        kind: "list",
        items: [
          { depth: 0, number: null, spans: [{ text: "a long action item carried over" }] },
          { depth: 0, number: null, spans: [{ text: "next" }] },
        ],
      },
    ]);
  });

  it("ends a list at a heading or a paragraph and starts another after it", () => {
    expect(markdownBlocks("- one\n\n## Next\n- two\n\nplain words\n\n- three").map((block) => block.kind)).toEqual(["list", "heading", "list", "paragraph", "list"]);
  });

  it("reads bold, italic and code inside a line", () => {
    expect(inlineSpans("**Rania** sends the *final* sheet as `budget.xlsx`, __today__")).toEqual([
      { text: "Rania", style: "bold" },
      { text: " sends the " },
      { text: "final", style: "italic" },
      { text: " sheet as " },
      { text: "budget.xlsx", style: "code" },
      { text: ", " },
      { text: "today", style: "bold" },
    ]);
  });

  it("leaves lone asterisks and underscores as the text they are", () => {
    for (const text of ["2 * 3 * 4 = 24", "a ** b", "snake_case_name", "****", "5 stars: *"]) expect(inlineSpans(text)).toEqual([{ text }]);
    expect(inlineSpans("")).toEqual([]);
  });

  it("reads Arabic and Urdu summaries the same way", () => {
    expect(markdownBlocks("## القرارات\n- **رانيا** ترسل الفاتورة غدا\n\nنادیہ کو budget بھیجنا ہے")).toEqual([
      { kind: "heading", level: 2, spans: [{ text: "القرارات" }] },
      { kind: "list", items: [{ depth: 0, number: null, spans: [{ text: "رانيا", style: "bold" }, { text: " ترسل الفاتورة غدا" }] }] },
      { kind: "paragraph", spans: [{ text: "نادیہ کو budget بھیجنا ہے" }] },
    ]);
  });

  it("reads a rule, and a file saved with Windows line endings", () => {
    expect(markdownBlocks("# Title\r\n\r\nwords\r\n---\r\n* * *\r\n").map((block) => block.kind)).toEqual(["heading", "paragraph", "rule", "rule"]);
  });

  it("shows what it does not know, such as a table, a link or a hashtag, as the text it is", () => {
    for (const text of ["| a | b |", "[the sheet](https://example.invalid/sheet)", "#hashtag", "> quoted"]) {
      expect(markdownBlocks(text)).toEqual([{ kind: "paragraph", spans: [{ text }] }]);
    }
  });

  it("is nothing for an empty or blank file, and copes with a summary of thousands of lines", () => {
    expect(markdownBlocks("")).toEqual([]);
    expect(markdownBlocks(" \n\t\n")).toEqual([]);
    const long = Array.from({ length: 3000 }, (_, at) => (at % 3 === 0 ? `## Part ${at}` : at % 3 === 1 ? `- point ${at}` : "")).join("\n");
    expect(markdownBlocks(long)).toHaveLength(2000);
  });
});
