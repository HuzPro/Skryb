/**
 * Enough Markdown to show a meeting's summary: headings, lists, bold, italic, code and paragraphs.
 * ponytail: no tables, links, quotes or fenced code; those show as the text they are. Add a library when a summary needs them.
 */

export interface Span {
  text: string;
  style?: "bold" | "italic" | "code";
}

export interface ListItem {
  /** How far it is indented under the item above: 0, 1 or 2. */
  depth: number;
  /** "1." as written for a numbered item; null for a bullet. */
  number: string | null;
  spans: Span[];
}

export type Block =
  | { kind: "heading"; level: number; spans: Span[] }
  | { kind: "paragraph"; spans: Span[] }
  | { kind: "list"; items: ListItem[] }
  | { kind: "rule" };

const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const ITEM = /^(\s*)(?:[-*+]|(\d+[.)]))\s+(.*)$/;
const RULE = /^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/;
const INLINE = /(\*\*[^*]+\*\*|__[^_]+__|`[^`]+`|\*[^*\s][^*]*\*)/;

export function inlineSpans(text: string): Span[] {
  // Split on one captured group: the odd pieces are the styled ones, the even ones the text between.
  return text
    .split(INLINE)
    .map((piece, at): Span => {
      if (at % 2 === 0) return { text: piece };
      if (/^(\*\*|__)/.test(piece)) return { text: piece.slice(2, -2), style: "bold" };
      return { text: piece.slice(1, -1), style: piece.startsWith("`") ? "code" : "italic" };
    })
    .filter((span) => span.text);
}

export function markdownBlocks(text: string): Block[] {
  const blocks: Block[] = [];
  // Lines of one paragraph or one list item, still to be joined.
  let open: { lines: string[]; item?: Omit<ListItem, "spans"> } | null = null;
  const close = () => {
    if (!open) return;
    const spans = inlineSpans(open.lines.join(" "));
    const last = blocks.at(-1);
    if (!open.item) blocks.push({ kind: "paragraph", spans });
    else if (last?.kind === "list") last.items.push({ ...open.item, spans });
    else blocks.push({ kind: "list", items: [{ ...open.item, spans }] });
    open = null;
  };
  for (const line of text.split(/\r?\n/)) {
    const heading = HEADING.exec(line);
    const item = ITEM.exec(line);
    if (!line.trim()) close();
    else if (RULE.test(line)) {
      close();
      blocks.push({ kind: "rule" });
    } else if (heading) {
      close();
      blocks.push({ kind: "heading", level: (heading[1] ?? "#").length, spans: inlineSpans(heading[2] ?? "") });
    } else if (item) {
      close();
      open = { lines: [item[3] ?? ""], item: { depth: Math.min(2, Math.floor((item[1] ?? "").replace(/\t/g, "  ").length / 2)), number: item[2] ?? null } };
    } else if (open) open.lines.push(line.trim());
    else open = { lines: [line.trim()] };
  }
  close();
  return blocks;
}
