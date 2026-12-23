import { useQueryClient } from "@tanstack/react-query";
import { ArrowRight, Check as CheckIcon, LoaderCircle, Pencil, Plus, Trash2, Undo2, X } from "lucide-react";
import { useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { Card, InlineError, PageBody, PageTitle, Row, Section, TwoColumnGrid } from "../components/parts";
import { Badge } from "../components/ui/badge";
import { Button } from "../components/ui/button";
import { Input } from "../components/ui/input";
import { Select } from "../components/ui/select";
import { Switch } from "../components/ui/switch";
import { api, errorText } from "../lib/api";
import { useDictionaryStore, useSyncedDraft, type DictionarySave } from "../lib/store";
import type { Dictionary, DictionaryRule, LiteralRule, Suggestion, Term } from "../lib/types";
import { cn } from "../lib/utils";
import { count } from "./home";

// The master switch above these turns them all off together. A row each of words, then punctuation, then commands.
const OPTIONS: { key: keyof Dictionary["options"]; title: string; description: string }[] = [
  { key: "remove_fillers", title: "Remove ums and uhs", description: "Repeats like “the the” go too." },
  { key: "numbers", title: "Numbers as digits", description: "“Twenty five” becomes 25." },
  { key: "texting_shortcuts", title: "Texting words", description: "No full stop before or after idk, lmk or asap." },
  { key: "trailing_off", title: "Dots when you trail off", description: "Like “take the... I mean”." },
  { key: "spoken_commands", title: "Spoken punctuation", description: "Say “new line” or “period” and Skryb types it." },
];

const KINDS = [
  { value: "literal", label: "Words" },
  { value: "regex", label: "Pattern" },
];

function edgeWhitespace(text: string): [string, string] {
  return [text.slice(0, text.length - text.trimStart().length), text.slice(text.trimEnd().length)];
}

/** "a, b" -> ["a", "b"]: the one space after a comma separates; every other space stays on the alias beside it and glues
 * that alias to the neighbouring text, so "link. , link" keeps "link. ".
 * A comma at the very start or end of the box belongs to the alias, so ", underscore" also swallows the comma before it. */
export function splitAliases(spoken: string): string[] {
  const [left, right] = edgeWhitespace(spoken);
  const text = spoken.trim();
  const head = /^(?:,\s*)*/.exec(text)?.[0] ?? "";
  const tail = /(?:\s*,)*$/.exec(text.slice(head.length))?.[0] ?? "";
  const aliases = text
    .slice(head.length, text.length - tail.length)
    .split(",")
    .map((alias, at) => (at > 0 && alias.startsWith(" ") ? alias.slice(1) : alias))
    .filter((alias) => alias.trim());
  const last = aliases.length - 1;
  return aliases.map((alias, at) => (at === 0 ? left + head : "") + alias + (at === last ? tail + right : ""));
}

export function joinAliases(aliases: string[]): string {
  return aliases.join(", ");
}

function shown(source: string): string {
  return source === source.trim() ? source : `"${source}"`;
}

export function duplicateAlias(rules: DictionaryRule[], candidate: DictionaryRule, ignoredIndex: number): boolean {
  if (candidate.kind !== "literal") return false;
  const aliases = new Set(candidate.spoken.map((alias) => alias.trim()));
  return rules.some((rule, index) => index !== ignoredIndex && rule.kind === "literal" && rule.spoken.some((alias) => aliases.has(alias.trim())));
}

interface Editor {
  kind: "literal" | "regex";
  spoken: string;
  replacement: string;
  case_sensitive: boolean;
  whole_words: boolean;
  phonetic: boolean;
}

const EMPTY_EDITOR: Editor = { kind: "literal", spoken: "", replacement: "", case_sensitive: false, whole_words: true, phonetic: false };

function editorFor(rule: DictionaryRule): Editor {
  if (rule.kind === "regex") return { ...EMPTY_EDITOR, kind: "regex", spoken: rule.pattern, replacement: rule.replacement, whole_words: false };
  return { kind: "literal", spoken: joinAliases(rule.spoken), replacement: rule.replacement, case_sensitive: rule.case_sensitive, whole_words: rule.whole_words, phonetic: rule.phonetic };
}

function ruleFrom(editor: Editor, original: DictionaryRule | undefined): DictionaryRule | string {
  if (!editor.spoken.trim()) return "Fill in what you say first.";
  if (editor.kind === "regex") return { kind: "regex", pattern: editor.spoken, replacement: editor.replacement, enabled: original?.enabled ?? true };
  const spoken = splitAliases(editor.spoken);
  if (!spoken.length) return "Fill in what you say first.";
  const rule: LiteralRule = {
    kind: "literal",
    spoken,
    replacement: editor.replacement,
    case_sensitive: editor.case_sensitive,
    whole_words: editor.whole_words,
    phonetic: editor.phonetic,
    enabled: original?.enabled ?? true,
  };
  return rule;
}

interface TermEditor {
  written: string;
  note: string;
  heard: string;
  phonetic: boolean;
}

const EMPTY_TERM: TermEditor = { written: "", note: "", heard: "", phonetic: false };

function termEditorFor(term: Term): TermEditor {
  return { written: term.written, note: term.note, heard: term.heard_as.join(", "), phonetic: term.phonetic };
}

/** The entry as typed: trimmed, its heard-as spellings split on commas, without repeats or its own spelling. */
export function termFrom(editor: TermEditor): Term {
  const written = editor.written.trim();
  const seen = new Set([written.toLowerCase()]);
  const heard_as = editor.heard.split(",").map((spelling) => spelling.trim()).filter((spelling) => {
    const key = spelling.toLowerCase();
    if (!spelling || seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  return { written, note: editor.note.trim().replace(/\s+/g, " "), heard_as, phonetic: editor.phonetic };
}

/** The entries of a pasted list, one a line, with a table's columns in the order of the boxes. Null when it is a single entry. */
export function pastedTerms(text: string): Term[] | null {
  const lines = text.split(/[\r\n]+/).filter((line) => line.trim());
  // One comma can belong to a name, like “Acme, Inc.”.
  const rows = lines.length === 1 && text.split(",").length > 2 ? text.split(",") : lines;
  const terms = rows
    .map((row) => row.split("\t"))
    .map(([written = "", note = "", heard = ""]) => termFrom({ written, note, heard, phonetic: false }))
    .filter((term) => term.written);
  return terms.length > 1 ? terms : null;
}

/** Optimistically apply an accepted suggestion, matching the core: add to the entry's heard-as, or create a new entry. */
export function applyAcceptedSuggestion(people: Term[], suggestion: Suggestion): Term[] {
  const target = suggestion.written.toLowerCase();
  const heard = suggestion.heard.toLowerCase();
  if (people.some((term) => term.written.toLowerCase() === target)) {
    return people.map((term) =>
      term.written.toLowerCase() === target && !term.heard_as.some((spelling) => spelling.toLowerCase() === heard)
        ? { ...term, heard_as: [...term.heard_as, suggestion.heard] }
        : term,
    );
  }
  return [...people, { written: suggestion.written, note: "", heard_as: [suggestion.heard], phonetic: false }];
}

/** Why *candidate* can't join *terms* (ignoring the one at *ignoredIndex*), or "" when it can. The core checks the same on save. */
export function termProblem(terms: Term[], candidate: Term, ignoredIndex: number): string {
  if (!candidate.written) return "Fill in the right spelling first.";
  const others = terms.filter((_, index) => index !== ignoredIndex);
  const key = (text: string) => text.toLowerCase();
  if (others.some((term) => key(term.written) === key(candidate.written))) return `“${candidate.written}” is already in the list.`;
  for (const spelling of candidate.heard_as) {
    if (others.some((term) => key(term.written) === key(spelling))) return `“${spelling}” has its own line in the list, so it can't become “${candidate.written}”.`;
    const owner = others.find((term) => term.heard_as.some((other) => key(other) === key(spelling)));
    if (owner) return `“${spelling}” already becomes “${owner.written}”.`;
  }
  const taken = others.find((term) => term.heard_as.some((spelling) => key(spelling) === key(candidate.written)));
  return taken ? `“${candidate.written}” already becomes “${taken.written}”. Take it off that line first.` : "";
}

function Check({ label, checked, disabled, onChange }: { label: string; checked: boolean; disabled?: boolean; onChange: (checked: boolean) => void }) {
  return (
    <label className="flex items-center gap-1.5 text-[12.5px] has-disabled:opacity-50">
      <input type="checkbox" className="size-3.5 accent-primary" checked={checked} disabled={disabled} onChange={(event) => onChange(event.target.checked)} />
      {label}
    </label>
  );
}

function RuleEditor({ editor, onChange, children }: { editor: Editor; onChange: (editor: Editor) => void; children: ReactNode }) {
  const literal = editor.kind === "literal";
  return (
    <div className="flex flex-col gap-2">
      <div className="grid grid-cols-[minmax(0,1fr)_16px_minmax(0,1fr)_108px] items-center gap-2">
        <Input
          aria-label="When I say"
          placeholder={literal ? "When I say, e.g. my email" : "Pattern, e.g. \\bteh\\b"}
          value={editor.spoken}
          onChange={(event) => onChange({ ...editor, spoken: event.target.value })}
        />
        <ArrowRight className="size-3.5 text-muted-foreground" />
        <Input aria-label="Type this" placeholder="Type this, e.g. sam@example.com" value={editor.replacement} onChange={(event) => onChange({ ...editor, replacement: event.target.value })} />
        <Select label="Words or pattern" value={editor.kind} options={KINDS} onChange={(kind) => onChange({ ...editor, kind: kind as Editor["kind"] })} />
      </div>
      <div className="flex items-center gap-4">
        <Check label="Match capitals" checked={literal && editor.case_sensitive} disabled={!literal} onChange={(case_sensitive) => onChange({ ...editor, case_sensitive })} />
        <Check label="Whole words only" checked={literal && editor.whole_words} disabled={!literal} onChange={(whole_words) => onChange({ ...editor, whole_words })} />
        <Check label="Words that sound like it too" checked={literal && editor.phonetic} disabled={!literal} onChange={(phonetic) => onChange({ ...editor, phonetic })} />
        <span className="ml-auto flex gap-2">{children}</span>
      </div>
    </div>
  );
}

function TermFields({ editor, onChange, onPasteList, children }: { editor: TermEditor; onChange: (editor: TermEditor) => void; onPasteList?: (terms: Term[]) => void; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-2">
      <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)_minmax(0,1fr)] items-center gap-2">
        <Input
          aria-label="Right spelling"
          placeholder="Right spelling, e.g. Skryb"
          value={editor.written}
          onChange={(event) => onChange({ ...editor, written: event.target.value })}
          onPaste={(event) => {
            const list = onPasteList && pastedTerms(event.clipboardData.getData("text"));
            if (!list) return;
            event.preventDefault();
            onPasteList(list);
          }}
        />
        <Input aria-label="What it is" placeholder="What it is, e.g. my app" value={editor.note} onChange={(event) => onChange({ ...editor, note: event.target.value })} />
        <Input aria-label="Comes out as" placeholder="Comes out as, e.g. scribe" value={editor.heard} onChange={(event) => onChange({ ...editor, heard: event.target.value })} />
      </div>
      <div className="flex items-center gap-4">
        <Check label="Fix words that sound like it too" checked={editor.phonetic} onChange={(phonetic) => onChange({ ...editor, phonetic })} />
        <span className="ml-auto flex gap-2">{children}</span>
      </div>
    </div>
  );
}

function SuggestionRow({ suggestion, onAccept, onDismiss }: { suggestion: Suggestion; onAccept: () => void; onDismiss: () => void }) {
  return (
    <div className="flex items-center gap-2 border-b bg-primary/5 px-4 py-2">
      <span className="min-w-0 flex-1 truncate text-[13px]">
        Always write “{suggestion.heard}” as <span className="font-medium">{suggestion.written}</span>?
      </span>
      <span className="text-[12px] text-muted-foreground">{suggestion.times === 1 ? "You fixed this once" : `You fixed this ${suggestion.times} times`}</span>
      <Button size="sm" onClick={onAccept}>
        <CheckIcon />
        Yes
      </Button>
      <Button variant="ghost" size="icon" aria-label="No" title="No" onClick={onDismiss}>
        <X />
      </Button>
    </div>
  );
}

/** A quiet word on the dictionary's own saving, and what went wrong when a save didn't work. */
export function SaveCue({ save, onRetry }: { save: DictionarySave; onRetry: () => void }) {
  if (save.state === "saving") {
    return (
      <span className="flex items-center gap-1.5 text-[12.5px] text-muted-foreground">
        <LoaderCircle className="size-3.5 animate-spin" />
        Saving…
      </span>
    );
  }
  if (save.state === "saved") {
    return (
      <span className="flex items-center gap-1.5 text-[12.5px] text-muted-foreground">
        <CheckIcon className="size-3.5" />
        Saved
      </span>
    );
  }
  if (save.state === "failed") {
    return (
      <span role="alert" className="selectable flex min-w-0 items-center gap-2 text-[12.5px] text-destructive">
        <span className="min-w-0">{save.error}</span>
        {save.retry ? (
          <Button size="sm" variant="outline" onClick={onRetry}>
            Try again
          </Button>
        ) : null}
      </span>
    );
  }
  return null;
}

/** The list shows the newest rule first; the saved order, which rules apply in, stays oldest first. */
export function newestFirst<T>(rules: T[]): { rule: T; index: number }[] {
  return rules.map((rule, index) => ({ rule, index })).reverse();
}

/** The list as shown: a row that was just deleted keeps its place until it has folded away. */
export function withLeaving<T>(items: T[], leaving: { item: T; index: number } | null): T[] {
  if (!leaving) return items;
  const shown = [...items];
  shown.splice(Math.min(leaving.index, shown.length), 0, leaving.item);
  return shown;
}

/** A longer list changes at once, as every row under a folding one is drawn again on each frame: 60 frames a second with 100 rows in each list, about 20 with 300 (drawn without a graphics card). */
const FOLD_UP_TO = 100;

/**
 * A list whose rows fold away when deleted and grow back when Undo restores one (`.fold` in index.css).
 * The deleted row has already left the dictionary; only the page keeps it, in its place, until it has folded.
 */
function useFoldingRows<T extends object>(items: T[]) {
  const [moving, setMoving] = useState<{ item: T; index: number; out: boolean } | null>(null);
  const row = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!moving) return;
    let live = true;
    // Undo took the focus with it when it went; it lands on the row that came back.
    if (!moving.out) row.current?.querySelector<HTMLElement>("button[aria-label^='Delete']")?.focus();
    void Promise.allSettled(row.current?.getAnimations().map((animation) => animation.finished) ?? []).then(() => live && setMoving(null));
    return () => {
      live = false;
    };
  }, [moving]);
  return {
    shown: newestFirst(withLeaving(items, moving?.out ? moving : null)),
    leave: (item: T, index: number) => setMoving(items.length <= FOLD_UP_TO ? { item, index, out: true } : null),
    comeBack: (item: T) => setMoving(items.length <= FOLD_UP_TO ? { item, index: 0, out: false } : null),
    rowProps: (item: T) => (item === moving?.item ? { ref: row, inert: moving.out, "data-removing": moving.out || undefined, "data-restored": !moving.out || undefined } : {}),
  };
}

const onVisibility = (changed: () => void) => {
  document.addEventListener("visibilitychange", changed);
  return () => document.removeEventListener("visibilitychange", changed);
};

/** Clears `undo` after `ms` of time it wasn't `paused` for. Each new undo gets the whole `ms`. */
function useUndoTimeout<T>(undo: T | null, setUndo: (value: null) => void, paused: boolean, ms = 5000) {
  const left = useRef(ms);
  const owner = useRef<T | null>(null);
  useEffect(() => {
    if (!undo) return;
    if (owner.current !== undo) {
      owner.current = undo;
      left.current = ms;
    }
    if (paused) return;
    const started = Date.now();
    const timer = setTimeout(() => setUndo(null), left.current);
    return () => {
      clearTimeout(timer);
      left.current -= Date.now() - started;
    };
  }, [undo, paused, ms, setUndo]);
}

const EMPTY: never[] = [];

export function DictionaryPage() {
  const { dictionary, dispatchDictionary, flushDictionary, dictionarySave } = useDictionaryStore();
  const client = useQueryClient();
  const failed = useSyncedDraft<Dictionary>("dictionary", "/api/dictionary", dispatchDictionary);
  const [adding, setAdding] = useState<Editor>(EMPTY_EDITOR);
  const [editing, setEditing] = useState<{ target: DictionaryRule; editor: Editor } | null>(null);
  const [addingTerm, setAddingTerm] = useState<TermEditor>(EMPTY_TERM);
  const [editingTerm, setEditingTerm] = useState<{ target: Term; editor: TermEditor } | null>(null);
  const [undo, setUndo] = useState<{ label: string; restore: () => void } | null>(null);
  const [error, setError] = useState("");
  const [termError, setTermError] = useState("");

  const [undoHeld, setUndoHeld] = useState({ hover: false, focus: false });
  const hidden = useSyncExternalStore(onVisibility, () => document.hidden);
  // Undo waits while it is pointed at or focused, and while the page is hidden. Minimising the window does not hide the page, so there it runs out as usual.
  useUndoTimeout(undo, setUndo, undoHeld.hover || undoHeld.focus || hidden);
  const termRows = useFoldingRows<Term>(dictionary?.draft.people ?? EMPTY);
  const ruleRows = useFoldingRows<DictionaryRule>(dictionary?.draft.rules ?? EMPTY);

  const draft = dictionary?.draft;
  if (!draft) return <PageBody><PageTitle title="Dictionary" />{failed ? <InlineError>Couldn't load your dictionary.</InlineError> : null}</PageBody>;

  const cleanupOn = draft.options.cleanup;
  const setOption = (key: keyof Dictionary["options"], on: boolean) =>
    dispatchDictionary({ type: "edit", update: (current) => ({ ...current, options: { ...current.options, [key]: on } }) });
  const editRules = (update: (rules: DictionaryRule[]) => DictionaryRule[]) =>
    dispatchDictionary({ type: "edit", update: (current) => ({ ...current, rules: update(current.rules) }) });
  /**
   * Adding or changing an entry saves it at once, after anything still waiting, so one the core refuses (a regex
   * it can't read) takes nothing else back with it and stays in its box to fix.
   */
  const saveNow = async (change: () => void): Promise<string> => {
    await flushDictionary();
    change();
    return flushDictionary();
  };
  const place = async (editor: Editor, index: number): Promise<boolean> => {
    const rule = ruleFrom(editor, draft.rules[index]);
    if (typeof rule === "string") return setError(rule), false;
    if (duplicateAlias(draft.rules, rule, index)) return setError("You already have a replacement for one of those words."), false;
    const problem = await saveNow(() =>
      editRules((rules) => (index < rules.length ? rules.map((other, at) => (at === index ? rule : other)) : [...rules, rule])),
    );
    setError(problem);
    return !problem;
  };
  const editTerms = (update: (people: Term[]) => Term[]) =>
    dispatchDictionary({ type: "edit", update: (current) => ({ ...current, people: update(current.people) }) });
  const placeTerm = async (editor: TermEditor, index: number): Promise<boolean> => {
    const term = termFrom(editor);
    const invalid = termProblem(draft.people, term, index);
    if (invalid) return setTermError(invalid), false;
    const problem = await saveNow(() => editTerms((people) => (index < people.length ? people.map((other, at) => (at === index ? term : other)) : [...people, term])));
    setTermError(problem);
    return !problem;
  };
  const addTerms = async (pasted: Term[]) => {
    const people = [...draft.people];
    const problems = pasted.map((term) => {
      const problem = termProblem(people, term, -1);
      if (!problem) people.push(term);
      return problem;
    }).filter(Boolean);
    const added = new Set(people.slice(draft.people.length));
    const refused = added.size ? await saveNow(() => editTerms((current) => [...current, ...added])) : "";
    setTermError(refused || (problems.length ? `Left out ${problems.length}. ${problems[0]}` : ""));
    if (added.size && !refused) {
      setUndo({ label: `Added ${count(added.size, "name", "names")}`, restore: () => editTerms((current) => current.filter((term) => !added.has(term))) });
    }
  };
  const deleteTerm = (term: Term) => {
    const index = draft.people.indexOf(term);
    if (editingTerm?.target === term) setEditingTerm(null);
    editTerms((people) => people.filter((other) => other !== term));
    termRows.leave(term, index);
    setUndo({
      label: `Deleted “${term.written}”`,
      restore: () => {
        editTerms((people) => {
          const next = [...people];
          next.splice(Math.min(index, next.length), 0, term);
          return next;
        });
        termRows.comeBack(term);
      },
    });
  };
  const deleteRule = (rule: DictionaryRule) => {
    const index = draft.rules.indexOf(rule);
    if (editing?.target === rule) setEditing(null);
    editRules((rules) => rules.filter((other) => other !== rule));
    ruleRows.leave(rule, index);
    const label = rule.kind === "literal" ? rule.spoken[0] ?? rule.replacement : rule.pattern;
    setUndo({
      label: `Deleted “${label}”`,
      restore: () => {
        editRules((rules) => {
          const next = [...rules];
          next.splice(Math.min(index, next.length), 0, rule);
          return next;
        });
        ruleRows.comeBack(rule);
      },
    });
  };
  /** Settled by the core itself, after any change still on its way there, so neither undoes the other. */
  const settle = async (request: () => Promise<void>, change: (current: Dictionary) => Dictionary) => {
    try {
      await flushDictionary();
      await request();
      const fresh = await api.get<Dictionary>("/api/dictionary");
      dispatchDictionary({ type: "edit", update: (current) => ({ ...change(current), suggestions: fresh.suggestions }) });
      dispatchDictionary({ type: "loaded", value: fresh });
      client.setQueryData(["dictionary"], fresh);
    } catch (failure) {
      setTermError(errorText(failure));
    }
  };
  const path = (suggestion: Suggestion) => `/api/people/suggestions/${encodeURIComponent(suggestion.heard)}`;
  const accept = (suggestion: Suggestion) =>
    settle(() => api.post(`${path(suggestion)}/accept`), (current) => ({
      ...current,
      people: applyAcceptedSuggestion(current.people, suggestion),
    }));
  const dismiss = (suggestion: Suggestion) => settle(() => api.del(path(suggestion)), (current) => current);

  return (
    <PageBody>
      <PageTitle title="Dictionary">
        <div className="flex items-center gap-3">
          {/* Always on the page, so a screen reader hears the words arrive in it. */}
          <span
            role="status"
            className="flex items-center gap-2 text-[12.5px] text-muted-foreground"
            onPointerEnter={() => setUndoHeld((held) => ({ ...held, hover: true }))}
            onPointerLeave={() => setUndoHeld((held) => ({ ...held, hover: false }))}
            onFocus={() => setUndoHeld((held) => ({ ...held, focus: true }))}
            onBlur={(event) => {
              if (!event.currentTarget.contains(event.relatedTarget)) setUndoHeld((held) => ({ ...held, focus: false }));
            }}
          >
            {undo ? (
              <>
                <span>{undo.label}</span>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => {
                    undo.restore();
                    setUndo(null);
                    setUndoHeld({ hover: false, focus: false });
                  }}
                >
                  <Undo2 />
                  Undo
                </Button>
              </>
            ) : null}
          </span>
          <SaveCue save={dictionarySave} onRetry={() => void flushDictionary()} />
        </div>
      </PageTitle>
      <Section title="Clean-up">
        <Card className="grid @min-[960px]:grid-cols-2">
          <div className="@min-[960px]:col-span-2">
            <Row
              title="Clean up dictation"
              description="Makes what you say read the way you'd type it. Your own words below always apply."
            >
              <Switch aria-label="Clean up dictation" checked={cleanupOn} onCheckedChange={(on) => setOption("cleanup", on)} />
            </Row>
          </div>
          {OPTIONS.map(({ key, title, description }, idx) => (
            <div key={key} className={cn("border-t", idx % 2 === 1 && "@min-[960px]:border-l")}>
              {/* Dimmed inside the cell, so the dividing lines keep their strength. */}
              <div className={cn("transition-opacity", !cleanupOn && "opacity-50")}>
                <Row title={title} description={description}>
                  <Switch
                    aria-label={title}
                    className="disabled:opacity-100"
                    disabled={!cleanupOn}
                    checked={draft.options[key]}
                    onCheckedChange={(on) => setOption(key, on)}
                  />
                </Row>
              </div>
            </div>
          ))}
          {OPTIONS.length % 2 ? <div aria-hidden className="hidden border-t border-l @min-[960px]:block" /> : null}
        </Card>
      </Section>

      <TwoColumnGrid>
      <Section
        title="Names and spellings"
        note="Names and words Skryb should spell right. Paste a list to add many at once. If one comes out wrong in your text, select it and say it again."
      >
        {/* Clipped, so a tinted first or last row keeps the card's round corners. Each row draws its own line above it, so the line folds away with the row. */}
        <Card className="overflow-hidden">
          {draft.suggestions.map((suggestion) => (
            <SuggestionRow key={suggestion.heard} suggestion={suggestion} onAccept={() => void accept(suggestion)} onDismiss={() => void dismiss(suggestion)} />
          ))}
          <form
            className="px-4 py-3"
            onSubmit={async (event) => {
              event.preventDefault();
              if (await placeTerm(addingTerm, draft.people.length)) setAddingTerm(EMPTY_TERM);
            }}
          >
            <TermFields editor={addingTerm} onChange={setAddingTerm} onPasteList={(terms) => void addTerms(terms)}>
              <Button type="submit" size="sm" disabled={!addingTerm.written.trim()}>
                <Plus />
                Add
              </Button>
            </TermFields>
            {termError && !editingTerm ? <InlineError>{termError}</InlineError> : null}
          </form>
          {termRows.shown.length ? (
            termRows.shown.map(({ rule: term, index }) => (
              <div key={`term-${term.written}-${index}`} className="fold" {...termRows.rowProps(term)}>
              <div>
              {editingTerm?.target === term ? (
                <div className="border-t bg-muted/40 px-4 py-3">
                  <TermFields editor={editingTerm.editor} onChange={(editor) => setEditingTerm({ target: term, editor })}>
                    <Button size="sm" variant="ghost" onClick={() => (setEditingTerm(null), setTermError(""))}>
                      Cancel
                    </Button>
                    <Button
                      size="sm"
                      onClick={async () => {
                        const liveIndex = draft.people.indexOf(term);
                        if (liveIndex < 0) return setEditingTerm(null);
                        if (await placeTerm(editingTerm.editor, liveIndex)) setEditingTerm(null);
                      }}
                    >
                      Done
                    </Button>
                  </TermFields>
                  {termError ? <InlineError>{termError}</InlineError> : null}
                </div>
              ) : (
                <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto] items-center gap-2 border-t px-4 py-2">
                  <div className="min-w-0">
                    <span className="block truncate text-[13px] font-medium">{term.written}</span>
                    {term.note ? <span className="block truncate text-[12px] text-muted-foreground">{term.note}</span> : null}
                  </div>
                  <span className="flex min-w-0 flex-wrap justify-end gap-1">
                    {term.heard_as.map((spelling) => (
                      <span key={spelling} className="chip max-w-full truncate px-1.5 py-px text-[12.5px]">
                        {spelling}
                      </span>
                    ))}
                  </span>
                  <span className="flex items-center justify-end gap-1">
                    {term.phonetic ? <Badge>And soundalikes</Badge> : null}
                    <Button variant="ghost" size="icon-sm" aria-label="Edit" onClick={() => (setEditingTerm({ target: term, editor: termEditorFor(term) }), setTermError(""))}>
                      <Pencil />
                    </Button>
                    <Button variant="ghost" size="icon-sm" aria-label="Delete" onClick={() => deleteTerm(term)}>
                      <Trash2 />
                    </Button>
                  </span>
                </div>
              )}
              </div>
              </div>
            ))
          ) : (
            <p className="border-t px-4 py-6 text-center text-[12.5px] text-muted-foreground">Nothing here yet. Add the people and products you talk about most.</p>
          )}
        </Card>
      </Section>

      <Section
        title="Replacements"
        note="Say one thing and have another typed. Put commas between different ways of saying it."
      >
        <Card className="overflow-hidden">
          <form
            className="px-4 py-3"
            onSubmit={async (event) => {
              event.preventDefault();
              if (await place(adding, draft.rules.length)) setAdding({ ...EMPTY_EDITOR, kind: adding.kind });
            }}
          >
            <RuleEditor editor={adding} onChange={setAdding}>
              <Button type="submit" size="sm" disabled={!adding.spoken.trim()}>
                <Plus />
                Add
              </Button>
            </RuleEditor>
            {error && !editing ? <InlineError>{error}</InlineError> : null}
          </form>
          {ruleRows.shown.length ? (
            ruleRows.shown.map(({ rule, index }) => (
              <div key={`rule-${rule.kind}-${rule.replacement}-${index}`} className="fold" {...ruleRows.rowProps(rule)}>
              <div>
              {editing?.target === rule ? (
                <div className="border-t bg-muted/40 px-4 py-3">
                  <RuleEditor editor={editing.editor} onChange={(editor) => setEditing({ target: rule, editor })}>
                    <Button size="sm" variant="ghost" onClick={() => (setEditing(null), setError(""))}>
                      Cancel
                    </Button>
                    <Button
                      size="sm"
                      onClick={async () => {
                        const liveIndex = draft.rules.indexOf(rule);
                        if (liveIndex < 0) return setEditing(null);
                        if (await place(editing.editor, liveIndex)) setEditing(null);
                      }}
                    >
                      Done
                    </Button>
                  </RuleEditor>
                  {error ? <InlineError>{error}</InlineError> : null}
                </div>
              ) : (
                <div className="grid grid-cols-[minmax(0,1fr)_16px_minmax(0,1fr)_auto] items-center gap-2 border-t px-4 py-2">
                  <div className="flex min-w-0 flex-wrap gap-1">
                    {rule.kind === "literal" ? (
                      rule.spoken.map((alias, at) => (
                        <span key={`${alias}-${at}`} className="chip max-w-full truncate px-1.5 py-px text-[12.5px]">
                          {shown(alias)}
                        </span>
                      ))
                    ) : (
                      <code className="chip truncate px-1.5 py-px font-mono text-[12px]">{shown(rule.pattern)}</code>
                    )}
                  </div>
                  <ArrowRight className="size-3.5 text-muted-foreground" />
                  <span className="truncate text-[13px]">{rule.replacement || <span className="text-muted-foreground">(nothing)</span>}</span>
                  <span className="flex items-center justify-end gap-1">
                    <span className="text-[11.5px] text-muted-foreground tabular-nums" title="How many times this was used">
                      {rule.fired ? `${rule.fired}×` : "never"}
                    </span>
                    {rule.kind === "regex" ? <Badge>Pattern</Badge> : null}
                    <Switch
                      aria-label="Use this"
                      className="mx-1"
                      checked={rule.enabled}
                      onCheckedChange={(enabled) => editRules((rules) => rules.map((other) => (other === rule ? { ...other, enabled } : other)))}
                    />
                    <Button variant="ghost" size="icon-sm" aria-label="Edit" onClick={() => (setEditing({ target: rule, editor: editorFor(rule) }), setError(""))}>
                      <Pencil />
                    </Button>
                    <Button variant="ghost" size="icon-sm" aria-label="Delete" onClick={() => deleteRule(rule)}>
                      <Trash2 />
                    </Button>
                  </span>
                </div>
              )}
              </div>
              </div>
            ))
          ) : (
            <p className="border-t px-4 py-6 text-center text-[12.5px] text-muted-foreground">Nothing here yet.</p>
          )}
        </Card>
      </Section>
      </TwoColumnGrid>
    </PageBody>
  );
}
