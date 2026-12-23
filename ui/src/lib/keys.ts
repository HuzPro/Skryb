import type { Binding } from "./types";

const MODIFIERS: Record<string, number> = {
  ctrl: 0xa2, ctrl_l: 0xa2, ctrl_r: 0xa3,
  alt: 0xa4, alt_l: 0xa4, alt_r: 0xa5,
  shift: 0xa0, shift_l: 0xa0, shift_r: 0xa1,
  cmd: 0x5b, cmd_r: 0x5c,
};
/** Mirrors `hotkeys.keys.PUNCTUATION_KEYS`: virtual-key code and the character it prints on a US layout. */
const PUNCTUATION: Record<string, [number, string]> = {
  semicolon: [0xba, ";"], equals: [0xbb, "="], comma: [0xbc, ","], minus: [0xbd, "-"],
  period: [0xbe, "."], slash: [0xbf, "/"], backtick: [0xc0, "`"], bracket_left: [0xdb, "["],
  backslash: [0xdc, "\\"], bracket_right: [0xdd, "]"], quote: [0xde, "'"],
};

const NAMED: Record<string, number> = {
  ...MODIFIERS,
  space: 0x20,
  mouse_middle: 0x04,
  mouse4: 0x05,
  mouse5: 0x06,
};
for (let n = 1; n <= 24; n++) NAMED[`f${n}`] = 0x70 + n - 1;
for (const [name, [vk]] of Object.entries(PUNCTUATION)) NAMED[name] = vk;

const MODIFIER_VKS = new Set([0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0x5b, 0x5c]);

/** Mirrors `hotkeys.keys.TYPING_VKS`: the space bar, digits and letters. */
const isTypingKey = (vk: number) => vk === 0x20 || (vk >= 0x30 && vk <= 0x39) || (vk >= 0x41 && vk <= 0x5a);

const CAPS: Record<string, string> = {
  ctrl: "Ctrl", alt: "Alt", shift: "Shift", cmd: "Win", space: "Space", esc: "Esc",
  mouse_middle: "Middle mouse", mouse4: "Mouse 4", mouse5: "Mouse 5",
  ...Object.fromEntries(Object.entries(PUNCTUATION).map(([name, [, printed]]) => [name, printed])),
};

// The Copilot key reports itself as these three keys and is often remapped
// to act as Right Ctrl, so a recording that reaches them waits for one more.
const COPILOT_KEY = "cmd+shift+f23";

/** Mirrors `hotkeys.key_parser.parse_hotkey_combo`: virtual-key codes, or throws "Unknown key: x". */
export function parseCombo(combo: string): number[] {
  return combo.toLowerCase().split("+").map((raw) => {
    const part = raw.trim();
    const named = NAMED[part];
    if (named !== undefined) return named;
    if (/^[a-z0-9]$/.test(part)) return part.toUpperCase().charCodeAt(0);
    throw new Error(`Unknown key: ${part}`);
  });
}

/** One key as its cap reads: "ctrl" -> "Ctrl", "alt_r" -> "Right Alt", "mouse4" -> "Mouse 4". */
export function keyCap(part: string): string {
  const key = part.trim().toLowerCase();
  const sided = /^(ctrl|alt|shift|cmd)_([lr])$/.exec(key);
  if (sided) return `${sided[2] === "l" ? "Left" : "Right"} ${CAPS[sided[1] ?? ""] ?? ""}`;
  if (CAPS[key]) return CAPS[key];
  if (/^f\d+$/.test(key)) return key.toUpperCase();
  if (key.length === 1) return key.toUpperCase();
  return key.charAt(0).toUpperCase() + key.slice(1);
}

export function keyCaps(combo: string): string[] {
  return combo.split("+").filter((part) => part.trim()).map(keyCap);
}

/**
 * The core reports a combination at every key press; it is complete once a key that is not a modifier joins it, the Copilot key aside.
 * One of only modifiers never gets there, so the core says when it is done: at the first one let go.
 */
export function endsOnKey(combo: string): boolean {
  const parts = combo.split("+").map((part) => part.trim().toLowerCase()).filter(Boolean);
  const last = parts.at(-1);
  return last !== undefined && !(last in MODIFIERS) && parts.join("+") !== COPILOT_KEY;
}

/** "ctrl+shift+alt+m" -> "Ctrl + Shift + Alt + M". */
export function formatCombo(combo: string): string {
  return keyCaps(combo).join(" + ");
}

/** The keys whichever way round they are written, and on whichever side of the keyboard they are. */
const plainCombo = (combo: string) =>
  combo.toLowerCase().split("+").map((part) => part.trim().replace(/_[lr]$/, "")).sort().join("+");

/** From Microsoft's own lists of shortcuts for Windows and for Word, and Google's for Docs. */
const ALREADY_USED: [who: string, uses: Record<string, string>][] = [
  ["Windows uses", {
    "cmd+h": "start its own dictation", "cmd+v": "open your clipboard history", "cmd+shift+s": "take a screenshot",
    "cmd+d": "show your desktop", "cmd+e": "open File Explorer", "cmd+r": "open the Run box", "cmd+s": "open search",
    "cmd+i": "open its settings", "cmd+period": "open the emoji panel", "cmd+space": "switch your keyboard language",
    "alt+space": "open the menu of the window you’re in", "alt+f4": "close the window you’re in", f5: "refresh the window you’re in",
  }],
  ["Word and Google Docs use", { "ctrl+alt+m": "add a comment", "ctrl+alt+c": "copy formatting", "ctrl+alt+v": "paste formatting" }],
  ["Most apps use", {
    "ctrl+c": "copy", "ctrl+x": "cut", "ctrl+v": "paste", "ctrl+z": "undo", "ctrl+a": "select everything",
    "ctrl+s": "save", "ctrl+f": "find text", "ctrl+p": "print",
  }],
];

export const CLASHES = new Map([
  // Skryb keeps the others from Windows while they are its shortcut. This one Windows acts on anyway.
  ["cmd+l", "Windows locks your PC with this, and Skryb can’t stop it."],
  ...ALREADY_USED.flatMap(([who, uses]) => Object.entries(uses).map(([keys, use]) => [plainCombo(keys), `${who} this to ${use}.`] as const)),
]);

/** What a shortcut's keys already do elsewhere, in one sentence; empty when nothing well known uses them. */
export function clashOf(combo: string): string {
  const parts = combo.split("+").map((part) => part.trim().toLowerCase());
  const onlyModifiers = parts.length > 1 && parts.every((part) => part in MODIFIERS);
  return CLASHES.get(plainCombo(combo)) ?? (onlyModifiers ? "Any longer shortcut that starts with these keys will set this off too." : "");
}

export interface BindingProblem {
  message: string;
  /** Index of the binding at fault, or -1 when the problem is the whole set. */
  index: number;
}

/** Mirrors `hotkeys.strategy.ComboMatcher`: the modifiers a shortcut starts with go down in any order. */
class ComboMatcher {
  private held: number[] = [];
  private readonly modifiers: number[];
  constructor(private readonly keys: number[]) {
    const first = keys.findIndex((key) => !MODIFIER_VKS.has(key));
    this.modifiers = first < 0 ? keys : keys.slice(0, first);
  }

  press(key: number): boolean {
    const count = this.held.length;
    if (count === this.keys.length || this.held.includes(key)) return false;
    const expected = count < this.modifiers.length ? this.modifiers : this.keys.slice(count, count + 1);
    this.held = expected.includes(key) ? [...this.held, key] : [];
    return this.held.length === this.keys.length;
  }
}

function keysThatWorkAlone(binding: Binding): number[] {
  let keys: number[];
  try {
    keys = parseCombo(binding.keys);
  } catch (error) {
    throw new Error(`${formatCombo(binding.keys)} can't be a shortcut. ${(error as Error).message}.`);
  }
  const first = keys[0];
  if (keys.length === 1 && first !== undefined && MODIFIER_VKS.has(first)) {
    throw new Error(
      `${formatCombo(binding.keys)} needs another key with it. On its own it would go off every time you press it.`,
    );
  }
  if (keys.length === 1 && first !== undefined && isTypingKey(first)) {
    throw new Error(`${formatCombo(binding.keys)} on its own would stop you typing it. Add Ctrl, Alt, Shift or Win.`);
  }
  if (new Set(keys).size !== keys.length) throw new Error(`${formatCombo(binding.keys)} has the same key in it twice.`);
  return keys;
}

function sameKeys(a: number[], b: number[]): boolean {
  const left = new Set(a);
  const right = new Set(b);
  return left.size === right.size && [...left].every((key) => right.has(key));
}

/** Mirrors `hotkeys.bindings.validate_bindings`, same messages, plus which binding is at fault. */
export function validateBindings(bindings: Binding[]): BindingProblem | null {
  if (!bindings.some((binding) => binding.action === "dictate")) {
    return { message: "You need at least one shortcut for dictating.", index: -1 };
  }
  const parsed: number[][] = [];
  for (const [index, binding] of bindings.entries()) {
    try {
      parsed.push(keysThatWorkAlone(binding));
    } catch (error) {
      return { message: (error as Error).message, index };
    }
  }
  for (const [i, first] of bindings.entries()) {
    for (const [j, second] of bindings.entries()) {
      if (i === j) continue;
      const firstKeys = parsed[i] ?? [];
      const secondKeys = parsed[j] ?? [];
      if (sameKeys(firstKeys, secondKeys)) {
        return { message: `You've used ${formatCombo(second.keys)} twice. Pick different keys for one of them.`, index: j };
      }
      const matcher = new ComboMatcher(firstKeys);
      if (secondKeys.some((key) => matcher.press(key))) {
        return { message: `Pressing ${formatCombo(second.keys)} would also trigger ${formatCombo(first.keys)}. Change one of them.`, index: j };
      }
    }
  }
  return null;
}
