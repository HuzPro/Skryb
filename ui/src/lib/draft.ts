/** A value as the core has it (`saved`) and as the user is editing it (`draft`). */
export interface Draft<T> {
  saved: T;
  draft: T;
}

export type DraftAction<T> =
  | { type: "loaded"; value: T }
  | { type: "edit"; update: (draft: T) => T }
  | { type: "discard" }
  | { type: "committed"; value: T }
  | { type: "saved"; value: T };

export function sameValue(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  const aKeys = Object.keys(a);
  const bKeys = Object.keys(b);
  if (aKeys.length !== bKeys.length) return false;
  return aKeys.every((key) =>
    Object.prototype.hasOwnProperty.call(b, key) &&
    sameValue((a as Record<string, unknown>)[key], (b as Record<string, unknown>)[key]),
  );
}

export function isDirty<T>(state: Draft<T> | null): boolean {
  return state !== null && !sameValue(state.saved, state.draft);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** *draft* with everything the user left as it was in *saved* taken from *fresh*. A list counts as one value. */
function rebased(saved: unknown, draft: unknown, fresh: unknown): unknown {
  if (sameValue(saved, draft)) return fresh;
  if (!isRecord(saved) || !isRecord(draft) || !isRecord(fresh)) return draft;
  const keys = [...new Set([...Object.keys(fresh), ...Object.keys(draft)])];
  return Object.fromEntries(
    keys.map((key) => [key, rebased(saved[key], draft[key], fresh[key])] as const).filter(([, value]) => value !== undefined),
  );
}

/**
 * A fresh copy from the core brings what was changed elsewhere, say the
 * microphone picked in the tray menu, and never throws away edits.
 * `saved` is a save that landed while editing went on: the core has that
 * value, and the edits made since stay.
 */
export function draftReducer<T>(state: Draft<T> | null, action: DraftAction<T>): Draft<T> | null {
  switch (action.type) {
    case "loaded":
      return { saved: action.value, draft: state === null ? action.value : (rebased(state.saved, state.draft, action.value) as T) };
    case "committed":
      return { saved: action.value, draft: action.value };
    case "saved":
      return state === null ? null : { saved: action.value, draft: state.draft };
    case "edit":
      return state === null ? null : { saved: state.saved, draft: action.update(state.draft) };
    case "discard":
      return state === null ? null : { saved: state.saved, draft: state.saved };
  }
}

/**
 * Runs *save* one call at a time, each after the one before has finished. A save that reads the newest
 * draft when its turn comes therefore always lands after any older one: the later edit wins.
 */
export function inTurn<T>(save: () => Promise<T>): () => Promise<T> {
  let last: Promise<unknown> = Promise.resolve();
  return () => {
    const next = last.then(save, save);
    last = next;
    return next;
  };
}
