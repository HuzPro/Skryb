import type { CoachPoint, CoachPointStatus, CoachState, CoachUsage } from "./types";

const MAX_POINTS = 40;
const MAX_POINT_CHARS = 240;
const BULLET_PREFIX = /^\s*(?:[-*•–—]+|\d+[.)]|\[[ xX]\])\s*/;

/** Split one line or a pasted bulleted list into clean checklist point strings. */
export function parsePastedPoints(raw: string): string[] {
  return raw
    .split(/\r?\n/)
    .map((line) => line.replace(BULLET_PREFIX, "").trim().slice(0, MAX_POINT_CHARS))
    .filter(Boolean);
}

/** Pick the next unused `pN` identifier for a newly added point. */
export function nextPointId(points: CoachPoint[]): string {
  const used = new Set(points.map((point) => point.id));
  for (let index = points.length + 1; ; index += 1) {
    const candidate = `p${index}`;
    if (!used.has(candidate)) return candidate;
  }
}

/** Append one or more new points while respecting the 40-point limit. */
export function appendPoints(existing: CoachPoint[], texts: string[]): CoachPoint[] {
  const next = [...existing];
  for (const text of texts) {
    const cleaned = text.trim().slice(0, MAX_POINT_CHARS);
    if (!cleaned || next.length >= MAX_POINTS) continue;
    next.push({
      id: nextPointId(next),
      text: cleaned,
      status: "open",
      note: "",
      entry_id: null,
      entry_time: null,
      manual: false,
    });
  }
  return next;
}

/** Manual checklist click toggles between covered and open. */
export function togglePointStatus(status: CoachPointStatus): CoachPointStatus {
  return status === "covered" ? "open" : "covered";
}

export function briefCounts(points: CoachPoint[]): { covered: number; partial: number; open: number; total: number } {
  let covered = 0;
  let partial = 0;
  let open = 0;
  for (const point of points) {
    if (point.status === "covered") covered += 1;
    else if (point.status === "partial") partial += 1;
    else open += 1;
  }
  return { covered, partial, open, total: points.length };
}

export function formatCoachCost(usage: CoachUsage): string {
  if (usage.checks === 0 && usage.estimated_cost_usd <= 0) return "No checks yet";
  const checks = `${usage.checks} ${usage.checks === 1 ? "check" : "checks"}`;
  if (usage.estimated_cost_usd <= 0) return checks;
  const cost = usage.estimated_cost_usd < 0.01 ? "<$0.01" : `~$${usage.estimated_cost_usd.toFixed(2)}`;
  return `${checks} · ${cost}`;
}

export function hasCoachRecord(state: CoachState | undefined): boolean {
  if (!state) return false;
  return Boolean(state.context.trim() || state.points.length > 0 || state.usage.checks > 0);
}
