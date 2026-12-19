import { QueryClient } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import { appendPoints, briefCounts, formatCoachCost, hasCoachRecord, nextPointId, parsePastedPoints, togglePointStatus } from "./coach";
import { applyCoachEvent } from "./coach-events";
import { EVENT_NAMES } from "./sse";
import type { CoachPoint, CoachState } from "./types";

describe("parsing pasted checklist points", () => {
  it("strips bullets, numbers, checkboxes and blank lines including unicode", () => {
    const pasted = [
      "- Confirm Q3 launch window",
      "* Verify FormDeck names",
      "1. Lock down budget with Marta",
      "[ ] Check Urdu / العربية notes",
      "   ",
      "• Wrap up next steps",
    ].join("\n");

    expect(parsePastedPoints(pasted)).toEqual([
      "Confirm Q3 launch window",
      "Verify FormDeck names",
      "Lock down budget with Marta",
      "Check Urdu / العربية notes",
      "Wrap up next steps",
    ]);
  });

  it("caps added points at forty even when hundreds of lines are pasted", () => {
    const many = Array.from({ length: 500 }, (_, index) => `Point ${index + 1}`);
    const result = appendPoints([], many);

    expect(result).toHaveLength(40);
    expect(result[0]?.id).toBe("p1");
    expect(result[39]?.id).toBe("p40");
  });

  it("picks an unused id when earlier points were deleted", () => {
    const existing: CoachPoint[] = [
      { id: "p2", text: "Second", status: "open", note: "", entry_id: null, entry_time: null, manual: false },
      { id: "p3", text: "Third", status: "open", note: "", entry_id: null, entry_time: null, manual: false },
    ];
    expect(nextPointId(existing)).toBe("p4");
  });
});

describe("checklist toggling, counts and cost formatting", () => {
  it("toggles covered back to open and anything else to covered", () => {
    expect(togglePointStatus("open")).toBe("covered");
    expect(togglePointStatus("partial")).toBe("covered");
    expect(togglePointStatus("covered")).toBe("open");
  });

  it("counts open, partial and covered points accurately", () => {
    const points: CoachPoint[] = [
      { id: "p1", text: "A", status: "covered", note: "", entry_id: 1, entry_time: 5, manual: false },
      { id: "p2", text: "B", status: "partial", note: "Half done", entry_id: 2, entry_time: 12, manual: false },
      { id: "p3", text: "C", status: "open", note: "", entry_id: null, entry_time: null, manual: false },
    ];
    expect(briefCounts(points)).toEqual({ covered: 1, partial: 1, open: 1, total: 3 });
  });

  it("formats sub-cent, multi-cent and zero check costs cleanly", () => {
    expect(formatCoachCost({ checks: 0, input_tokens: 0, cache_read_tokens: 0, cache_write_tokens: 0, output_tokens: 0, estimated_cost_usd: 0 })).toBe("No checks yet");
    expect(formatCoachCost({ checks: 1, input_tokens: 500, cache_read_tokens: 0, cache_write_tokens: 0, output_tokens: 50, estimated_cost_usd: 0.002 })).toBe("1 check · <$0.01");
    expect(formatCoachCost({ checks: 6, input_tokens: 4000, cache_read_tokens: 9000, cache_write_tokens: 2000, output_tokens: 500, estimated_cost_usd: 0.034 })).toBe("6 checks · ~$0.03");
  });

  it("treats a meeting with no brief and no checks as having no coach record", () => {
    const empty: CoachState = {
      meeting_id: "m1",
      status: "idle",
      active: false,
      context: "   ",
      points: [],
      suggestions: [],
      dismissed: [],
      usage: { checks: 0, input_tokens: 0, cache_read_tokens: 0, cache_write_tokens: 0, output_tokens: 0, estimated_cost_usd: 0 },
      error: "",
      last_checked_at: "",
      summarizing: false,
      summary_error: "",
    };
    expect(hasCoachRecord(empty)).toBe(false);
    expect(hasCoachRecord({ ...empty, context: "Client call" })).toBe(true);
  });
});

describe("folding coach server events into the query cache", () => {
  it("updates status, draft, live state and refreshes meeting summary when ready", () => {
    const client = new QueryClient();
    const invalidate = vi.spyOn(client, "invalidateQueries");
    const baseState: CoachState = {
      meeting_id: "2026-12-19 14-00",
      status: "saved",
      active: false,
      context: "Review",
      points: [],
      suggestions: [],
      dismissed: [],
      usage: { checks: 1, input_tokens: 100, cache_read_tokens: 0, cache_write_tokens: 0, output_tokens: 20, estimated_cost_usd: 0.001 },
      error: "",
      last_checked_at: "",
      summarizing: false,
      summary_error: "",
    };

    applyCoachEvent(client, { type: "state", id: "2026-12-19 14-00", coach: baseState });
    expect(client.getQueryData<CoachState>(["meeting-coach", "2026-12-19 14-00"])?.context).toBe("Review");

    applyCoachEvent(client, { type: "summary", id: "2026-12-19 14-00", status: "generating", error: "" });
    expect(client.getQueryData<CoachState>(["meeting-coach", "2026-12-19 14-00"])?.summarizing).toBe(true);

    applyCoachEvent(client, { type: "summary", id: "2026-12-19 14-00", status: "ready", error: "" });
    expect(client.getQueryData<CoachState>(["meeting-coach", "2026-12-19 14-00"])?.summarizing).toBe(false);
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ["meeting-summary", "2026-12-19 14-00"] });
    expect(EVENT_NAMES).toContain("coach");
  });
});
