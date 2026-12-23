import { describe, expect, it } from "vitest";
import { englishStatusLine } from "../components/english";
import { awaitingEnglish, englishOf, hasArabic, withEntry } from "./english";
import type { MeetingEntry, MeetingTranscript, TranslationStatus } from "./types";

const line = (id: number, text: string, english?: string): MeetingEntry => ({
  id, track: "them", speaker: 0, start: id, end: id + 1, text, key: "them:0",
  ...(english ? { english, words: text.split(" ").map((word): [string, string] => [word, `g:${word}`]) } : {}),
});

const status = (over: Partial<TranslationStatus> = {}): TranslationStatus => ({
  name: "translation", label: "Jais-3 3.7B", description: "", display_size: "3.4 GB", installed: true,
  device: null, device_name: null, error: null, download: null, ...over,
});

describe("Show English in the shell", () => {
  it("counts a line as Arabic by its letters, not by Arabic punctuation or digits alone", () => {
    expect(hasArabic("بكرة نروح السوق")).toBe(true);
    expect(hasArabic("Meet at 5 ، ok؟ ١٢٣")).toBe(false);
    expect(hasArabic("")).toBe(false);
  });

  it("waits only on Arabic lines that have no English yet", () => {
    const unsent = line(0, "وين المفاتيح؟");
    const glossed = line(2, "هلا والله", "Hello indeed");
    expect(awaitingEnglish([unsent, line(1, "On the table."), glossed, line(3, "وين المفاتيح؟")])).toBe(2);
    expect(englishOf(glossed)?.words[0]).toEqual(["هلا", "g:هلا"]);
    expect(englishOf(unsent)).toBeNull();
  });

  it("replaces a re-sent line by its id and leaves the rest of a long meeting alone", () => {
    const entries = Array.from({ length: 3000 }, (_, id) => line(id, "زين"));
    const transcript: MeetingTranscript = { folder: "D:\\Meetings\\x", started: "2026-11-01T10:00:00", seconds: 12_000, names: {}, entries };
    const updated = withEntry(transcript, line(1500, "زين", "Fine"));
    expect(updated.entries[1500]?.english).toBe("Fine");
    expect(updated.entries.filter((entry) => entry.english)).toHaveLength(1);
    expect(updated.entries[1499]).toBe(entries[1499]);
  });

  it("says what turning it on downloads, then how far the download has got, then where the model runs", () => {
    expect(englishStatusLine(status({ installed: false }), false)).toBe("Turning this on downloads Jais-3 3.7B, 3.4 GB.");
    expect(englishStatusLine(status({ installed: false, download: { state: "failed", bytes_done: 0, bytes_total: 1, error: "offline" } }), true)).toBe(
      "Jais-3 3.7B didn't download. offline",
    );
    const running = { state: "downloading", bytes_done: 800_000_000, bytes_total: 3_400_000_000, error: "" } as const;
    expect(englishStatusLine(status({ installed: false, download: running }), true)).toBe("Downloading Jais-3 3.7B, 0.8 GB of 3.4 GB.");
    expect(englishStatusLine(status({ installed: false, download: { ...running, minutes_left: 6 } }), true)).toBe(
      "Downloading Jais-3 3.7B, 0.8 GB of 3.4 GB, about 6 minutes left.",
    );
    expect(englishStatusLine(status({ installed: false, download: { ...running, silent: true } }), true)).toBe(
      "Downloading Jais-3 3.7B, 0.8 GB of 3.4 GB, but nothing is coming from the server right now.",
    );
    const newPart = { ...running, bytes_done: 12_000_000, bytes_total: 37_683_311 };
    expect(englishStatusLine(status({ installed: false, download: newPart }), true)).toBe("Downloading Jais-3 3.7B, 12 MB of 38 MB.");
    expect(englishStatusLine(status(), true)).toBe("Jais-3 3.7B is ready, and loads when there's Arabic to translate.");
    expect(englishStatusLine(status({ device: "GPU", device_name: "AMD Radeon RX 9060 XT" }), true)).toBe("Jais-3 3.7B runs on AMD Radeon RX 9060 XT.");
    expect(englishStatusLine(status({ device: "CPU" }), true)).toBe("Jais-3 3.7B runs on your processor.");
    expect(englishStatusLine(status({ error: "llama.cpp found no NVIDIA graphics card, so translation can't run on it." }), true)).toContain("didn't start");
  });
});
