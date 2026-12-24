import { describe, expect, it } from "vitest";
import { launchPath, restoredPath } from "../app";
import { COHERE, COHERE_NANO, deleteNote, downloadLine, JAIS, QWEN, timeLeft } from "../components/models";
import { busiestHour, movedOnHeatmap, type WeekHour } from "../components/parts";
import type { Binding, Download, HistoryEntry, Model, Settings, SystemCheck, TrialResult, UpdateStatus } from "../lib/types";
import { applyAcceptedSuggestion, duplicateAlias, joinAliases, newestFirst, pastedTerms, splitAliases, termFrom, termProblem, withLeaving } from "./dictionary";
import { finalText, formatDuration, groupByDay, preview, words } from "./history";
import { formatSaved, partName, rolled } from "../lib/utils";
import { count, dictationPace, reliability, streakNote, timeSaved } from "./home";
import { microphoneNote, microphoneOptions, nextCue } from "./microphone";
import { normalizedProcessName, withOverride } from "./output";
import { checkVerdict, comingModel, microphoneName, missingModelNote, stepOf, stepStates, trialVerdict } from "./setup";
import { setOptionalKeys, shortcutProblem } from "./shortcuts";
import { byTier, comparedWithYours, fitLanguageToModel, languageNote, LANGUAGES, noLongerNeeded, withLanguage, withMode } from "./transcription";
import { describeUpdate } from "./updates";

const entry = (at: string, text: string, extra: Partial<HistoryEntry> = {}): HistoryEntry => ({
  id: at, at, text, audio_seconds: 3, status: "", error: null, has_audio: true, typed: "", ...extra,
});

describe("the volume slider's preview", () => {
  it("plays the start tone first, then alternates with the stop tone", () => {
    const played: ("start" | "stop")[] = [];
    let last: "start" | "stop" | null = null;
    for (let at = 0; at < 1000; at += 1) played.push((last = nextCue(last)));
    expect(played.slice(0, 4)).toEqual(["start", "stop", "start", "stop"]);
    expect(played.filter((cue) => cue === "start")).toHaveLength(500);
  });
});

describe("the microphone dropdown", () => {
  const mic = (name: string, extra: Partial<{ label: string; connected: boolean; is_default: boolean; bluetooth: boolean }> = {}) => ({
    name, label: name, connected: true, is_default: false, bluetooth: false, ...extra,
  });

  it("lists Windows' default first, naming the microphone Windows is set to", () => {
    const options = microphoneOptions([mic("Desk mic"), mic("Headset (2- USB)", { is_default: true })], "");
    expect(options.map((option) => option.label)).toEqual(["Windows default (Headset (2- USB))", "Desk mic", "Headset (2- USB)"]);
    expect(options[0]!.value).toBe("");
  });

  it("says only 'Windows default' when Windows has none, or no microphone is plugged in", () => {
    expect(microphoneOptions([], "")).toEqual([{ value: "", label: "Windows default" }]);
    expect(microphoneOptions([mic("Desk mic")], "")[0]!.label).toBe("Windows default");
  });

  it("marks an unplugged microphone, and keeps a chosen one Windows no longer lists", () => {
    const options = microphoneOptions([mic("Mikrofon – Büro 🎙", { connected: false }), mic("Desk mic")], "Old webcam");
    expect(options.map((option) => option.label)).toEqual(["Windows default", "Mikrofon – Büro 🎙 (not connected)", "Desk mic", "Old webcam (not connected)"]);
    expect(options.at(-1)!.value).toBe("Old webcam");
  });

  it("warns about Bluetooth only while the microphone in use, or Windows' default, is on it", () => {
    const microphones = [mic("Desk mic"), mic("Headset (WH-1000XM5)", { is_default: true, bluetooth: true }), mic("Mikrofon – Büro 🎙", { connected: false })];
    const notes = (model: string, chosen: string[]) => chosen.map((name) => microphoneNote(microphones, name, model));
    expect(notes("parakeet-ultra", ["", "Headset (WH-1000XM5)"])).toEqual(Array(2).fill(expect.stringContaining("Bluetooth")));
    expect(notes("phonon-2.5-english", ["Desk mic", "Mikrofon – Büro 🎙", "Old webcam"])).toEqual(["", "", ""]);
    expect(notes("qwen3-asr-1.7b", ["", "Headset (WH-1000XM5)"])).toEqual(["", ""]);
    expect(microphoneNote([], "", "parakeet-ultra")).toBe("");
  });

  it("shows a long name by its label and picks it by its name, and lists the chosen one once", () => {
    const options = microphoneOptions([mic("Microphone (Realtek High Defini", { label: "Microphone (Realtek High Definition Audio)" })], "Microphone (Realtek High Defini");
    expect(options).toHaveLength(2);
    expect(options[1]).toEqual({ value: "Microphone (Realtek High Defini", label: "Microphone (Realtek High Definition Audio)" });
  });

  it("keeps every one of thousands of microphones, two with the same label among them", () => {
    const many = Array.from({ length: 3000 }, (_, at) => mic(`mic-${at}`, { label: at < 2 ? "USB Audio Device" : `Mic ${at}`, connected: at % 7 !== 0 }));
    const options = microphoneOptions(many, "mic-2999");
    expect(options).toHaveLength(3001);
    expect(new Set(options.map((option) => option.value)).size).toBe(3001);
    expect(options.filter((option) => option.label.endsWith("(not connected)"))).toHaveLength(429);
  });
});

describe("dictionary list order", () => {
  it("shows the word added last at the top and keeps each rule's saved position", () => {
    const rules = Array.from({ length: 1500 }, (_, at) => `word-${at}`);
    const shown = newestFirst(rules);
    expect(shown[0]).toEqual({ rule: "word-1499", index: 1499 });
    expect(shown.at(-1)).toEqual({ rule: "word-0", index: 0 });
    expect(shown.every(({ rule, index }) => rules[index] === rule)).toBe(true);
    expect(rules[0]).toBe("word-0");
  });

  it("keeps duplicates and blanks apart by position", () => {
    expect(newestFirst(["café", "", "café"])).toEqual([
      { rule: "café", index: 2 }, { rule: "", index: 1 }, { rule: "café", index: 0 },
    ]);
    expect(newestFirst([])).toEqual([]);
  });
});

describe("dictionary aliases", () => {
  it("splits on commas and drops blanks", () => {
    expect(splitAliases("jason, jayson")).toEqual(["jason", "jayson"]);
    expect(splitAliases("jason,, ,jayson")).toEqual(["jason", "jayson"]);
    expect(splitAliases("jason, JSON ")).toEqual(["jason", "JSON "]);
    expect(splitAliases(" , ,")).toEqual([]);
  });

  it("keeps a space typed before a comma on its own alias only", () => {
    expect(splitAliases("My GitHub link. , my github link")).toEqual(["My GitHub link. ", "my github link"]);
    expect(splitAliases("my github link, My GitHub link. ")).toEqual(["my github link", "My GitHub link. "]);
    expect(splitAliases("Calendar link. , calendar link. , cal link")).toEqual(["Calendar link. ", "calendar link. ", "cal link"]);
    expect(splitAliases("a,  b")).toEqual(["a", " b"]);
  });

  it("round-trips aliases with their own edge spaces, old glue-on-every-alias rules included", () => {
    for (const aliases of [["My GitHub link. ", "my github link"], [" a", "b "], ["jason ", "JSON "], ["a", " b"], ["café ✓ ", "naïve"]]) {
      expect(splitAliases(joinAliases(aliases))).toEqual(aliases);
    }
  });

  it("keeps a comma at the start or end of the box as part of the alias", () => {
    expect(splitAliases(", underscore")).toEqual([", underscore"]);
    expect(splitAliases(",underscore")).toEqual([",underscore"]);
    expect(splitAliases("underscore,")).toEqual(["underscore,"]);
    expect(splitAliases(", underscore, under score")).toEqual([", underscore", "under score"]);
    expect(splitAliases(" , dash ")).toEqual([" , dash "]);
    expect(joinAliases(splitAliases(", underscore, under score,"))).toBe(", underscore, under score,");
  });

  it("does not call a leading-comma alias a duplicate of the same word without it", () => {
    const rules = [
      { kind: "literal" as const, spoken: [" underscore "], replacement: "_", case_sensitive: false, whole_words: true, phonetic: false, enabled: true },
    ];
    const candidate = { ...rules[0]!, spoken: splitAliases(", underscore") };
    expect(duplicateAlias(rules, candidate, -1)).toBe(false);
  });

  it("glues only the first or last alias when the box starts or ends with a space", () => {
    expect(splitAliases(" dot com, dotcom")).toEqual([" dot com", "dotcom"]);
    expect(splitAliases(" dot com,  dotcom")).toEqual([" dot com", " dotcom"]);
    expect(joinAliases([" dot com", " dotcom"])).toBe(" dot com,  dotcom");
  });

  it("round-trips unicode aliases", () => {
    const aliases = splitAliases("zürich, 東京, café");
    expect(joinAliases(aliases)).toBe("zürich, 東京, café");
  });

  it("spots an alias another word rule already uses, ignoring the rule being edited", () => {
    const rules = [
      { kind: "literal" as const, spoken: ["jason"], replacement: "JSON", case_sensitive: false, whole_words: true, phonetic: false, enabled: true },
      { kind: "regex" as const, pattern: "jason", replacement: "x", enabled: true },
    ];
    const candidate = { ...rules[0]!, spoken: [" jason"] };
    expect(duplicateAlias(rules, candidate, -1)).toBe(true);
    expect(duplicateAlias(rules, candidate, 0)).toBe(false);
    expect(duplicateAlias(rules, rules[1]!, -1)).toBe(false);
  });
});

describe("people and terms", () => {
  const people = [
    { written: "Skryb", note: "the app I'm building", heard_as: ["Skribe"], phonetic: false },
    { written: "Ngozi Adébáyọ̀", note: "", heard_as: [], phonetic: true },
  ];

  it("trims an entry and splits its heard-as spellings without repeats or its own spelling", () => {
    expect(termFrom({ written: "  Odile ", note: " the   designer ", heard: "Odeel, , odeel, ODILE, Audile ", phonetic: true })).toEqual({
      written: "Odile", note: "the designer", heard_as: ["Odeel", "Audile"], phonetic: true,
    });
  });

  it("refuses a blank entry, a name twice, and a spelling that would swap one entry for another", () => {
    const term = (written: string, heard_as: string[] = []) => ({ written, note: "", heard_as, phonetic: false });
    expect(termProblem(people, term(""), -1)).toBe("Fill in the right spelling first.");
    expect(termProblem(people, term("skryb"), -1)).toBe("“skryb” is already in the list.");
    expect(termProblem(people, term("Scribe", ["skryb"]), -1)).toContain("has its own line in the list");
    expect(termProblem(people, term("Scryb", ["SKRIBE"]), -1)).toBe("“SKRIBE” already becomes “Skryb”.");
    expect(termProblem(people, term("Skribe"), -1)).toContain("already becomes “Skryb”");
  });

  it("lets an entry be saved over itself, and a thousand distinct entries pass", () => {
    expect(termProblem(people, people[0]!, 0)).toBe("");
    const many = Array.from({ length: 1000 }, (_, at) => ({ written: `Name ${at}`, note: "", heard_as: [`Nayme ${at}`], phonetic: false }));
    expect(termProblem(many, { written: "Name 1000", note: "", heard_as: ["Nayme 1000"], phonetic: false }, -1)).toBe("");
  });

  it("turns a pasted list into an entry a line, a table's columns into its boxes, and leaves one name alone", () => {
    const written = (text: string) => pastedTerms(text)?.map((term) => term.written) ?? null;
    expect(written("Odile\r\n\r\n  Łódź \r\nNgozi Adébáyọ̀\r\n")).toEqual(["Odile", "Łódź", "Ngozi Adébáyọ̀"]);
    expect(written("Odile, Priya , ,東京,")).toEqual(["Odile", "Priya", "東京"]);
    expect(written("Acme, Inc.\nSmith, Jones & Co\n")).toEqual(["Acme, Inc.", "Smith, Jones & Co"]);
    for (const single of ["Acme, Inc.", "Priya\n", "  ", "", ",,,", "Odile\tthe designer"]) expect(pastedTerms(single)).toBeNull();
    expect(pastedTerms("Odile\tthe designer\tOdeel, audile\nPriya")).toEqual([
      { written: "Odile", note: "the designer", heard_as: ["Odeel", "audile"], phonetic: false },
      { written: "Priya", note: "", heard_as: [], phonetic: false },
    ]);
    expect(pastedTerms(Array.from({ length: 3000 }, (_, at) => `Name ${at}`).join("\n"))).toHaveLength(3000);
  });

  it("applies accepted suggestions by updating an existing entry or creating a new one", () => {
    expect(applyAcceptedSuggestion(people, { heard: "Scryb", written: "Skryb", times: 2 })).toEqual([
      { written: "Skryb", note: "the app I'm building", heard_as: ["Skribe", "Scryb"], phonetic: false },
      people[1],
    ]);
    expect(applyAcceptedSuggestion(people, { heard: "skribe", written: "Skryb", times: 1 })).toEqual(people);
    expect(applyAcceptedSuggestion(people, { heard: "cloud", written: "Kestrel", times: 1 })).toEqual([
      ...people,
      { written: "Kestrel", note: "", heard_as: ["cloud"], phonetic: false },
    ]);
  });
});

describe("the model lineup", () => {
  it("lists Small, Medium and Large first, then models outside the lineup in the order sent", () => {
    const model = (name: string, tier?: string) => ({ name, tier } as Model);
    const sorted = byTier([model("live"), model("phonon", "Small"), model("ultra"), model("qwen"), model("nano", "Medium"), model("cohere", "Large")]);
    expect(sorted.map((m) => m.name)).toEqual(["phonon", "nano", "cohere", "live", "ultra", "qwen"]);
    expect(byTier([])).toEqual([]);
  });
});

describe("a model that's downloading", () => {
  const download = (extra: Partial<Download> = {}): Download => ({ state: "downloading", bytes_done: 1_836_000_000, bytes_total: 4_080_000_000, error: "", ...extra });

  it("says how far it has got, and about how long is left once the core can tell", () => {
    expect(downloadLine(download())).toBe("Downloading, 45% (1.8 GB of 4.1 GB)");
    expect(downloadLine(download({ minutes_left: null }))).toBe("Downloading, 45% (1.8 GB of 4.1 GB)");
    expect(downloadLine(download({ minutes_left: 3 }))).toBe("Downloading, 45% (1.8 GB of 4.1 GB), about 3 minutes left");
    expect(downloadLine(download({ bytes_done: 61_500_000, bytes_total: 164_000_000 }))).toBe("Downloading, 38% (62 MB of 164 MB)");
  });

  it("promises no time once everything has arrived and is being unpacked", () => {
    const arrived = { bytes_done: 4_080_000_000, minutes_left: 0 };
    expect(downloadLine(download(arrived))).toBe("Downloaded, getting it ready");
    expect(timeLeft(download(arrived))).toBe("");
    expect(downloadLine(download({ ...arrived, state: "paused" }))).toBe("Paused at 100% (4.1 GB of 4.1 GB)");
  });

  it("names no size before it knows one", () => {
    expect(downloadLine(download({ bytes_done: 0, bytes_total: 0 }))).toBe("Downloading");
    expect(downloadLine(download({ bytes_done: 0, bytes_total: 0, state: "paused" }))).toBe("Paused");
  });

  it("counts in minutes, then in hours", () => {
    const left = (minutes_left: number) => downloadLine(download({ minutes_left })).split("), ")[1];

    expect([0, 1, 2, 59, 60, 89, 90, 1500].map(left)).toEqual([
      "less than a minute left", "about 1 minute left", "about 2 minutes left", "about 59 minutes left",
      "about 1 hour left", "about 1 hour left", "about 2 hours left", "about 25 hours left",
    ]);
  });

  it("says so while nothing comes from the server, however far it has got, and is back at its numbers with the next piece", () => {
    const nothing = "Nothing is coming from the server right now, but Skryb keeps trying.";

    expect(downloadLine(download({ silent: true }))).toBe(nothing);
    expect(downloadLine(download({ silent: true, bytes_done: 0 }))).toBe(nothing);
    expect(downloadLine(download({ silent: true, bytes_done: 0, bytes_total: 0 }))).toBe(nothing);
    expect(downloadLine(download({ silent: false, minutes_left: 3 }))).toBe("Downloading, 45% (1.8 GB of 4.1 GB), about 3 minutes left");
  });

  it("gives no time for one that is paused", () => {
    expect(downloadLine(download({ state: "paused", minutes_left: 3 }))).toBe("Paused at 45% (1.8 GB of 4.1 GB)");
  });
});

describe("history versions", () => {
  it("lists what was typed, and falls back to what was heard for older entries", () => {
    const typed = entry("2026-09-28T18:48:37", "four five", { typed: "Testing 1, 2, 3, 4, 5." });
    const older = entry("2026-09-20T09:00:00", "An old dictation café");

    expect(finalText(typed)).toBe("Testing 1, 2, 3, 4, 5.");
    expect(preview(typed)).toBe("Testing 1, 2, 3, 4, 5.");
    expect(preview(older)).toBe("An old dictation café");
  });
});

describe("history list", () => {
  it("groups two and a half thousand entries under one header per day", () => {
    const start = new Date(2026, 8, 27, 23, 30);
    const entries = Array.from({ length: 2500 }, (_, i) => {
      const at = new Date(start.getTime() - i * 37 * 60_000);
      const iso = `${at.getFullYear()}-${String(at.getMonth() + 1).padStart(2, "0")}-${String(at.getDate()).padStart(2, "0")}T${String(at.getHours()).padStart(2, "0")}:${String(at.getMinutes()).padStart(2, "0")}:00`;
      return entry(iso, i % 7 ? `dictation ${i}` : "");
    });
    const items = groupByDay(entries, new Date(2026, 8, 27, 23, 59), (entry) => entry.at);
    const days = items.filter((item) => item.kind === "day");
    expect(items.length - days.length).toBe(2500);
    expect(days[0]).toEqual({ kind: "day", label: "Today" });
    expect(days[1]).toEqual({ kind: "day", label: "Yesterday" });
    expect(days[2]).toEqual({ kind: "day", label: "Fri 25 Sep 2026" });
    expect(new Set(days.map((day) => day.kind === "day" && day.label)).size).toBe(days.length);
  });

  it("previews one line of text, or says why there is none", () => {
    expect(preview(entry("2026-09-27T10:00:00", "  line one\n\nline   two "))).toBe("line one line two");
    expect(preview(entry("2026-09-27T10:00:00", "", { status: "Cancelled" }))).toBe("(cancelled)");
    expect(preview(entry("2026-09-27T10:00:00", " ", { status: "Failed", error: "CUDA error 2" }))).toBe("(CUDA error 2)");
    expect(preview(entry("2026-09-27T10:00:00", "", { status: "Empty" }))).toBe("(no text)");
  });

  it("formats lengths like the tray does", () => {
    expect([0, 0.9, 59.99, 61, 3599, 3600, 3661.5].map(formatDuration)).toEqual(["0:00", "0:00", "0:59", "1:01", "59:59", "1:00:00", "1:01:01"]);
  });
});

describe("settings helpers", () => {
  it("normalises app names the way the core does", () => {
    expect(normalizedProcessName(" Mintty ")).toBe("mintty.exe");
    expect(normalizedProcessName("NOTEPAD.EXE")).toBe("notepad.exe");
    expect(normalizedProcessName("   ")).toBe("");
  });

  it("keeps one paste method per app, sorted, when an app is added twice", () => {
    const once = withOverride([["zed.exe", "ctrl_v"]], "code.exe", "type");
    expect(withOverride(once, "code.exe", "shift_insert")).toEqual([["code.exe", "shift_insert"], ["zed.exe", "ctrl_v"]]);
  });

  it("finds nothing wrong with a shortcut whose keys are still going down, and says what is wrong once they are let go", () => {
    const dictate = (keys: string): Binding => ({ keys, mode: "toggle", action: "dictate" });
    const alone = [dictate("ctrl+cmd"), dictate(""), dictate("ctrl")];
    const inTheWay = [dictate("ctrl+alt+d"), dictate("ctrl+alt")];

    expect(shortcutProblem(alone, true)).toBeNull();
    expect(shortcutProblem(inTheWay, true)).toBeNull();
    expect(shortcutProblem(alone, false)).toEqual({ message: "Ctrl needs another key with it. On its own it would go off every time you press it.", index: 2 });
    expect(shortcutProblem(inTheWay, false)).toMatchObject({ index: 0 });
    expect(shortcutProblem([dictate(""), { keys: "ctrl+alt+v", mode: "press", action: "paste_last" }], false)).toMatchObject({ index: -1 });
    expect(shortcutProblem([dictate("ctrl+cmd"), dictate("")], false)).toBeNull();
  });

  it("adds, changes and removes an optional shortcut without touching dictation ones", () => {
    const base = [{ keys: "ctrl+alt+m", mode: "toggle" as const, action: "dictate" as const }];
    const added = setOptionalKeys(base, "paste_last", "ctrl+alt+v");
    expect(added[1]).toEqual({ keys: "ctrl+alt+v", mode: "press", action: "paste_last" });
    expect(setOptionalKeys(added, "paste_last", "f13")[1]?.keys).toBe("f13");
    expect(setOptionalKeys(added, "paste_last", "")).toEqual(base);
    const withUndo = setOptionalKeys(base, "undo_last", "ctrl+alt+z");
    const withRaw = setOptionalKeys(withUndo, "restore_raw", "ctrl+alt+r");
    expect(withRaw.map((b) => [b.action, b.mode, b.keys])).toEqual([
      ["dictate", "toggle", "ctrl+alt+m"],
      ["undo_last", "press", "ctrl+alt+z"],
      ["restore_raw", "press", "ctrl+alt+r"],
    ]);
  });
});

describe("the model and the language of dictation", () => {
  // As the core lists them: the one that makes the fewest mistakes last.
  const model = (name: string, languages: string[], extra: Partial<Model> = {}) =>
    ({ name, label: name, display_size: "4.1 GB", languages, installed: true, supports_batch: true, supports_streaming: false, ...extra }) as Model;
  const live = model("nemotron-speech-streaming-en-0.6b", ["en"], { supports_batch: false, supports_streaming: true });
  const phonon = model("phonon-2.5-english", ["en"]);
  const ultra = model("parakeet-ultra", ["en", "nl", "fr", "de", "el", "it", "pl", "pt", "es"], { label: "Parakeet Ultra" });
  const qwen = model(QWEN, ["en", "ar", "hi"], { label: "Qwen3-ASR 1.7B" });
  const jais = model(JAIS, ["ar"]);
  const nano = model(COHERE_NANO, LANGUAGES.map((language) => language.value));
  const cohere = model(COHERE, LANGUAGES.map((language) => language.value));
  const without = (missing: Model) => ({ ...missing, installed: false });
  const using = (model_size: string, language = "en", extra: Partial<Settings> = {}) =>
    ({ model_size, language, transcription_mode: "batch", engine: "cpu_parakeet", ...extra }) as Settings;

  it("switching to Live picks a downloaded model that can, and back the best downloaded one that hears the language", () => {
    const models = [without(live), { ...live, name: "nemotron-b" }, phonon, ultra, without(cohere)];

    const talking = withMode(using("phonon-2.5-english"), "streaming", models);

    expect(talking).toMatchObject({ transcription_mode: "streaming", model_size: "nemotron-b", engine: "auto" });
    expect(withMode(talking, "batch", models)).toMatchObject({ transcription_mode: "batch", model_size: "parakeet-ultra", engine: "auto" });
    expect(withMode({ ...talking, language: "ar" }, "batch", [...models, qwen, nano])).toMatchObject({ model_size: COHERE_NANO, language: "ar" });
    expect(withMode({ ...talking, language: "ar" }, "batch", models)).toMatchObject({ model_size: "parakeet-ultra" });
    expect(withMode(using("phonon-2.5-english"), "batch", models)).toEqual(using("phonon-2.5-english"));
  });

  it("picking a language keeps the model in use when that hears it, and takes the best downloaded one when it doesn't", () => {
    const all = [live, phonon, ultra, qwen, jais, nano, cohere];

    expect(withLanguage(using(QWEN), "ar", all)).toEqual(using(QWEN, "ar"));
    expect(withLanguage(using("parakeet-ultra"), "ar", all)).toMatchObject({ language: "ar", model_size: COHERE, engine: "auto" });
    expect(withLanguage(using("parakeet-ultra"), "ar", [ultra, qwen, jais, without(nano), without(cohere)])).toMatchObject({ model_size: JAIS });
    expect(withLanguage(using(JAIS, "ar"), "en", [live, phonon, ultra, without(qwen), jais])).toMatchObject({ language: "en", model_size: "parakeet-ultra" });
    expect(withLanguage(using(live.name, "en", { transcription_mode: "streaming" }), "ja", [live, nano])).toMatchObject({
      language: "ja", model_size: COHERE_NANO, transcription_mode: "batch",
    });
  });

  it("changes nothing when no downloaded model hears the language that is picked", () => {
    expect(withLanguage(using(JAIS, "ar"), "en", [live, without(qwen), jais])).toEqual(using(JAIS, "ar"));
    expect(withLanguage(using("phonon-2.5-english"), "vi", [phonon, ultra, qwen, without(nano)])).toEqual(using("phonon-2.5-english"));
  });

  it("a picked model keeps the language when it hears it, and else is set to the first one it does", () => {
    const all = [live, phonon, ultra, qwen, jais, nano, cohere];
    const arabic = using(QWEN, "ar");

    expect(fitLanguageToModel(arabic, all)).toBe(arabic);
    expect(fitLanguageToModel(using("parakeet-ultra", "ar"), all)).toEqual(using("parakeet-ultra", "en"));
    expect(fitLanguageToModel(using("parakeet-ultra", "fr"), all).language).toBe("fr");
    expect(fitLanguageToModel(using(JAIS, "en"), all).language).toBe("ar");
    expect(fitLanguageToModel(using(COHERE_NANO, "hi"), all).language).toBe("en");
    expect(fitLanguageToModel(using("a-model-from-later", "sv"), all).language).toBe("sv");
  });

  it("says under Language what it does for Cohere, and else what to download for the ones that are grey", () => {
    expect(languageNote(COHERE_NANO, [], [nano])).toBe("The one you speak most. Skryb notices when you speak another one.");
    expect(languageNote(QWEN, ["zh", "vi"], [ultra, qwen, without(nano), without(cohere)])).toBe("For a language you can't pick, download a Cohere model first.");
    expect(languageNote("parakeet-ultra", ["ar"], [phonon, ultra, without(qwen)])).toBe("For a language you can't pick, download Qwen3-ASR 1.7B first.");
    expect(languageNote("phonon-2.5-english", ["ar", "nl", "fr", "de", "el", "it", "pl", "pt", "es"], [phonon, without(ultra), without(qwen)])).toBe(
      "For a language you can't pick, download Parakeet Ultra first. Arabic needs Qwen3-ASR 1.7B.",
    );
    expect(languageNote("parakeet-ultra", [], [phonon, ultra])).toBeUndefined();
  });

  it("tells someone who uses another model what a Cohere model does better, and what it can't do that theirs can", () => {
    expect(comparedWithYours(COHERE, using(QWEN))).toContain("Keep Qwen3-ASR for Urdu and Hindi");
    expect(comparedWithYours(COHERE, using(QWEN, "ar"))).toMatch(/a third fewer mistakes in Arabic.*Urdu and Hindi/);
    expect(comparedWithYours(COHERE, using(JAIS, "ar"))).toContain("a sixth fewer mistakes in Arabic");
    expect(comparedWithYours(COHERE_NANO, using("parakeet-ultra"))).toContain("doesn't know 16 of Ultra's languages");
    expect(comparedWithYours(COHERE_NANO, using("phonon-2.5-english"))).toContain("13 more languages");
  });

  it("compares only what was measured, and nothing for someone who uses a Cohere model already", () => {
    const said = [live, phonon, ultra, qwen, jais, nano, cohere].flatMap((yours) =>
      [live, phonon, ultra, qwen, jais, nano, cohere].filter((card) => comparedWithYours(card.name, using(yours.name))).map((card) => [yours.name, card.name]),
    );

    expect(said).toEqual([["phonon-2.5-english", COHERE_NANO], ["parakeet-ultra", COHERE_NANO], [QWEN, COHERE], [JAIS, COHERE]]);
  });

  it("deleting Qwen3-ASR beside a Cohere model says what is lost with it, and any other model comes back with a download", () => {
    const lost = "This frees 4.1 GB. When Cohere isn't sure what you said, Skryb asks Qwen3-ASR, so without it Urdu and Hindi come out as nonsense.";
    const back = "This frees 4.1 GB. You can download it again any time.";

    expect(deleteNote(qwen, [ultra, qwen, nano])).toBe(lost);
    expect(deleteNote(qwen, [ultra, qwen, without(nano), without(cohere)])).toBe(back);
    expect(deleteNote(nano, [qwen, nano])).toBe(back);
  });

  it("says so when meetings would have to download a model again after one is deleted", () => {
    const needed = (card: Model) => ({ ...card, needed_for_meetings: true });

    expect(deleteNote(needed(nano), [ultra, needed(nano)])).toBe("This frees 4.1 GB. Meetings need it. You can download it again any time.");
    expect(deleteNote(needed(qwen), [ultra, needed(qwen), cohere])).toMatch(/come out as nonsense\. Meetings need it too\.$/);
  });

  it("tells who has Jais-ASR beside a Cohere model that they can delete it, and that it doesn't come back", () => {
    const eleven = { ...jais, display_size: "11.5 GB", only_if_here: true };
    const large = { ...cohere, label: "Cohere Transcribe 2.0" };

    expect(noLongerNeeded(eleven, [qwen, eleven, nano, large])).toBe("Cohere Transcribe 2.0 makes fewer mistakes in Arabic. Deleting this one frees 11.5 GB or more.");
    expect(noLongerNeeded(eleven, [qwen, eleven, { ...nano, label: "Nano" }, without(large)])).toMatch(/^Nano makes fewer mistakes in Arabic, except in Moroccan and Algerian Arabic\. /);
    expect(noLongerNeeded(eleven, [qwen, eleven, without(nano), without(large)])).toBe("");
    expect(noLongerNeeded(qwen, [qwen, eleven, nano, large])).toBe("");
    expect(deleteNote(eleven, [eleven, nano])).toBe("This frees 11.5 GB or more. You can't download it again on this page.");
    expect(deleteNote({ ...eleven, needed_for_meetings: true }, [eleven])).toBe("This frees 11.5 GB or more. Meetings need it. You can't download it again on this page.");
  });

  it("says that Qwen3-ASR doesn't come back either where only its owner still sees it, and that nothing else is lost, as no Cohere model asks it there", () => {
    const kept = { ...qwen, only_if_here: true };

    expect(deleteNote(kept, [kept, nano])).toBe("This frees 4.1 GB or more. You can't download it again on this page.");
  });
});

describe("time saved on Home", () => {
  it("is typing time at 40 words a minute minus the time spent speaking", () => {
    expect(timeSaved({ words: 400, seconds: 120 })).toBe(480);
    expect(formatSaved(timeSaved({ words: 400, seconds: 120 }))).toBe("8 min");
  });

  it("never goes below nothing, and an empty history saved nothing", () => {
    expect(timeSaved({ words: 3, seconds: 600 })).toBe(0);
    expect(timeSaved({ words: 0, seconds: 0 })).toBe(0);
    expect(formatSaved(0)).toBe("0 min");
  });

  it("reads in minutes, then hours, for a year of dictation", () => {
    expect(formatSaved(20)).toBe("Under a minute");
    expect(formatSaved(3 * 3600 + 5 * 60)).toBe("3 h 5 min");
    const year = timeSaved({ words: 1_250_000, seconds: 180_000 });
    expect(formatSaved(year)).toBe(`${(470).toLocaleString()} h 50 min`);
  });
});

describe("the numbers on dictation Home", () => {
  it("measures pace in words a minute of recording, with nothing to measure before the first second", () => {
    expect(dictationPace({ words: 28_525, seconds: 16_372.1 })).toBe(105);
    expect(dictationPace({ words: 3, seconds: 0.4 })).toBeNull();
    expect(dictationPace({ words: 0, seconds: 0 })).toBeNull();
  });

  it("takes lost recordings off the time saved, an estimate that never goes below nothing", () => {
    expect(timeSaved({ words: 400, seconds: 120, lost_seconds: 60 })).toBe(420);
    expect(timeSaved({ words: 10, seconds: 5, lost_seconds: 900 })).toBe(0);
  });

  it("names the part a model runs on the way people do", () => {
    expect(["GPU", "CPU", "NPU"].map(partName)).toEqual(["graphics card", "processor", "NPU"]);
  });

  it("names the longest streak without nagging, or says how one starts", () => {
    expect(streakNote(4, 65)).toBe("Your longest was 65 days");
    expect(streakNote(65, 65)).toBe("Your longest yet");
    expect(streakNote(0, 0)).toBe("Dictate today to start one");
  });

  it("gives reliability as recordings that typed, only from ten recordings on", () => {
    expect(reliability({ typed: 97, empty: 2, failed: 1 })).toBe(97);
    expect(reliability({ typed: 199, empty: 1, failed: 0 })).toBe(99);
    expect(reliability({ typed: 8, empty: 1, failed: 0 })).toBeNull();
    expect(reliability({ typed: 0, empty: 0, failed: 0 })).toBeNull();
  });

  it("shortens counts from ten thousand on and keeps one and many apart", () => {
    expect(count(1, "word", "words")).toBe("1 word");
    expect(count(9_999, "word", "words")).toBe(`${(9_999).toLocaleString()} words`);
    expect(count(169_483, "word", "words")).toMatch(/^169.*words$/);
    expect(count(169_483, "word", "words").length).toBeLessThan("169,483 words".length);
  });
});

describe("the heatmap on Home", () => {
  const quiet = () => Array.from({ length: 7 }, () => Array<number>(24).fill(0));
  const walk = (from: WeekHour, ...keys: string[]) => keys.reduce<WeekHour>((at, key) => movedOnHeatmap(at, key) ?? at, from);

  it("opens on the busiest hour, the first of them when several are, and on Monday midnight before any dictation", () => {
    const matrix = quiet();
    matrix[2]![15] = 9;
    matrix[4]![9] = 41;
    matrix[6]![23] = 41;

    expect(busiestHour(matrix)).toEqual({ day: 4, hour: 9 });
    expect(busiestHour(quiet())).toEqual({ day: 0, hour: 0 });
    expect(busiestHour([])).toEqual({ day: 0, hour: 0 });
  });

  it("goes an hour or a day at a time, and Home and End to the ends of the day", () => {
    expect(walk({ day: 4, hour: 9 }, "ArrowRight", "ArrowRight", "ArrowUp")).toEqual({ day: 3, hour: 11 });
    expect(walk({ day: 4, hour: 9 }, "ArrowDown", "ArrowLeft")).toEqual({ day: 5, hour: 8 });
    expect(walk({ day: 4, hour: 9 }, "End")).toEqual({ day: 4, hour: 23 });
    expect(walk({ day: 4, hour: 9 }, "Home")).toEqual({ day: 4, hour: 0 });
  });

  it("stops at every edge and reaches all 168 hours", () => {
    expect(walk({ day: 0, hour: 0 }, "ArrowUp", "ArrowLeft")).toEqual({ day: 0, hour: 0 });
    expect(walk({ day: 6, hour: 23 }, "ArrowDown", "ArrowRight")).toEqual({ day: 6, hour: 23 });

    const seen = new Set<string>();
    for (let row: WeekHour = { day: 0, hour: 0 }, rows = 0; rows < 10; rows += 1, row = walk(row, "ArrowDown")) {
      for (let at = row, steps = 0; steps < 30; steps += 1, at = walk(at, "ArrowRight")) seen.add(`${at.day} ${at.hour}`);
    }
    expect(seen.size).toBe(168);
  });

  it("leaves every other key to the window", () => {
    for (const key of ["Tab", "Enter", " ", "Escape", "PageDown", "a", "é"]) expect(movedOnHeatmap({ day: 4, hour: 9 }, key)).toBeNull();
  });
});

describe("the page a launch opens", () => {
  it("opens the window on Home, the tray's Meetings on meeting Home, and the other pages on themselves", () => {
    expect(launchPath("settings")).toBe("/home");
    expect(launchPath("meetings")).toBe("/meeting-home");
    expect(launchPath("history")).toBe("/history");
    expect(launchPath("microphone")).toBe("/microphone");
    expect(launchPath("setup")).toBe("/setup");
    expect(launchPath("updates")).toBe("/updates");
    expect(launchPath("transcription")).toBe("/transcription");
  });

  it("reopens the page an update handed over, unless this version has no such page", () => {
    expect(restoredPath("/updates")).toBe("/updates");
    expect(restoredPath("/meeting-home")).toBe("/meeting-home");
    expect(restoredPath("/meetings/live")).toBeNull();
    expect(restoredPath("/../etc")).toBeNull();
    expect(restoredPath(null)).toBeNull();
  });
});

describe("updates page", () => {
  const status = (extra: Partial<UpdateStatus>): UpdateStatus => ({ state: "idle", version: "", bytes_done: 0, bytes_total: 0, error: "", ...extra });

  it("tells a git checkout that it updates through git", () => {
    expect(describeUpdate(null, "0.2.0").description).toMatch(/git/);
  });

  it("shows whole percents while downloading, never past 100", () => {
    expect(describeUpdate(status({ state: "downloading", version: "0.3.0", bytes_done: 15_486_480, bytes_total: 30_972_960 }), "0.2.0")).toEqual({
      title: "Downloading Skryb 0.3.0",
      description: "50%",
    });
    expect(describeUpdate(status({ state: "downloading", version: "0.3.0", bytes_done: 30_972_959, bytes_total: 30_972_960 }), "0.2.0").description).toMatch(/^99%/);
    expect(describeUpdate(status({ state: "downloading", version: "0.3.0" }), "0.2.0").description).toMatch(/^0%/);
  });

  it("names the waiting version once it is ready", () => {
    expect(describeUpdate(status({ state: "ready", version: "0.3.0" }), "0.2.0").title).toBe("Skryb 0.3.0 is ready");
  });

  it("keeps naming the running version while checking, up to date, off or failed", () => {
    for (const state of ["checking", "up_to_date", "off", "failed", "idle"] as const) {
      expect(describeUpdate(status({ state }), "0.2.0").title).toBe("Skryb 0.2.0");
    }
  });
});

describe("how many words a dictation has", () => {
  it("says one word, not one words", () => {
    expect(words("Yes.")).toBe("1 word");
    expect(words("  Yes.  ")).toBe("1 word");
    expect(words("日本語のテキストも表示できるか確認してください。")).toBe("1 word");
  });

  it("counts none, a few and thousands", () => {
    expect(words("")).toBe("0 words");
    expect(words(" \n\t ")).toBe("0 words");
    expect(words("On it")).toBe("2 words");
    expect(words("Duplicate line\nDuplicate line")).toBe("4 words");
    expect(words(Array.from({ length: 1912 }, (_, at) => `word${at}`).join(" "))).toBe(`${(1912).toLocaleString()} words`);
  });
});

describe("a deleted dictionary row while it folds away", () => {
  const names = Array.from({ length: 3000 }, (_, at) => ({ written: at % 500 === 0 ? "Zoë Żółć 名前" : at % 7 === 0 ? "" : `Name ${at}` }));

  it("keeps its old place in the list that is shown, with every other row in order around it", () => {
    const gone = names[1200]!;
    const left = names.filter((name) => name !== gone);
    const shown = withLeaving(left, { item: gone, index: 1200 });
    expect(shown).toHaveLength(3000);
    expect(shown).toEqual(names);
    expect(shown[1200]).toBe(gone);
  });

  it("is shown first or last when it was the first or the last, and once more beside a duplicate of itself", () => {
    expect(withLeaving(names.slice(1), { item: names[0]!, index: 0 })[0]).toBe(names[0]);
    expect(withLeaving(names.slice(0, -1), { item: names.at(-1)!, index: 2999 }).at(-1)).toBe(names.at(-1));
    const twin = { written: "Name 5" };
    expect(withLeaving(names, { item: twin, index: 5 }).slice(4, 7)).toEqual([names[4], twin, names[5]]);
  });

  it("goes at the end when the list has grown shorter than its old place, and never changes the saved list", () => {
    const few = names.slice(0, 3);
    const shown = withLeaving(few, { item: names[40]!, index: 40 });
    expect(shown).toEqual([...few, names[40]]);
    expect(few).toHaveLength(3);
    expect(withLeaving([], { item: names[0]!, index: 9 })).toEqual([names[0]]);
  });

  it("leaves the list as it is when nothing is folding", () => {
    expect(withLeaving(names, null)).toBe(names);
  });
});

describe("a number rolling to a new value", () => {
  const steps = Array.from({ length: 2001 }, (_, at) => at / 2000);

  it("starts on the old number, ends exactly on the new one, and only ever moves towards it", () => {
    for (const [from, to] of [[1284, 1321], [0, 1], [999, 1002], [9_998, 10_041], [2_500_000, 2_500_037], [0.5, 61.5]] as const) {
      const values = steps.map((progress) => rolled(from, to, progress));
      expect(values[0]).toBe(from);
      expect(values.at(-1)).toBe(to);
      expect(values.every((value, at) => at === 0 || value >= values[at - 1]!)).toBe(true);
      expect(values.every((value) => value >= from && value <= to)).toBe(true);
    }
  });

  it("rolls down the same way when the number falls, as after deleting a dictation", () => {
    const values = steps.map((progress) => rolled(1321, 1284, progress));
    expect(values[0]).toBe(1321);
    expect(values.at(-1)).toBe(1284);
    expect(values.every((value, at) => at === 0 || value <= values[at - 1]!)).toBe(true);
  });

  it("stays on the old number for a frame timed before the roll began, and on the new one for any frame after it ended", () => {
    expect(rolled(1284, 1321, -0.02)).toBe(1284);
    expect(rolled(1284, 1321, -400)).toBe(1284);
    expect(rolled(1284, 1321, 1.0001)).toBe(1321);
    expect(rolled(1284, 1321, 9000)).toBe(1321);
  });

  it("covers most of the distance early: more than half by a quarter of the way through", () => {
    expect(rolled(0, 1000, 0.25)).toBeGreaterThan(500);
    expect(rolled(0, 1000, 0.5)).toBe(875);
  });

  it("does not move a number that has not changed", () => {
    expect(new Set(steps.map((progress) => rolled(37, 37, progress)))).toEqual(new Set([37]));
  });
});

describe("first-run setup", () => {
  const row = (id: string, status: SystemCheck["status"], detail = ""): SystemCheck => ({ id, title: id, value: "", status, detail, settings: "" });
  const fine = ["graphics", "npu", "memory", "disk", "microphone", "shortcut"].map((id) => row(id, id === "npu" ? "absent" : "ok"));
  const take = (extra: Partial<TrialResult> = {}): TrialResult => ({
    text: "Zürich first, then São Paulo and 東京.", audio_seconds: 4.2, transcribe_seconds: 0.4, peak_level: 0.71, problem: null, ...extra,
  });

  it("opens on the system check, and on it again for a step that does not exist", () => {
    expect(stepOf(new URLSearchParams(""))).toBe("check");
    expect(stepOf(new URLSearchParams("step=try"))).toBe("try");
    expect(stepOf(new URLSearchParams("step=billing"))).toBe("check");
    expect(stepOf(new URLSearchParams("step="))).toBe("check");
  });

  it("calls a PC ready when nothing is in the way, a missing NPU included", () => {
    expect(checkVerdict(fine)).toEqual({ tone: "success", headline: "Your PC is ready", problems: [] });
  });

  it("is still checking until every row has an answer, or while there are no rows yet", () => {
    expect(checkVerdict([]).headline).toBe("Checking your PC…");
    expect(checkVerdict([...fine.slice(2), row("graphics", "pending")]).tone).toBe("muted");
  });

  it("counts what must be fixed and lists only those rows, even while other rows are still being checked", () => {
    const low = row("disk", "blocker", "only 1.1 GB is free");
    const none = row("microphone", "blocker", "Plug in a microphone");
    expect(checkVerdict([low, row("graphics", "warning"), ...fine.slice(4)])).toEqual({ tone: "destructive", headline: "One thing to fix first", problems: [low] });
    expect(checkVerdict([row("graphics", "pending"), low, none]).headline).toBe("2 things to fix first");
  });

  it("lets a PC with only notes through, and says how many", () => {
    const verdict = checkVerdict([row("graphics", "warning"), row("memory", "warning"), ...fine.slice(3)]);
    expect(verdict.headline).toBe("Your PC can run Skryb. 2 things to know:");
    expect(verdict.problems).toHaveLength(2);
  });

  it("stays right over thousands of rows with the same id", () => {
    const many = Array.from({ length: 5000 }, (_, at) => row("disk", at % 1000 === 0 ? "blocker" : "ok"));
    expect(checkVerdict(many).headline).toBe("5 things to fix first");
  });

  it("says a silent microphone heard nothing, with or without a model", () => {
    expect(trialVerdict(take({ problem: "silent", text: null, transcribe_seconds: null, peak_level: 0.04 })).tone).toBe("destructive");
    expect(trialVerdict(take({ problem: "silent", text: "", peak_level: 0.04 }))).toMatchObject({ tone: "destructive", headline: "Skryb couldn't hear anything." });
  });

  it("says sound without words is not a microphone fault", () => {
    expect(trialVerdict(take({ problem: "no_words", text: "" })).headline).toBe("Skryb heard sound but no words.");
  });

  it("gives a slow model's real numbers and sends the user to a smaller one", () => {
    const verdict = trialVerdict(take({ problem: "slow", transcribe_seconds: 9.52 }));
    expect(verdict.headline).toBe("This model is too slow for your PC.");
    expect(verdict.detail).toBe("4.2 seconds of talking took 9.5 seconds to write. Pick a smaller model and try again.");
  });

  it("says how fast a good take came back", () => {
    expect(trialVerdict(take())).toMatchObject({ tone: "success", headline: "It works. 4.2 seconds of talking took 0.4 seconds to write." });
    expect(trialVerdict(take({ audio_seconds: 0, transcribe_seconds: 0 })).headline).toBe("It works. 0.0 seconds of talking took 0.0 seconds to write.");
  });

  it("passes the microphone alone when no model is downloaded yet, and says where to get one", () => {
    const verdict = trialVerdict(take({ text: null, transcribe_seconds: null }));
    expect(verdict.headline).toBe("Your microphone works.");
    expect(verdict.detail).toBe("Download a model on step 2, then come back to see it write.");
  });

  describe("while there is no model yet", () => {
    const model = (label: string, state?: Download["state"], minutes_left?: number) =>
      ({ name: label, label, installed: false, download: state ? { state, bytes_done: 1, bytes_total: 9, minutes_left, error: "" } : null }) as Model;
    const nothing = [model("Phonon 2.5 English"), model("Parakeet Ultra")];

    it("asks for a download when nothing is downloading, and says where unless the step is the one", () => {
      expect(missingModelNote(nothing, " on step 2")).toBe("Download a model on step 2 to finish setup.");
      expect(missingModelNote(nothing, "")).toBe("Download a model to finish setup.");
      expect(missingModelNote([], " on step 2")).toBe("Download a model on step 2 to finish setup.");
    });

    it("says what is downloading and how long is left, on every step", () => {
      for (const where of ["", " on step 2"] as const) {
        expect(missingModelNote([...nothing, model("Qwen3-ASR 1.7B", "downloading", 3)], where)).toBe(
          "Qwen3-ASR 1.7B is downloading, about 3 minutes left. You can finish setup when it's done.",
        );
        expect(missingModelNote([model("Qwen3-ASR 1.7B", "downloading")], where)).toBe("Qwen3-ASR 1.7B is downloading. You can finish setup when it's done.");
      }
    });

    it("says on every step when nothing comes from the server", () => {
      const silent = model("Phonon 2.5 English", "downloading", 3);
      silent.download!.silent = true;

      expect(missingModelNote([silent], " on step 2")).toBe(
        "Phonon 2.5 English is downloading, but nothing is coming from the server right now. You can finish setup when it's done.",
      );
    });

    it("names the one that is downloading, not the one waiting for it or one that stopped", () => {
      const models = [model("Phonon 2.5 English", "failed"), model("Qwen3-ASR 1.7B", "queued"), model("Parakeet Ultra", "downloading", 0)];

      expect(comingModel(models)?.label).toBe("Parakeet Ultra");
      expect(missingModelNote(models, "")).toBe("Parakeet Ultra is downloading, less than a minute left. You can finish setup when it's done.");
      expect(missingModelNote(models.slice(0, 2), "")).toBe("Qwen3-ASR 1.7B is waiting to download. You can finish setup when it's done.");
    });

    it("says when a download is paused or has stopped, and what to do about it", () => {
      expect(missingModelNote([model("Parakeet Ultra", "paused")], " on step 2")).toBe("The download is paused. Resume it on step 2 to finish setup.");
      expect(missingModelNote([model("Parakeet Ultra", "failed")], " on step 2")).toBe("The download stopped. Try again on step 2 to finish setup.");
      expect(missingModelNote([model("Parakeet Ultra", "failed")], "")).toBe("The download stopped. Try again to finish setup.");
    });

    it("tells a good microphone test to wait for the model instead of asking for a download", () => {
      const verdict = trialVerdict(take({ text: null, transcribe_seconds: null }), "Parakeet Ultra");

      expect(verdict.detail).toBe("Parakeet Ultra is still downloading. Try again when it's done, and you'll see it write.");
    });
  });

  it("marks each step on the rail done, in the way, or still to do", () => {
    expect(stepStates([], false, null)).toEqual({ check: "todo", model: "todo", try: "todo", privacy: "todo" });
    expect(stepStates(fine, true, take())).toEqual({ check: "done", model: "done", try: "done", privacy: "todo" });
    expect(stepStates([row("disk", "blocker")], false, take({ problem: "silent" }))).toMatchObject({ check: "problem", try: "problem" });
    expect(stepStates([row("graphics", "warning")], false, null).check).toBe("done");
  });

  it("leaves the try step still to do when only the microphone was checked, with no model to write the words", () => {
    expect(stepStates(fine, false, take({ text: null, transcribe_seconds: null })).try).toBe("todo");
    expect(stepStates(fine, false, take({ text: null, transcribe_seconds: null, problem: "silent" })).try).toBe("problem");
  });

  it("names the chosen microphone by its full label, and one Windows no longer lists by its name", () => {
    const microphones = [{ name: "Headset (Jabra Evolve2 65 Mon", label: "Headset (Jabra Evolve2 65 Mono)", connected: true, is_default: false, bluetooth: false }];
    expect(microphoneName(microphones, "")).toBe("Windows default");
    expect(microphoneName(microphones, "Headset (Jabra Evolve2 65 Mon")).toBe("Headset (Jabra Evolve2 65 Mono)");
    expect(microphoneName(microphones, "Mikrofon – Büro 🎙")).toBe("Mikrofon – Büro 🎙");
  });
});
