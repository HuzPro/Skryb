import { describe, expect, it } from "vitest";
import { reduceEvent, type Snapshot } from "./events";
import type { AppInfo, Model, Settings } from "./types";

const model = (name: string, installed = false): Model => ({
  name,
  label: name,
  display_size: "2.5 GB",
  description: "",
  installed,
  supports_batch: true,
  supports_streaming: false,
  languages: ["en"],
  license_id: null,
  download: null,
});

const app: AppInfo = {
  version: "0.9.0",
  state: "idle",
  engine: { ready: true, loading: false, error: null, model: "parakeet-tdt-0.6b-v3" },
  first_run: false,
  diagnostics_directory: "D:\\logs",
  history_directory: "D:\\logs",
  pill_default_position: [0.5, 1],
  update: null,
  meeting_recording: false,
};

const models = [model("parakeet-tdt-0.6b-v3", true), model("qwen3-asr-1.7b"), model("phonon-2.5-english")];

describe("server events", () => {
  it("moves the progress of the downloading model and leaves the others alone", () => {
    const { snapshot, refetch } = reduceEvent({ models }, "download", {
      name: "qwen3-asr-1.7b", state: "downloading", bytes_done: 500, bytes_total: 1630, minutes_left: 3, error: "",
    });
    expect(snapshot.models?.[1]?.download).toEqual({ state: "downloading", bytes_done: 500, bytes_total: 1630, minutes_left: 3, error: "" });
    expect(snapshot.models?.[0]).toBe(models[0]);
    expect(snapshot.models?.[2]).toBe(models[2]);
    expect(refetch).toEqual([]);
  });

  it("tells when the server sends nothing, and forgets it with the next piece", () => {
    const at = (silent: boolean) => ({ name: "qwen3-asr-1.7b", state: "downloading", bytes_done: 500, bytes_total: 1630, minutes_left: null, silent, error: "" });
    const waiting = reduceEvent({ models }, "download", at(true)).snapshot;

    expect(waiting.models?.[1]?.download).toMatchObject({ state: "downloading", bytes_done: 500, silent: true });
    expect(reduceEvent(waiting, "download", at(false)).snapshot.models?.[1]?.download).toMatchObject({ silent: false });
  });

  it("marks a finished download installed and asks for a fresh model list", () => {
    const { snapshot, refetch } = reduceEvent({ models }, "download", {
      name: "qwen3-asr-1.7b", state: "completed", bytes_done: 1630, bytes_total: 1630, error: "",
    });
    expect(snapshot.models?.[1]).toMatchObject({ installed: true, download: null });
    expect(refetch).toEqual(["models", "engines", "meetings"]); // it can bring what another way to run or a meeting needs
  });

  it("clears the bar of a cancelled download and keeps a failed one with its reason", () => {
    const cancelled = reduceEvent({ models }, "download", { name: "phonon-2.5-english", state: "cancelled", bytes_done: 0, bytes_total: 0, error: "" });
    expect(cancelled.snapshot.models?.[2]?.download).toBeNull();
    const failed = reduceEvent({ models }, "download", { name: "phonon-2.5-english", state: "failed", bytes_done: 9, bytes_total: 3100, error: "Disk full" });
    expect(failed.snapshot.models?.[2]?.download).toMatchObject({ state: "failed", error: "Disk full" });
  });

  it("marks a deleted model not installed and asks for a fresh list", () => {
    const { snapshot, refetch } = reduceEvent({ models }, "download", { name: "parakeet-tdt-0.6b-v3", state: "deleted", bytes_done: 0, bytes_total: 0, error: "" });
    expect(snapshot.models?.[0]).toMatchObject({ installed: false, download: null });
    expect(refetch).toEqual(["models", "engines", "meetings"]);
  });

  it("refetches the microphones when one is plugged in", () => {
    expect(reduceEvent({ models }, "microphones", { name: "USB Microphone (Røde NT-USB Mini)", will_be_used: true })).toEqual({ snapshot: { models }, refetch: ["microphones"] });
  });

  it("asks again when a download names no model it knows, as PyTorch's does", () => {
    const { snapshot, refetch } = reduceEvent({ models }, "download", { name: "pytorch", state: "downloading", bytes_done: 1, bytes_total: 2, error: "" });
    expect(snapshot.models).toBe(models);
    expect(refetch).toEqual(["models", "engines"]);
    expect(reduceEvent({}, "download", { name: "x", state: "downloading", bytes_done: 1, bytes_total: 2, error: "" }).refetch).toEqual(["models", "engines"]);
  });

  it("asks which ways to run there are, and what meetings need now, once a model has loaded or failed", () => {
    const after = (state: string) => reduceEvent({ app }, "engine", { state, error: null, model: "qwen3-asr-1.7b" }).refetch;
    const all = ["engines", "models", "meetings"];
    expect([after("loading"), after("ready"), after("failed")]).toEqual([[], all, all]);
  });

  it("ends on the last of a thousand progress events", () => {
    let snapshot: Snapshot = { models };
    for (let done = 0; done <= 1000; done++) {
      snapshot = reduceEvent(snapshot, "download", { name: "phonon-2.5-english", state: "downloading", bytes_done: done, bytes_total: 1000, error: "" }).snapshot;
    }
    expect(snapshot.models?.[2]?.download?.bytes_done).toBe(1000);
    expect(snapshot.models?.[0]).toBe(models[0]);
  });

  it("reads the core's engine event, where state and flags come together", () => {
    const failed = reduceEvent({ app }, "engine", { state: "failed", loading: false, ready: false, error: "Model file missing", model: "phonon-2.5-english" });
    expect(failed.snapshot.app?.engine).toEqual({ ready: false, loading: false, error: "Model file missing", model: "phonon-2.5-english" });
    const ready = reduceEvent({ app }, "engine", { state: "ready", loading: false, ready: true, error: null, model: "phonon-2.5-english" });
    expect(ready.snapshot.app?.engine).toEqual({ ready: true, loading: false, error: null, model: "phonon-2.5-english" });
  });

  it("follows the engine through loading, ready and failed in either event shape", () => {
    const loading = reduceEvent({ app }, "engine", { state: "loading", error: null, model: "qwen3-asr-1.7b" }).snapshot.app?.engine;
    expect(loading).toEqual({ ready: false, loading: true, error: null, model: "qwen3-asr-1.7b" });
    const ready = reduceEvent({ app }, "engine", { loading: false, ready: true, error: null, model: "m" }).snapshot.app?.engine;
    expect(ready).toMatchObject({ ready: true, loading: false });
    const failed = reduceEvent({ app }, "engine", { state: "failed", error: "CUDA out of memory" }).snapshot.app?.engine;
    expect(failed).toEqual({ ready: false, loading: false, error: "CUDA out of memory", model: "parakeet-tdt-0.6b-v3" });
    const failedWithoutReason = reduceEvent({ app }, "engine", { state: "failed", error: "" }).snapshot.app?.engine;
    expect(failedWithoutReason?.error).toBe("The model didn't load.");
  });

  it("asks for the app info when an engine event arrives before it", () => {
    expect(reduceEvent({}, "engine", { state: "ready" })).toEqual({ snapshot: {}, refetch: ["app"] });
  });

  it("replaces app and settings wholesale", () => {
    const next = { ...app, state: "recording" as const };
    expect(reduceEvent({ app }, "app", next).snapshot.app).toBe(next);
    const settings = { model_size: "parakeet-tdt-0.6b-v3", boost_quiet_speech: false } as Settings;
    expect(reduceEvent({}, "settings", settings).snapshot.settings).toBe(settings);
  });

  it("asks which models meetings need when a setting changes, as their language is one", () => {
    expect(reduceEvent({ models }, "settings", {} as Settings).refetch).toEqual(["models", "meetings"]);
  });

  it("refetches history after a new dictation or a wipe, not after a retry", () => {
    expect(reduceEvent({}, "history", { event: "changed" }).refetch).toEqual(["history"]);
    expect(reduceEvent({}, "history", { event: "deleted_all" }).refetch).toEqual(["history"]);
    expect(reduceEvent({}, "history", { event: "retry_done", id: "a", text: "b" }).refetch).toEqual([]);
  });

  it("refetches engine candidates when the hardware probe reports", () => {
    expect(reduceEvent({}, "hardware", { probe_pending: false }).refetch).toEqual(["engines", "models", "meetings"]);
  });

  it("changes nothing for heartbeats, meter levels and unknown events", () => {
    const snapshot: Snapshot = { app, models };
    for (const name of ["heartbeat", "meter", "capture", "something-new"]) {
      expect(reduceEvent(snapshot, name, { level: 0.4 })).toEqual({ snapshot, refetch: [] });
    }
  });
});
