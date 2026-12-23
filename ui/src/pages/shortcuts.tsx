import { Plus, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { InlineError, KeyCaps, PageBody, PageTitle, Row, Rows, Section, TEXT_INSET, TwoColumnGrid } from "../components/parts";
import { Button } from "../components/ui/button";
import { Select } from "../components/ui/select";
import { Switch } from "../components/ui/switch";
import { api, errorText } from "../lib/api";
import { clashOf, endsOnKey, validateBindings, type BindingProblem } from "../lib/keys";
import { onBeforeClose } from "../lib/platform";
import { useServerEvent } from "../lib/sse";
import { useStore } from "../lib/store";
import type { Binding, BindingAction, BindingMode, Settings } from "../lib/types";
import { cn } from "../lib/utils";

const MODE_CHOICES = [
  { value: "toggle", label: "Tap" },
  { value: "hold", label: "Hold" },
];

const OPTIONAL: { action: BindingAction; title: string; description?: string }[] = [
  { action: "paste_last", title: "Paste the last dictation again" },
  { action: "copy_last", title: "Copy the last dictation" },
  { action: "undo_last", title: "Delete the last dictation", description: "Works until you move the cursor." },
  { action: "restore_raw", title: "Undo the clean-up", description: "Swaps the last dictation for the exact words Skryb heard." },
  { action: "toggle_meeting", title: "Start or stop a meeting" },
];

export function setBindingKeys(bindings: Binding[], index: number, keys: string): Binding[] {
  return bindings.map((binding, at) => (at === index ? { ...binding, keys } : binding));
}

/** The first shortcut for `action` takes `keys`; empty keys remove it. */
export function setOptionalKeys(bindings: Binding[], action: BindingAction, keys: string): Binding[] {
  const index = bindings.findIndex((binding) => binding.action === action);
  if (!keys) return bindings.filter((binding) => binding.action !== action);
  if (index >= 0) return setBindingKeys(bindings, index, keys);
  return [...bindings, { keys, mode: "press", action }];
}

/** What is wrong with the shortcuts, and with which of them. Nothing while one is recorded: its keys are still going down. */
export function shortcutProblem(bindings: Binding[], recording: boolean): BindingProblem | null {
  if (recording) return null;
  const filled = bindings.map((binding, index) => ({ binding, index })).filter(({ binding }) => binding.keys.trim());
  const problem = validateBindings(filled.map(({ binding }) => binding));
  return problem && { ...problem, index: filled[problem.index]?.index ?? -1 };
}

interface Capture {
  recordingRow: string | null;
  start: (row: string, apply: (keys: string) => void) => void;
  stop: () => void;
  error: { row: string; message: string } | null;
}

/** Records one shortcut at a time through the core, which pauses the app's own hotkeys meanwhile. */
export function useCapture(): Capture {
  const [recordingRow, setRecordingRow] = useState<string | null>(null);
  const [error, setError] = useState<Capture["error"]>(null);
  const apply = useRef<(keys: string) => void>(() => undefined);
  const rowRef = useRef<string | null>(null);

  const stop = useCallback(() => {
    if (rowRef.current === null) return;
    rowRef.current = null;
    setRecordingRow(null);
    void api.post("/api/shortcuts/capture", { on: false }).catch(() => undefined);
  }, []);

  const start = useCallback((row: string, onKeys: (keys: string) => void) => {
    apply.current = onKeys;
    rowRef.current = row;
    setRecordingRow(row);
    setError(null);
    api.post("/api/shortcuts/capture", { on: true }).catch((failure: unknown) => {
      rowRef.current = null;
      setRecordingRow(null);
      setError({ row, message: errorText(failure) });
    });
  }, []);

  useServerEvent((name, data) => {
    const row = rowRef.current;
    if (name !== "capture" || row === null) return;
    const event = data as { keys?: string; done?: boolean; error?: string; cancelled?: boolean };
    if (event.error && !event.cancelled) setError({ row, message: event.error });
    else if (event.keys && event.keys !== "esc") {
      apply.current(event.keys);
      if (!event.done && !endsOnKey(event.keys)) return;
    }
    stop();
  });

  useEffect(() => {
    if (recordingRow === null) return undefined;
    return onBeforeClose(() => api.post("/api/shortcuts/capture", { on: false }));
  }, [recordingRow]);
  useEffect(() => stop, [stop]);

  return { recordingRow, start, stop, error };
}

export function ShortcutField({
  keys,
  recording,
  onRecord,
  onStop,
  mode,
  onMode,
  onClear,
  clearLabel,
  clearDisabled,
}: {
  keys: string;
  recording: boolean;
  onRecord: () => void;
  onStop: () => void;
  mode?: BindingMode;
  onMode?: (mode: BindingMode) => void;
  onClear?: () => void;
  clearLabel?: string;
  clearDisabled?: boolean;
}) {
  return (
    <div className="flex items-center gap-2">
      <button
        onClick={recording ? onStop : onRecord}
        aria-label={recording ? "Recording a shortcut" : "Record a shortcut"}
        className={cn(
          "flex h-8 min-w-0 items-center rounded-md border bg-card px-2 text-left shadow-xs outline-none transition-colors hover:bg-accent/40 focus-visible:ring-2 focus-visible:ring-ring/40",
          // A row with a remove button fills its card, so that button meets the right edge the switches and buttons use.
          onClear ? "flex-1" : "w-[300px]",
          recording && "border-primary ring-2 ring-primary/20",
        )}
      >
        {recording ? <span className="text-[12.5px] text-primary">Press the keys or a mouse button…</span> : <KeyCaps combo={keys} />}
      </button>
      <Button variant="outline" className="w-[76px]" onClick={recording ? onStop : onRecord}>
        {recording ? "Stop" : "Record"}
      </Button>
      {mode && onMode ? (
        <Select label="Tap or hold" className="w-[92px]" value={mode} options={MODE_CHOICES} onChange={(value) => onMode(value as BindingMode)} />
      ) : onClear ? (
        <span className="w-[92px]" />
      ) : null}
      {onClear ? (
        <Button variant="ghost" size="icon" aria-label={clearLabel} title={clearLabel} disabled={clearDisabled} onClick={onClear}>
          <X />
        </Button>
      ) : null}
    </div>
  );
}

/** Under a shortcut: what is wrong with it, or else what its keys already do in other apps. */
function ShortcutNote({ error, keys }: { error: string; keys: string }) {
  if (error) return <InlineError>{error}</InlineError>;
  const clash = clashOf(keys);
  return clash ? <p className="selectable mt-2 text-[12.5px] text-muted-foreground">{clash}</p> : null;
}

export function ShortcutsPage() {
  const { settings, editSettings } = useStore();
  const capture = useCapture();
  const draft = settings?.draft;
  if (!draft) return <PageBody><PageTitle title="Shortcuts" /></PageBody>;

  const bindings = draft.hotkey_bindings;
  const editBindings = (update: (bindings: Binding[]) => Binding[]) =>
    editSettings((current: Settings) => ({ ...current, hotkey_bindings: update(current.hotkey_bindings) }));
  const problem = shortcutProblem(bindings, capture.recordingRow !== null);
  const dictation = bindings.map((binding, index) => ({ binding, index })).filter(({ binding }) => binding.action === "dictate");
  const errorFor = (row: string, index: number) =>
    (capture.error?.row === row ? capture.error.message : "") || (index >= 0 && problem?.index === index ? problem.message : "");

  const addDictation = () => {
    const index = bindings.length;
    editBindings((current) => [...current, { keys: "", mode: "toggle", action: "dictate" }]);
    capture.start(`dictate:${index}`, (keys) => editBindings((current) => setBindingKeys(current, index, keys)));
  };

  return (
    <PageBody>
      <PageTitle title="Shortcuts" />
      <TwoColumnGrid>
      <Section title="Dictation">
        <Rows>
          <Row
            stacked
            title="Dictate"
            description="Tap it to start and again to stop, or hold it while you talk."
            error={problem && problem.index === -1 ? problem.message : ""}
          >
            <div className="flex w-full flex-col gap-2">
              {dictation.map(({ binding, index }) => {
                const row = `dictate:${index}`;
                const error = errorFor(row, index);
                return (
                  <div key={row} className="[&>p]:mb-1.5">
                    <ShortcutField
                      keys={binding.keys}
                      recording={capture.recordingRow === row}
                      onRecord={() => capture.start(row, (keys) => editBindings((current) => setBindingKeys(current, index, keys)))}
                      onStop={capture.stop}
                      mode={binding.mode === "hold" ? "hold" : "toggle"}
                      onMode={(mode) => editBindings((current) => current.map((other, at) => (at === index ? { ...other, mode } : other)))}
                      onClear={() => {
                        capture.stop();
                        editBindings((current) => current.filter((_, at) => at !== index));
                      }}
                      clearLabel="Remove this shortcut"
                      clearDisabled={dictation.length <= 1}
                    />
                    <ShortcutNote error={error} keys={binding.keys} />
                  </div>
                );
              })}
              <Button variant="outline" size="sm" className="mt-1 self-start" onClick={addDictation}>
                <Plus />
                Add another
              </Button>
            </div>
          </Row>
          <Row title="Double-tap to keep recording" description="Tap a Hold shortcut twice and let go. Press it again to stop.">
            <Switch
              aria-label="Double-tap to keep recording"
              checked={draft.double_tap_locks_hold}
              onCheckedChange={(on) => editSettings((current) => ({ ...current, double_tap_locks_hold: on }))}
            />
          </Row>
        </Rows>
      </Section>

      <Section title="More shortcuts">
        <Rows>
          {OPTIONAL.map(({ action, title, description }) => {
            const index = bindings.findIndex((binding) => binding.action === action);
            const binding = bindings[index];
            const row = `optional:${action}`;
            const error = errorFor(row, index);
            return (
              <Row key={action} stacked title={title} description={description}>
                <div className="w-full">
                  <ShortcutField
                    keys={binding?.keys ?? ""}
                    recording={capture.recordingRow === row}
                    onRecord={() => capture.start(row, (keys) => editBindings((current) => setOptionalKeys(current, action, keys)))}
                    onStop={capture.stop}
                    onClear={() => {
                      capture.stop();
                      editBindings((current) => setOptionalKeys(current, action, ""));
                    }}
                    clearLabel="Turn this shortcut off"
                    clearDisabled={!binding}
                  />
                  <ShortcutNote error={error} keys={binding?.keys ?? ""} />
                </div>
              </Row>
            );
          })}
        </Rows>
        <p className={cn(TEXT_INSET, "mt-2.5 text-[12.5px] text-muted-foreground")}>
          You can use the middle mouse button too, or buttons 4 and 5.
        </p>
      </Section>
      </TwoColumnGrid>
    </PageBody>
  );
}
