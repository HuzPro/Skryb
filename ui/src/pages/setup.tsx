import { useEffect, useState } from "react";
import { ModelCard, useModels } from "../components/models";
import { InlineError, PAGE_EDGE, Row, Rows, Section, TEXT_INSET } from "../components/parts";
import { Button } from "../components/ui/button";
import { Switch } from "../components/ui/switch";
import { api, errorText } from "../lib/api";
import { runBeforeClose, windowControls } from "../lib/platform";
import { useStore } from "../lib/store";
import { USAGE_DATA_PROMISE } from "../lib/telemetry";
import { cn } from "../lib/utils";
import { MicrophonePicker } from "./microphone";
import { setBindingKeys, ShortcutField, useCapture } from "./shortcuts";

/** First run: pick a model, a microphone and a shortcut, then hand back to the core. */
export function SetupPage() {
  const { settings, editSettings, saveSettings, saveError } = useStore();
  const models = (useModels() ?? []).filter((model) => model.supports_batch);
  const capture = useCapture();
  const [finishing, setFinishing] = useState(false);
  const [error, setError] = useState("");
  const draft = settings?.draft;
  const chosen = models.find((model) => model.name === draft?.model_size);
  const firstInstalled = models.find((model) => model.installed);

  useEffect(() => {
    if (draft && !chosen?.installed && firstInstalled) {
      editSettings((current) => ({ ...current, model_size: firstInstalled.name, transcription_mode: "batch", engine: "auto" }));
    }
  }, [draft, chosen, firstInstalled, editSettings]);

  if (!draft) return null;
  const dictateIndex = draft.hotkey_bindings.findIndex((binding) => binding.action === "dictate");
  const dictate = draft.hotkey_bindings[dictateIndex];

  const finish = async () => {
    setFinishing(true);
    setError("");
    try {
      if (!(await saveSettings())) return;
      await api.post("/api/setup/done");
      await runBeforeClose();
      windowControls.close();
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setFinishing(false);
    }
  };

  return (
    <div className={cn(PAGE_EDGE, "w-full max-w-[780px] pb-10")}>
      <h1 className={cn(TEXT_INSET, "page-title")}>Welcome to Skryb</h1>
      <p className={cn(TEXT_INSET, "mt-1 text-[13px] text-muted-foreground")}>
        Three quick choices and you are ready to dictate. Everything runs on this computer; nothing is sent anywhere.
      </p>

      <Section title="1. Speech model" note="Download one to start. You can change it later.">
        <div role="radiogroup" aria-label="Speech model" className="flex flex-col gap-3">
          {models.map((model) => (
            <ModelCard
              key={model.name}
              model={model}
              selected={model.name === draft.model_size && model.installed}
              onSelect={() => editSettings((current) => ({ ...current, model_size: model.name, transcription_mode: "batch", engine: "auto" }))}
            />
          ))}
        </div>
      </Section>

      <Section title="2. Microphone">
        <MicrophonePicker settings={draft} onChoose={(name) => editSettings((current) => ({ ...current, input_device: name }))} />
      </Section>

      <Section title="3. Dictation shortcut" note="Press it once to start dictating and again to stop.">
        <ShortcutField
          keys={dictate?.keys ?? ""}
          recording={capture.recordingRow === "setup"}
          onRecord={() =>
            capture.start("setup", (keys) =>
              editSettings((current) => ({
                ...current,
                hotkey_bindings:
                  dictateIndex >= 0 ? setBindingKeys(current.hotkey_bindings, dictateIndex, keys) : [...current.hotkey_bindings, { keys, mode: "toggle", action: "dictate" }],
              })),
            )
          }
          onStop={capture.stop}
        />
        {capture.error ? (
          <div className={TEXT_INSET}>
            <InlineError>{capture.error.message}</InlineError>
          </div>
        ) : null}
      </Section>

      <Section title="Optional: usage data" note="Off unless you turn it on. It stays on this computer, and you can change it in Settings.">
        <Rows>
          <Row title="Keep usage data" description={USAGE_DATA_PROMISE}>
            <Switch aria-label="Keep usage data" checked={draft.telemetry} onCheckedChange={(telemetry) => editSettings((current) => ({ ...current, telemetry }))} />
          </Row>
        </Rows>
      </Section>

      <div className={cn(TEXT_INSET, "mt-8 flex items-center justify-end gap-3 border-t pt-4")}>
        {error || saveError ? <span className="mr-auto text-[12.5px] text-destructive">{error || saveError}</span> : null}
        {!chosen?.installed ? <span className="text-[12.5px] text-muted-foreground">Download a model to continue.</span> : null}
        <Button disabled={!chosen?.installed || finishing} onClick={() => void finish()}>
          {finishing ? "Finishing..." : "Finish"}
        </Button>
      </div>
    </div>
  );
}
