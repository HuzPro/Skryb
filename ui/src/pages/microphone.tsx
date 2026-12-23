import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowDown, ArrowUp, Plus, RefreshCw, X } from "lucide-react";
import { useEffect, useRef, useState, type ComponentProps } from "react";
import { InlineError, NumberField, PageBody, PageTitle, Row, Rows, Section, TEXT_INSET, TwoColumnGrid } from "../components/parts";
import { Button } from "../components/ui/button";
import { Select, type Option } from "../components/ui/select";
import { Switch } from "../components/ui/switch";
import { api, errorText, windowsSettingsFor } from "../lib/api";
import { letCoreComeToTheFront, onBeforeClose } from "../lib/platform";
import { queries } from "../lib/queries";
import { onServerEvent } from "../lib/sse";
import { useStore } from "../lib/store";
import type { Duck, Microphone, RecordingSettings, Settings } from "../lib/types";
import { cn } from "../lib/utils";

const DUCK_CHOICES = [
  { value: "off", label: "Leave them alone" },
  { value: "lower", label: "Lower them" },
  { value: "mute", label: "Mute them" },
];
const METER_BARS = 12;
const NO_SIGNAL_AFTER_MS = 2000;
const OVER_BLUETOOTH = "Skryb gets more words wrong over Bluetooth. Your PC's microphone, or one on a cable, works better.";

export function useMicrophones(): { microphones: Microphone[]; rescan: () => Promise<void> } {
  const client = useQueryClient();
  const microphones = useQuery(queries.microphones).data ?? [];
  const rescan = async () => {
    client.setQueryData(["microphones"], await api.get<Microphone[]>("/api/microphones?rescan=1"));
  };
  return { microphones, rescan };
}

type MeterState = "listening" | "failed" | "silent";

let meterRequests: Promise<unknown> = Promise.resolve();

/** One at a time, so switching microphones never lets the old "off" land after the new "on". */
function sendMeter(device: string, on: boolean): Promise<unknown> {
  meterRequests = meterRequests.catch(() => undefined).then(() => api.post("/api/microphones/meter", { device, on }));
  return meterRequests;
}

async function openWindowsSettings(page: string): Promise<void> {
  await letCoreComeToTheFront();
  await api.post("/api/windows-settings", { page });
}

/** The button beside a microphone problem that `page` of Windows' settings fixes. */
export function OpenWindowsSettings({ page, ...button }: { page: string } & ComponentProps<typeof Button>) {
  return (
    <Button variant="link" {...button} onClick={() => void openWindowsSettings(page).catch(() => undefined)}>
      Open Windows settings
    </Button>
  );
}

/**
 * Streams the level of `device` into the bars while mounted; the core only holds the microphone open meanwhile.
 * The bars are no taller than the line of text they stand on, so what is below doesn't move when they appear.
 */
export function LevelMeter({ device }: { device: string }) {
  const bars = useRef<HTMLDivElement>(null);
  const [state, setState] = useState<MeterState>("listening");
  const [failure, setFailure] = useState<unknown>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let alive = true;
    let heard = false;
    setState("listening");
    const stopListening = onServerEvent((name, data) => {
      if (name !== "meter") return;
      if (!heard) setState("listening");
      heard = true;
      if (!bars.current) return;
      const lit = Math.round(Math.min(Math.max((data as { level: number }).level, 0), 1) * METER_BARS);
      Array.from(bars.current.children).forEach((bar, index) => {
        (bar as HTMLElement).style.opacity = index < lit ? "1" : "0.2";
      });
    });
    const turnOff = () => sendMeter(device, false);
    const forget = onBeforeClose(turnOff);
    sendMeter(device, true).catch((error: unknown) => {
      if (!alive) return;
      setFailure(error);
      setState("failed");
    });
    const watchdog = setTimeout(() => alive && !heard && setState((current) => (current === "listening" ? "silent" : current)), NO_SIGNAL_AFTER_MS);
    return () => {
      alive = false;
      stopListening();
      clearTimeout(watchdog);
      forget();
      void turnOff().catch(() => undefined);
    };
  }, [device, attempt]);
  // Coming back from Windows' settings, or from the app that had the microphone, is a reason to try again.
  useEffect(() => {
    if (state !== "failed") return;
    const again = () => setAttempt((count) => count + 1);
    window.addEventListener("focus", again);
    return () => window.removeEventListener("focus", again);
  }, [state]);

  const page = state === "failed" ? windowsSettingsFor(failure) : "";
  return (
    <div className="flex flex-wrap items-center gap-x-3">
      <span className={cn("text-[12.5px]", state === "failed" ? "text-destructive" : "text-primary")}>
        {state === "failed" ? errorText(failure) : "Say something."}
      </span>
      {state === "listening" ? (
        <div ref={bars} aria-hidden className="ml-auto flex h-[18px] items-center gap-[3px]">
          {Array.from({ length: METER_BARS }, (_, index) => (
            <span key={index} className="h-full w-[5px] rounded-full bg-primary opacity-20 transition-opacity duration-100" />
          ))}
        </div>
      ) : page ? (
        <OpenWindowsSettings page={page} className="text-[12.5px]" />
      ) : state === "silent" ? (
        <span className="ml-auto text-[12.5px] text-muted-foreground">No sound</span>
      ) : null}
    </div>
  );
}

interface MicChoice {
  name: string;
  label: string;
  note: string;
}

function microphoneChoices(microphones: Microphone[], chosen: string, model: string): MicChoice[] {
  const windowsDefault = microphones.find((microphone) => microphone.is_default);
  const choices: MicChoice[] = [
    {
      name: "",
      label: "Windows default",
      note: windowsDefault ? `Whichever one Windows uses. Right now that's ${windowsDefault.label}.` : "Whichever one Windows uses.",
    },
    ...microphones.map((microphone) => ({
      name: microphone.name,
      label: microphone.label,
      note: microphone.connected ? microphoneNote(microphones, microphone.name, model) : "Not connected.",
    })),
  ];
  if (chosen && !microphones.some((microphone) => microphone.name === chosen)) {
    choices.push({ name: chosen, label: `${chosen} (not connected)`, note: "Not connected." });
  }
  return choices;
}

/** The same choices one line each, for a dropdown: what Windows' default is now, and which are unplugged. */
export function microphoneOptions(microphones: Microphone[], chosen: string): Option[] {
  const windowsDefault = microphones.find((microphone) => microphone.is_default);
  const unplugged = (label: string) => `${label} (not connected)`;
  return [
    { value: "", label: windowsDefault ? `Windows default (${windowsDefault.label})` : "Windows default" },
    ...microphones.map((microphone) => ({ value: microphone.name, label: microphone.connected ? microphone.label : unplugged(microphone.label) })),
    ...(chosen && !microphones.some((microphone) => microphone.name === chosen) ? [{ value: chosen, label: unplugged(chosen) }] : []),
  ];
}

/** What to know about the *chosen* microphone: that it is on Bluetooth, which Qwen3-ASR copes with and these models don't. */
export function microphoneNote(microphones: Microphone[], chosen: string, model: string): string {
  const used = microphones.find((microphone) => (chosen ? microphone.name === chosen : microphone.is_default));
  return used?.bluetooth && /^(parakeet|phonon)/.test(model) ? OVER_BLUETOOTH : "";
}

/** One card per microphone, for first-run setup; the Microphone page has them in a dropdown. */
export function MicrophonePicker({ settings, onChoose }: { settings: Settings; onChoose: (name: string) => void }) {
  const { microphones, rescan } = useMicrophones();
  const [error, setError] = useState("");
  const chosenNote = microphoneNote(microphones, settings.input_device, settings.model_size);
  return (
    <>
      <div role="radiogroup" aria-label="Microphone" className="flex flex-col gap-3">
        {microphoneChoices(microphones, settings.input_device, settings.model_size).map((choice) => {
          const selected = choice.name === settings.input_device;
          return (
            <div
              key={choice.name || "default"}
              onClick={() => onChoose(choice.name)}
              className={cn(
                "surface rounded-xl border border-edge bg-card px-4 py-3 shadow-card transition-colors hover:bg-accent/40 has-[[role=radio]:focus-visible]:ring-2 has-[[role=radio]:focus-visible]:ring-ring/40",
                selected && "border-primary bg-selected hover:bg-selected",
              )}
            >
              <button role="radio" aria-checked={selected} className="block w-full text-left outline-none">
                <div className="text-[13.5px] font-medium">{choice.label}</div>
                {!selected && choice.note ? <div className="mt-0.5 text-[12.5px] text-muted-foreground">{choice.note}</div> : null}
              </button>
              {selected ? (
                <div className="mt-0.5">
                  <LevelMeter device={choice.name} />
                  {chosenNote ? <p className="mt-1 text-[12.5px] text-muted-foreground">{chosenNote}</p> : null}
                </div>
              ) : null}
            </div>
          );
        })}
      </div>
      <Button variant="link" className={cn(TEXT_INSET, "mt-3")} onClick={() => rescan().then(() => setError(""), (failure: unknown) => setError(errorText(failure)))}>
        Look for new microphones
      </Button>
      {error ? <div className={TEXT_INSET}><InlineError>{error}</InlineError></div> : null}
    </>
  );
}

type Cue = "start" | "stop";
const SLIDER_KEYS = new Set(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown"]);

/** Each preview plays the other tone, start then stop, the way a recording sounds. */
export function nextCue(last: Cue | null): Cue {
  return last === "start" ? "stop" : "start";
}

/** Letting go of the slider, or moving it with the keys, plays a tone at the new volume, like Windows does. */
function VolumeSlider({ value, disabled, onChange }: { value: number; disabled: boolean; onChange: (volume: number) => void }) {
  const last = useRef<Cue | null>(null);
  const preview = (volume: number) => {
    const cue = nextCue(last.current);
    last.current = cue;
    void api.post("/api/sounds/preview", { cue, volume }).catch(() => undefined);
  };
  return (
    <input
      aria-label="Sound volume"
      type="range"
      min={0}
      max={1}
      step={0.05}
      value={value}
      disabled={disabled}
      onChange={(event) => onChange(Number(event.target.value))}
      onPointerUp={(event) => preview(Number(event.currentTarget.value))}
      onKeyUp={(event) => SLIDER_KEYS.has(event.key) && preview(Number(event.currentTarget.value))}
      className="w-28 disabled:opacity-50"
    />
  );
}

export function MicrophonePage() {
  const { settings, editSettings } = useStore();
  const { microphones, rescan } = useMicrophones();
  const [scanError, setScanError] = useState("");
  const [testing, setTesting] = useState(false);
  const draft = settings?.draft;
  if (!draft) return <PageBody><PageTitle title="Microphone & sounds" /></PageBody>;

  const recording = draft.recording;
  const editRecording = (patch: Partial<RecordingSettings>) =>
    editSettings((current) => ({ ...current, recording: { ...current.recording, ...patch } }));
  const preferred = recording.preferred_devices;
  const connected = new Set(microphones.filter((microphone) => microphone.connected).flatMap((microphone) => [microphone.name, microphone.label]));
  const chosen = draft.input_device;
  const chosenFullName = microphones.find((microphone) => microphone.name === chosen)?.label ?? chosen;
  const canAdd = chosen !== "" && !preferred.includes(chosen) && !preferred.includes(chosenFullName);
  const move = (index: number, step: number) => {
    const order = [...preferred];
    const [moved] = order.splice(index, 1);
    if (moved === undefined) return;
    order.splice(index + step, 0, moved);
    editRecording({ preferred_devices: order });
  };

  return (
    <PageBody>
      <PageTitle title="Microphone & sounds" />
      <TwoColumnGrid>
      <Section title="Microphone">
        <Rows>
          <Row title="Microphone" note={microphoneNote(microphones, chosen, draft.model_size)} error={scanError}>
            {/* The dropdown keeps the right edge every other control on the page ends at; the button sits before it. */}
            <Button
              variant="ghost"
              size="icon"
              aria-label="Look for new microphones"
              title="Look for new microphones"
              onClick={() => rescan().then(() => setScanError(""), (failure: unknown) => setScanError(errorText(failure)))}
            >
              <RefreshCw />
            </Button>
            {/* Wide enough for a long name. In two narrow columns the title and the button keep the 12rem they need. */}
            <Select
              label="Microphone"
              className="w-[26rem] @min-[960px]:max-w-[calc(50cqw-12rem)]"
              align="end"
              value={chosen}
              options={microphoneOptions(microphones, chosen)}
              onChange={(name) => editSettings((current) => ({ ...current, input_device: name }))}
            />
          </Row>
          <Row title="Test" description={testing ? <LevelMeter device={chosen} /> : "See whether Skryb can hear you."}>
            <Button variant="outline" size="sm" onClick={() => setTesting((on) => !on)}>
              {testing ? "Stop test" : "Test microphone"}
            </Button>
          </Row>
          <Row title="Preferred microphones" description="Skryb uses the first one in the list that's plugged in.">
            <Button variant="outline" disabled={!canAdd} onClick={() => editRecording({ preferred_devices: [...preferred, chosenFullName] })}>
              <Plus />
              Add this one
            </Button>
          </Row>
          {preferred.map((name, index) => (
            <div key={name} className="flex items-center gap-3 px-4 py-1.5">
              <span className="w-5 text-[12.5px] text-muted-foreground tabular-nums">{index + 1}.</span>
              <span className="min-w-0 flex-1 truncate text-[13px]">
                {name}
                {connected.has(name) ? null : <span className="ml-2 text-[12px] text-muted-foreground">not connected</span>}
              </span>
              <Button variant="ghost" size="icon" aria-label={`Move ${name} up`} disabled={index === 0} onClick={() => move(index, -1)}>
                <ArrowUp />
              </Button>
              <Button variant="ghost" size="icon" aria-label={`Move ${name} down`} disabled={index === preferred.length - 1} onClick={() => move(index, 1)}>
                <ArrowDown />
              </Button>
              <Button
                variant="ghost"
                size="icon"
                aria-label={`Remove ${name}`}
                onClick={() => editRecording({ preferred_devices: preferred.filter((other) => other !== name) })}
              >
                <X />
              </Button>
            </div>
          ))}
        </Rows>
      </Section>

      <Section title="Recording">
        <Rows>
          <Row title="Boost quiet speech" description="Turns you up when you talk softly or sit far from the microphone.">
            <Switch aria-label="Boost quiet speech" checked={draft.boost_quiet_speech} onCheckedChange={(on) => editSettings((current) => ({ ...current, boost_quiet_speech: on }))} />
          </Row>
          <Row title="Warn when the microphone goes silent">
            <Switch aria-label="Warn when the microphone goes silent" checked={recording.warn_when_silent} onCheckedChange={(on) => editRecording({ warn_when_silent: on })} />
          </Row>
          <Row title="Longest recording">
            <NumberField
              label="Minutes"
              value={Math.round((recording.max_duration_seconds / 60) * 100) / 100}
              min={1}
              max={60}
              step={1}
              suffix="min, warn me"
              onChange={(minutes) => editRecording({ max_duration_seconds: minutes * 60 })}
            />
            <NumberField
              label="Warning seconds"
              value={recording.warn_before_cap_seconds}
              min={0}
              max={300}
              step={5}
              suffix="s before"
              onChange={(seconds) => editRecording({ warn_before_cap_seconds: seconds })}
            />
          </Row>
          <Row title="Play sounds" description="When a recording starts and stops, and when Skryb is ready.">
            <VolumeSlider
              value={recording.cue_volume}
              disabled={!recording.cues_enabled}
              onChange={(cue_volume) => editRecording({ cue_volume })}
            />
            <Switch aria-label="Play sounds" checked={recording.cues_enabled} onCheckedChange={(on) => editRecording({ cues_enabled: on })} />
          </Row>
          <Row title="Other apps while recording">
            <Select
              label="Other apps while recording"
              className="w-40"
              align="end"
              value={recording.duck_other_audio}
              options={DUCK_CHOICES}
              onChange={(value) => editRecording({ duck_other_audio: value as Duck })}
            />
          </Row>
        </Rows>
      </Section>
      </TwoColumnGrid>
    </PageBody>
  );
}
