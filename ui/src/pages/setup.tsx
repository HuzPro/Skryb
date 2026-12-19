import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, CircleX, LoaderCircle, Minus, RefreshCw, TriangleAlert, type LucideIcon } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link, useSearchParams } from "react-router";
import { Mark } from "../components/mark";
import { ModelCard, useModels } from "../components/models";
import { Card, Detail, InlineError, KeyCaps, PAGE_EDGE, PageTitle, Row, Rows, Section, StatusDot, TEXT_INSET, type Tone } from "../components/parts";
import { SIDEBAR } from "../components/shell";
import { Button } from "../components/ui/button";
import { Switch } from "../components/ui/switch";
import { api, errorText } from "../lib/api";
import { onBeforeClose, runBeforeClose, windowControls } from "../lib/platform";
import { useServerEvent } from "../lib/sse";
import { useStore } from "../lib/store";
import { USAGE_DATA_PROMISE } from "../lib/telemetry";
import type { CheckStatus, Microphone, Model, SystemCheck, TrialResult } from "../lib/types";
import { cn } from "../lib/utils";
import { MicrophonePicker, useMicrophones } from "./microphone";
import { setBindingKeys, ShortcutField, useCapture } from "./shortcuts";
import { byTier } from "./transcription";

export const STEPS = [
  { id: "check", label: "System check", note: "What Skryb found on this PC. Everything runs on this computer, and nothing is downloaded until you pick a model." },
  { id: "model", label: "Speech model", note: "Download one to start. You can change it later in Settings." },
  { id: "try", label: "Try it", note: "Pick your microphone and shortcut, then say a sentence to check that Skryb hears you." },
  { id: "privacy", label: "Privacy", note: "Nothing you say or type leaves this computer. This last choice is optional." },
] as const;
export type StepId = (typeof STEPS)[number]["id"];
export type StepState = "todo" | "done" | "problem";

/** A take left running ends by itself, so a forgotten microphone is not held open. */
const LONGEST_TRY_MS = 20_000;
const TRY_KEY = ["setup-try"];
/** The step's two columns: its choices, and beside them what they mean. One column in a narrow window. */
const COLUMNS = "grid gap-x-3 @min-[960px]:grid-cols-[minmax(0,3fr)_minmax(0,2fr)] @min-[960px]:items-start";

export function stepOf(search: URLSearchParams): StepId {
  const wanted = search.get("step");
  return STEPS.find((step) => step.id === wanted)?.id ?? "check";
}

/** The check in one line, and the rows behind it: what must be fixed, else what is worth knowing. */
export function checkVerdict(checks: SystemCheck[]): { tone: Tone; headline: string; problems: SystemCheck[] } {
  const blockers = checks.filter((check) => check.status === "blocker");
  const notes = checks.filter((check) => check.status === "warning");
  if (blockers.length) {
    return { tone: "destructive", headline: blockers.length === 1 ? "1 thing to fix before you go on" : `${blockers.length} things to fix before you go on`, problems: blockers };
  }
  if (!checks.length || checks.some((check) => check.status === "pending")) return { tone: "muted", headline: "Checking this PC...", problems: [] };
  if (notes.length) return { tone: "warning", headline: notes.length === 1 ? "This PC can run Skryb, with 1 note" : `This PC can run Skryb, with ${notes.length} notes`, problems: notes };
  return { tone: "success", headline: "This PC is ready for Skryb", problems: [] };
}

const seconds = (value: number) => `${value.toFixed(1)} s`;

/** What a try-it dictation showed, in plain words with its numbers, and what to do next. */
export function trialVerdict(result: TrialResult): { tone: Tone; headline: string; detail: string } {
  const spoken = `${seconds(result.audio_seconds)} of speech`;
  if (result.problem === "silent") {
    return {
      tone: "destructive",
      headline: "Skryb heard nothing from this microphone.",
      detail: "Check that it is not muted and is the one you are speaking into, or pick another microphone, then try again.",
    };
  }
  if (result.problem === "no_words") {
    return { tone: "warning", headline: "The microphone heard sound, but no words came out.", detail: "Say a full sentence, a little closer to the microphone, then try again." };
  }
  if (result.problem === "slow") {
    return {
      tone: "warning",
      headline: `${spoken} took ${seconds(result.transcribe_seconds ?? 0)} to write. This model is too slow for this PC.`,
      detail: "Pick a smaller model, then try again.",
    };
  }
  if (result.text === null || result.transcribe_seconds === null) {
    return {
      tone: "success",
      headline: "Your microphone works.",
      detail: "Download a model on step 2, then try again here to check the words and the speed.",
    };
  }
  return { tone: "success", headline: `That worked: ${spoken} came back in ${seconds(result.transcribe_seconds)}.`, detail: "From now on, dictations are typed where your cursor is." };
}

/** How each step stands, for the rail: done, something in the way, or still to do. */
export function stepStates(checks: SystemCheck[], chosenInstalled: boolean, tried: TrialResult | null): Record<StepId, StepState> {
  const verdict = checkVerdict(checks);
  return {
    check: verdict.tone === "destructive" ? "problem" : verdict.tone === "muted" ? "todo" : "done",
    model: chosenInstalled ? "done" : "todo",
    // Done once a model has written a take; a microphone that passed on its own is only half of it.
    try: tried?.problem ? "problem" : tried?.text != null ? "done" : "todo",
    privacy: "todo",
  };
}

export function microphoneName(microphones: Microphone[], chosen: string): string {
  if (!chosen) return "Windows default";
  return microphones.find((microphone) => microphone.name === chosen)?.label ?? chosen;
}

/** The rows of the system check for the microphone and shortcuts chosen so far; asked again when hardware or microphones change. */
function useSystemCheck() {
  const { settings } = useStore();
  const client = useQueryClient();
  const draft = settings?.draft;
  const bindings = draft?.hotkey_bindings ?? [];
  const device = draft?.input_device ?? "";
  useServerEvent((name) => {
    if (name !== "hardware" && name !== "microphones") return;
    void client.invalidateQueries({ queryKey: ["system-check"] });
    void client.invalidateQueries({ queryKey: ["models"] });
  });
  return useQuery({
    queryKey: ["system-check", device, JSON.stringify(bindings)],
    queryFn: async () => (await api.post<{ checks: SystemCheck[] }>("/api/setup/check", { bindings, input_device: device })).checks,
    enabled: Boolean(draft),
    placeholderData: keepPreviousData,
  });
}

function useTried(): TrialResult | null {
  return useQuery<TrialResult | null>({ queryKey: TRY_KEY, queryFn: () => null }).data ?? null;
}

function useChosenModel(): { models: Model[]; chosen: Model | undefined } {
  const { settings } = useStore();
  const models = (useModels() ?? []).filter((model) => model.supports_batch);
  return { models, chosen: models.find((model) => model.name === settings?.draft.model_size) };
}

/** Setup's steps where the app has its sidebar: numbered, each showing whether it is done. */
export function SetupRail() {
  const [search] = useSearchParams();
  const current = stepOf(search);
  const states = stepStates(useSystemCheck().data ?? [], Boolean(useChosenModel().chosen?.installed), useTried());
  return (
    <aside style={{ width: SIDEBAR.standard }} className="surface-float relative flex shrink-0 flex-col border-r border-[var(--sidebar-edge)] bg-sidebar">
      <div data-tauri-drag-region className="flex h-10 shrink-0 items-center gap-2 px-4">
        <span className="pointer-events-none flex">
          <Mark />
        </span>
        <span className="pointer-events-none text-[13px] font-semibold">Skryb</span>
      </div>
      <nav aria-label="Setup steps" className="px-2 pt-3">
        <ol className="flex flex-col gap-0.5">
          {STEPS.map((step, index) => {
            const active = step.id === current;
            const state = states[step.id];
            return (
              <li key={step.id}>
                <Link
                  to={{ search: `?step=${step.id}` }}
                  draggable={false}
                  aria-current={active ? "step" : undefined}
                  className={cn(
                    "flex h-8 items-center gap-2.5 rounded-nav px-2.5 text-[13px] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground",
                    active && "bg-[var(--nav-active)] font-medium text-foreground shadow-[0_0_0_1px_var(--edge)] hover:bg-[var(--nav-active)]",
                  )}
                >
                  <span
                    className={cn(
                      "grid size-[18px] shrink-0 place-items-center rounded-full border text-[10.5px] font-semibold tabular-nums",
                      state === "done" ? "border-success text-success" : state === "problem" ? "border-destructive text-destructive" : active ? "border-primary text-primary" : "border-input",
                    )}
                  >
                    {state === "done" ? <Check aria-label="Done" className="size-3" strokeWidth={3} /> : index + 1}
                  </span>
                  <span className="label-centred">{step.label}</span>
                </Link>
              </li>
            );
          })}
        </ol>
      </nav>
    </aside>
  );
}

const STATUS: Record<CheckStatus, { icon: LucideIcon; tone: string; label: string }> = {
  ok: { icon: Check, tone: "text-success", label: "Fine" },
  warning: { icon: TriangleAlert, tone: "text-warning", label: "Worth knowing" },
  blocker: { icon: CircleX, tone: "text-destructive", label: "Needs fixing" },
  absent: { icon: Minus, tone: "text-muted-foreground/70", label: "Not there" },
  pending: { icon: LoaderCircle, tone: "text-muted-foreground", label: "Checking" },
};

function CheckRow({ check }: { check: SystemCheck }) {
  const { icon: Icon, tone, label } = STATUS[check.status];
  return (
    <div className="flex items-start gap-3 px-4 py-3">
      <Icon aria-label={label} className={cn("mt-[3px] size-4 shrink-0", tone, check.status === "pending" && "motion-safe:animate-spin")} />
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-0.5">
          <span className="text-[13.5px] font-medium">{check.title}</span>
          <span className="selectable min-w-0 text-[13px] break-words tabular-nums">{check.value}</span>
        </div>
        {check.detail ? <div className={cn("mt-0.5 text-[12.5px]", check.status === "blocker" ? "text-destructive" : "text-muted-foreground")}>{check.detail}</div> : null}
      </div>
    </div>
  );
}

const FACTS = "grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-[12.5px]";

function CheckStep({ checks, models }: { checks: SystemCheck[]; models: Model[] }) {
  const verdict = checkVerdict(checks);
  const pick = models.find((model) => model.recommended);
  return (
    <div className={COLUMNS}>
      <Section title="This PC">
        <Rows>{checks.length ? checks.map((check) => <CheckRow key={check.id} check={check} />) : <div className="px-4 py-3 text-[12.5px] text-muted-foreground">Checking...</div>}</Rows>
      </Section>
      <Section title="What it means">
        <Card className="px-4 py-3.5">
          <p aria-live="polite" className="flex items-center gap-2 text-[13.5px] font-medium">
            <StatusDot tone={verdict.tone} />
            {verdict.headline}
          </p>
          {verdict.problems.length ? (
            <ul className="mt-2.5 flex flex-col gap-2 text-[12.5px]">
              {verdict.problems.map((check) => (
                <li key={check.id}>
                  <span className="font-medium">{check.title}: </span>
                  <span className="text-muted-foreground">{check.detail}</span>
                </li>
              ))}
            </ul>
          ) : null}
          {pick && verdict.tone !== "destructive" ? (
            <p className="mt-2.5 text-[12.5px] text-muted-foreground">
              Skryb suggests the {pick.tier ?? ""} model for this PC: {pick.name}, a {pick.display_size} download. You choose on the next step.
            </p>
          ) : null}
        </Card>
      </Section>
    </div>
  );
}

function ModelStep({ models, checks, chosenName, onChoose }: { models: Model[]; checks: SystemCheck[]; chosenName: string; onChoose: (name: string) => void }) {
  const facts = checks.filter((check) => ["graphics", "npu", "memory", "disk"].includes(check.id));
  return (
    <div className={COLUMNS}>
      <Section title="Models">
        <div role="radiogroup" aria-label="Speech model" className="flex flex-col gap-3">
          {byTier(models).map((model) => (
            <ModelCard key={model.name} model={model} selected={model.name === chosenName && model.installed} onSelect={() => onChoose(model.name)} />
          ))}
        </div>
      </Section>
      <Section title="This PC">
        <Card className="px-4 py-3.5">
          <dl className={FACTS}>
            {facts.map((check) => (
              <Detail key={check.id} term={check.title}>
                {check.value}
              </Detail>
            ))}
          </dl>
          <p className="mt-2.5 text-[12.5px] text-muted-foreground">
            Small is the fastest and the lightest, Large the most accurate.
            {models.some((model) => model.recommended) ? " The one marked for this PC is Skryb's usual pick for the hardware the check found." : null}
          </p>
        </Card>
      </Section>
    </div>
  );
}

/** Say a sentence into the box: the core listens on `device`, then says what `model` wrote and how long it took. No model yet: the microphone alone is checked. */
function TryCard({ device, model, onSmallerModel, onTake }: { device: string; model: string; onSmallerModel: () => void; onTake: () => void }) {
  const client = useQueryClient();
  const result = useTried();
  const [state, setState] = useState<"idle" | "listening" | "working">("idle");
  const [error, setError] = useState("");
  const level = useRef<HTMLDivElement>(null);
  const listening = useRef(false);
  // Leaving mid-take only lets go of the microphone: with no model named, nothing is loaded or written.
  const off = (write = true) => api.post<TrialResult>("/api/setup/try", { device, model: write ? model : "", on: false });
  const latestOff = useRef(off);
  latestOff.current = off;

  useServerEvent((name, data) => {
    if (name !== "meter" || !listening.current || !level.current) return;
    level.current.style.transform = `scaleX(${Math.min(Math.max((data as { level: number }).level, 0), 1)})`;
  });

  const start = async () => {
    setError("");
    client.setQueryData(TRY_KEY, null);
    try {
      await api.post("/api/setup/try", { device, model, on: true });
      listening.current = true;
      setState("listening");
    } catch (failure) {
      setError(errorText(failure));
    }
  };
  const stop = async () => {
    if (!listening.current) return;
    listening.current = false;
    setState("working");
    try {
      client.setQueryData(TRY_KEY, await latestOff.current());
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setState("idle");
      onTake();
    }
  };
  const latestStop = useRef(stop);
  latestStop.current = stop;

  useEffect(() => {
    if (state !== "listening") return;
    const timer = setTimeout(() => void latestStop.current(), LONGEST_TRY_MS);
    return () => clearTimeout(timer);
  }, [state]);
  useEffect(() => {
    const release = async () => {
      if (listening.current) await latestOff.current(false);
    };
    const forget = onBeforeClose(release);
    return () => {
      forget();
      void release().catch(() => undefined);
      listening.current = false;
    };
  }, []);

  const verdict = result ? trialVerdict(result) : null;
  return (
    <Card className="px-4 py-3.5">
      <div
        role="group"
        aria-label="What Skryb heard"
        className={cn("selectable min-h-[112px] rounded-md border border-input bg-background px-2.5 py-2 text-[13.5px] whitespace-pre-wrap", !result?.text && "text-muted-foreground")}
      >
        {state === "listening"
          ? "Listening. Say a sentence, then press Stop."
          : state === "working"
            ? model && !result
              ? "Loading the model and writing it out. The first time takes a little longer."
              : "Writing it out..."
            : result?.text || "Press Start and say a sentence, for example: Move the review to Thursday at ten."}
      </div>
      <div aria-hidden className={cn("mt-2 h-1 overflow-hidden rounded-full bg-muted transition-opacity", state !== "listening" && "opacity-0")}>
        <div ref={level} className="h-full origin-left rounded-full bg-primary" style={{ transform: "scaleX(0)" }} />
      </div>
      <div className="mt-2.5 flex items-center gap-3">
        {state === "listening" ? (
          <Button variant="outline" onClick={() => void stop()}>
            Stop
          </Button>
        ) : (
          <Button disabled={state === "working"} onClick={() => void start()}>
            {result ? "Try again" : "Start"}
          </Button>
        )}
        {result?.problem === "slow" ? (
          <Button variant="outline" onClick={onSmallerModel}>
            Pick a smaller model
          </Button>
        ) : null}
      </div>
      <div aria-live="polite">
        {verdict ? (
          <div className="enter-fade mt-3 border-t pt-3">
            <p className="flex items-start gap-2 text-[13.5px] font-medium">
              <span className="flex h-5 items-center">
                <StatusDot tone={verdict.tone} />
              </span>
              {verdict.headline}
            </p>
            <p className="mt-0.5 pl-3.5 text-[12.5px] text-muted-foreground">{verdict.detail}</p>
          </div>
        ) : null}
      </div>
      {error ? <InlineError>{error}</InlineError> : null}
    </Card>
  );
}

/** First run: check the PC, pick a model, try a dictation, then hand back to the core. */
export function SetupPage() {
  const { settings, editSettings, saveSettings, saveError } = useStore();
  const { models, chosen } = useChosenModel();
  const { microphones, rescan } = useMicrophones();
  const check = useSystemCheck();
  const capture = useCapture();
  const [search, setSearch] = useSearchParams();
  const [finishing, setFinishing] = useState(false);
  // A take ends the microphone picker's own level meter with it; a new key has the picker listen again.
  const [takes, setTakes] = useState(0);
  const [error, setError] = useState("");
  const page = useRef<HTMLDivElement>(null);
  const draft = settings?.draft;
  const firstInstalled = models.find((model) => model.installed);
  const current = stepOf(search);
  const at = STEPS.findIndex((step) => step.id === current);
  const step = STEPS[at]!;

  useEffect(() => {
    if (draft && !chosen?.installed && firstInstalled) {
      editSettings((settings) => ({ ...settings, model_size: firstInstalled.name, transcription_mode: "batch", engine: "auto" }));
    }
  }, [draft, chosen, firstInstalled, editSettings]);
  useEffect(() => {
    page.current?.closest("main")?.scrollTo({ top: 0 });
  }, [current]);

  if (!draft) return null;
  const dictateIndex = draft.hotkey_bindings.findIndex((binding) => binding.action === "dictate");
  const dictate = draft.hotkey_bindings[dictateIndex];
  const checks = check.data ?? [];
  const go = (id: StepId) => setSearch({ step: id });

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

  const content: Record<StepId, ReactNode> = {
    check: <CheckStep checks={checks} models={models} />,
    model: (
      <ModelStep
        models={models}
        checks={checks}
        chosenName={draft.model_size}
        onChoose={(name) => editSettings((settings) => ({ ...settings, model_size: name, transcription_mode: "batch", engine: "auto" }))}
      />
    ),
    try: (
      <div className={COLUMNS}>
        <div>
          <Section title="Microphone">
            <MicrophonePicker key={takes} settings={draft} onChoose={(name) => editSettings((settings) => ({ ...settings, input_device: name }))} />
          </Section>
          <Section title="Dictation shortcut" note="Press it once to start dictating and again to stop.">
            <ShortcutField
              keys={dictate?.keys ?? ""}
              recording={capture.recordingRow === "setup"}
              onRecord={() =>
                capture.start("setup", (keys) =>
                  editSettings((settings) => ({
                    ...settings,
                    hotkey_bindings:
                      dictateIndex >= 0 ? setBindingKeys(settings.hotkey_bindings, dictateIndex, keys) : [...settings.hotkey_bindings, { keys, mode: "toggle", action: "dictate" }],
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
        </div>
        <Section title="Say a sentence">
          <TryCard device={draft.input_device} model={chosen?.installed ? chosen.name : ""} onSmallerModel={() => go("model")} onTake={() => setTakes((count) => count + 1)} />
        </Section>
      </div>
    ),
    privacy: (
      <div className={COLUMNS}>
        <Section title="Optional: usage data" note="Off unless you turn it on. It stays on this computer, and you can change it in Settings.">
          <Rows>
            <Row title="Keep usage data" description={USAGE_DATA_PROMISE}>
              <Switch aria-label="Keep usage data" checked={draft.telemetry} onCheckedChange={(telemetry) => editSettings((settings) => ({ ...settings, telemetry }))} />
            </Row>
          </Rows>
        </Section>
        <Section title="Your choices">
          <Card className="px-4 py-3.5">
            <dl className={cn(FACTS, "items-center")}>
              <Detail term="Model">{chosen?.installed ? `${chosen.name} (${chosen.display_size})` : "None downloaded yet"}</Detail>
              <Detail term="Microphone">{microphoneName(microphones, draft.input_device)}</Detail>
              <Detail term="Shortcut">
                <KeyCaps combo={dictate?.keys ?? ""} />
              </Detail>
            </dl>
          </Card>
        </Section>
      </div>
    ),
  };

  return (
    <div ref={page} className={cn(PAGE_EDGE, "w-full max-w-[1260px] pb-10")}>
      <PageTitle title={at === 0 ? "Welcome to Skryb" : step.label}>
        {current === "check" ? (
          <Button variant="outline" disabled={check.isFetching} onClick={() => void rescan().catch(() => undefined).then(() => check.refetch())}>
            <RefreshCw className={cn("size-3.5", check.isFetching && "motion-safe:animate-spin")} />
            Re-check
          </Button>
        ) : null}
      </PageTitle>
      <p className={cn(TEXT_INSET, "max-w-[720px] text-[13px] text-muted-foreground")}>{step.note}</p>

      <div key={current} className="enter-fade">
        {content[current]}
      </div>

      <div className={cn(TEXT_INSET, "mt-8 flex items-center justify-end gap-3 border-t pt-4")}>
        {error || saveError ? (
          <span className="mr-auto text-[12.5px] text-destructive">{error || saveError}</span>
        ) : !chosen?.installed && at > 0 ? (
          <span className="mr-auto text-[12.5px] text-muted-foreground">{current === "model" ? "Download a model to finish setup." : "Download a model on step 2 to finish setup."}</span>
        ) : null}
        {at > 0 ? (
          <Button variant="outline" onClick={() => go(STEPS[at - 1]!.id)}>
            Back
          </Button>
        ) : null}
        {at < STEPS.length - 1 ? (
          <Button onClick={() => go(STEPS[at + 1]!.id)}>Continue</Button>
        ) : (
          <Button disabled={!chosen?.installed || finishing} onClick={() => void finish()}>
            {finishing ? "Finishing..." : "Finish"}
          </Button>
        )}
      </div>
    </div>
  );
}
