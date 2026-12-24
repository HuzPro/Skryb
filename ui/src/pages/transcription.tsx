import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { COHERE, COHERE_NANO, isCohere, JAIS, ModelCard, QWEN, useModels } from "../components/models";
import { ChoiceCards, Disclosure, PageBody, PageTitle, Row, Rows, Section, TEXT_INSET, TwoColumnGrid } from "../components/parts";
import { Select } from "../components/ui/select";
import { Switch } from "../components/ui/switch";
import { api } from "../lib/api";
import { cn } from "../lib/utils";
import { queries } from "../lib/queries";
import { useStore } from "../lib/store";
import type { Engines, Model, Settings, TranscriptionMode } from "../lib/types";

// The core's `OFFERED_LANGUAGES`.
export const LANGUAGES = [
  { value: "en", label: "English" },
  { value: "ar", label: "Arabic" },
  { value: "zh", label: "Chinese" },
  { value: "nl", label: "Dutch" },
  { value: "fr", label: "French" },
  { value: "de", label: "German" },
  { value: "el", label: "Greek" },
  { value: "it", label: "Italian" },
  { value: "ja", label: "Japanese" },
  { value: "ko", label: "Korean" },
  { value: "pl", label: "Polish" },
  { value: "pt", label: "Portuguese" },
  { value: "es", label: "Spanish" },
  { value: "vi", label: "Vietnamese" },
];

/** The downloaded model that makes the fewest mistakes in `language` once you stop: the core sends that one last. */
export function bestFor(language: string, models: Model[]): Model | undefined {
  return models.findLast((model) => model.installed && model.supports_batch && model.languages.includes(language));
}

/** Picking a language keeps a model that hears it, else picks the best one downloaded that does; with none, nothing changes. */
export function withLanguage(settings: Settings, language: string, models: Model[]): Settings {
  if (models.find((model) => model.name === settings.model_size)?.languages.includes(language)) return { ...settings, language };
  const best = bestFor(language, models);
  return best ? { ...settings, language, transcription_mode: "batch", model_size: best.name, engine: "auto" } : settings;
}

/** The line under Language: what it does for a Cohere model, or what to download for the `missing` ones, which no downloaded model hears. */
export function languageNote(modelInUse: string, missing: string[], models: Model[]): string | undefined {
  if (isCohere(modelInUse)) return "The one you speak most. Skryb notices when you speak another one.";
  const known = (model: Model) => missing.filter((language) => model.languages.includes(language)).length;
  const most = Math.max(0, ...models.map(known));
  const first = models.findLast((model) => most && known(model) === most);
  if (!first) return undefined;
  const others = LANGUAGES.filter(({ value }) => missing.includes(value) && !first.languages.includes(value)).map(
    ({ value, label }) => ` ${label} needs ${models.findLast((model) => model.languages.includes(value))?.label}.`,
  );
  return `For a language you can't pick, download ${isCohere(first.name) ? "a Cohere model" : first.label} first.${others.join("")}`;
}

/** A model that doesn't hear the language that is set gets one it does. */
export function fitLanguageToModel(settings: Settings, models: Model[]): Settings {
  const heard = models.find((model) => model.name === settings.model_size)?.languages;
  return !heard?.length || heard.includes(settings.language) ? settings : { ...settings, language: heard[0]! };
}

/** For whoever uses another model: what the one on this card does better, and what it can't do that theirs can. As measured, and only where it was. */
export function comparedWithYours(name: string, { model_size: yours, language }: Settings): string {
  if (name === COHERE && yours === QWEN) {
    const better = language === "ar" ? "In our test it made a third fewer mistakes in Arabic than Qwen3-ASR." : "It made fewer mistakes than Qwen3-ASR in our tests.";
    return `${better} Keep Qwen3-ASR for Urdu and Hindi, which this one doesn't know.`;
  }
  if (name === COHERE && yours === JAIS) return "In our test it made a sixth fewer mistakes in Arabic than Jais-ASR.";
  if (name === COHERE_NANO && yours === "parakeet-ultra") {
    return "It made fewer mistakes than Parakeet Ultra in our English tests. It doesn't know 16 of Ultra's languages, such as Czech, Russian and Swedish.";
  }
  if (name === COHERE_NANO && yours === "phonon-2.5-english") return "It made fewer mistakes than Phonon in our tests, and knows 13 more languages.";
  return "";
}

/** For whoever has Jais-ASR and a Cohere model: why the first is only in the way. */
export function noLongerNeeded(card: Model, models: Model[]): string {
  const better = models.findLast((model) => model.installed && isCohere(model.name));
  if (card.name !== JAIS || !better) return "";
  const but = better.name === COHERE_NANO ? ", except in Moroccan and Algerian Arabic" : "";
  return `${better.label} makes fewer mistakes in Arabic${but}. Deleting this one frees ${card.display_size} or more.`;
}

const TIERS = ["Small", "Medium", "Large"];

/** Dictation's lineup smallest first, then any model outside it in the order the core sent. */
export function byTier(models: Model[]): Model[] {
  const rank = (model: Model) => (model.tier ? TIERS.indexOf(model.tier) : TIERS.length);
  return [...models].sort((a, b) => rank(a) - rank(b));
}

export function fitsMode(model: Model, mode: TranscriptionMode): boolean {
  return mode === "streaming" ? model.supports_streaming : model.supports_batch;
}

/** Switching mode keeps the model when it can run in the new mode, else takes the best one that can: one downloaded, and one that hears the language. */
export function withMode(settings: Settings, mode: TranscriptionMode, models: Model[]): Settings {
  const current = models.find((model) => model.name === settings.model_size);
  if (current && fitsMode(current, mode)) return { ...settings, transcription_mode: mode };
  const candidates = models.filter((model) => fitsMode(model, mode));
  const best = (some: Model[]) => some.findLast((model) => model.languages.includes(settings.language)) ?? some.at(-1);
  const replacement = best(candidates.filter((model) => model.installed)) ?? best(candidates);
  return { ...settings, transcription_mode: mode, model_size: replacement?.name ?? settings.model_size, engine: "auto" };
}

export function useEngines(model: string | undefined): Engines | undefined {
  const engines = useQuery({ ...queries.engines(model ?? ""), enabled: Boolean(model) }).data;
  const probed = useRef(false);
  useEffect(() => {
    if (engines?.hardware.probe_pending && !probed.current) {
      probed.current = true;
      void api.post("/api/hardware/probe");
    }
  }, [engines]);
  return engines;
}

export function TranscriptionPage() {
  const { settings, editSettings } = useStore();
  const models = useModels() ?? [];
  const draft = settings?.draft;
  const engines = useEngines(draft?.model_size);
  if (!draft) return <PageBody><PageTitle title="Model" /></PageBody>;

  const hardware = engines?.hardware;
  const liveReason = !hardware || hardware.probe_pending
    ? "Checking your graphics card…"
    : hardware.streaming_supported
      ? ""
      : "Needs an NVIDIA RTX or GTX 16 card, or an AMD RX 7000 card or newer.";
  const shown = byTier(models.filter((model) => fitsMode(model, draft.transcription_mode)));
  const languages = LANGUAGES.map(({ value, label }) => ({ value, label, disabled: value !== draft.language && !bestFor(value, models) })).filter(
    ({ value, disabled }) => !disabled || models.some((model) => model.languages.includes(value)),
  );
  const missing = languages.filter((language) => language.disabled).map((language) => language.value);
  const candidates = engines?.candidates ?? [];
  const engineOptions = [
    { value: "auto", label: "Automatic" },
    ...candidates.map((candidate) => ({ value: candidate.id, label: candidate.recommended ? `${candidate.label} (recommended)` : candidate.label })),
  ];
  if (!engineOptions.some((option) => option.value === draft.engine)) engineOptions.push({ value: draft.engine, label: draft.engine });

  return (
    <PageBody>
      <PageTitle title="Model" />
      <TwoColumnGrid>
      <div>
      <Section title="When the text appears">
        <ChoiceCards
          label="When the text appears"
          value={draft.transcription_mode}
          onChange={(mode) => editSettings((current) => fitLanguageToModel(withMode(current, mode, models), models))}
          choices={[
            { value: "batch", title: "When you stop", description: "Works on every PC." },
            {
              value: "streaming",
              title: "While you talk",
              description: liveReason || "Fewer models can do this.",
              disabled: Boolean(liveReason) && draft.transcription_mode !== "streaming",
            },
          ]}
        />
      </Section>
      <Section title="Speech">
        <Rows>
          <Row
            title="Language"
            description={languageNote(draft.model_size, missing, models)}
          >
            <Select
              label="Language"
              className="w-56"
              value={draft.language}
              options={languages.some((language) => language.value === draft.language) ? languages : [...languages, { value: draft.language, label: draft.language }]}
              onChange={(language) => editSettings((current) => withLanguage(current, language, models))}
            />
          </Row>
          <Row
            title="More question marks"
            description="Adds one when it sounds like you asked something. Only Qwen3-ASR on a graphics card can do this."
          >
            <Switch aria-label="More question marks" checked={draft.question_marks} onCheckedChange={(on) => editSettings((current) => ({ ...current, question_marks: on }))} />
          </Row>
        </Rows>
        <Disclosure label="Advanced" defaultOpen={draft.engine !== "auto" || Boolean(engines?.pytorch)}>
          <Rows>
            <Row title="Runs on" description={candidates[0]?.reason ?? ""}>
              <Select
                label="Runs on"
                className="w-56"
                value={draft.engine}
                options={engineOptions}
                onChange={(engine) => editSettings((current) => ({ ...current, engine }))}
              />
            </Row>
          </Rows>
          {engines?.pytorch ? (
            <div className="mt-3">
              <ModelCard model={engines.pytorch} selected={false} onSelect={() => undefined} />
            </div>
          ) : null}
        </Disclosure>
      </Section>
      </div>
      <Section title="Models" note={shown.some((model) => model.tier === "Medium") ? "Medium and Large make fewer mistakes than Small, but need more from your PC." : undefined}>
        <div role="radiogroup" aria-label="Model" className="flex flex-col gap-3">
          {shown.map((model) => (
            <ModelCard
              key={model.name}
              model={model}
              note={comparedWithYours(model.name, settings.saved) || noLongerNeeded(model, models)}
              selected={model.name === draft.model_size}
              onSelect={() => editSettings((current) => fitLanguageToModel({ ...current, model_size: model.name, engine: "auto" }, models))}
            />
          ))}
          {models.length && !shown.length ? <p className={cn(TEXT_INSET, "text-[12.5px] text-muted-foreground")}>No model can do this yet.</p> : null}
        </div>
      </Section>
      </TwoColumnGrid>
    </PageBody>
  );
}
