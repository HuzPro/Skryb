import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, KeyRound, LoaderCircle, Trash2 } from "lucide-react";
import { useState, type KeyboardEvent } from "react";
import { api, errorText } from "../lib/api";
import { queries } from "../lib/queries";
import { useStore } from "../lib/store";
import type { CoachModel, CoachSettings, CoachStatus } from "../lib/types";
import { Row, Rows, Section } from "./parts";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Input } from "./ui/input";
import { Select } from "./ui/select";
import { Switch } from "./ui/switch";

const DEFAULT_COACH: CoachSettings = {
  enabled: false,
  model: "claude-opus-5-5",
  interval_seconds: 25,
  max_cost_usd: 2.5,
  auto_summarize: false,
};

const MODELS: { value: CoachModel; label: string }[] = [
  { value: "claude-sonnet-5-6", label: "Sonnet 5.6, cheapest" },
  { value: "claude-opus-5-5", label: "Opus 5.5" },
  { value: "claude-opus-5-6", label: "Opus 5.6, newest" },
  { value: "claude-fable-5-2", label: "Fable 5.2, best" },
];

// The models Anthropic only runs when it may keep what they are sent; it keeps nothing by default with the others.
const KEPT_30_DAYS: readonly CoachModel[] = ["claude-opus-5-6", "claude-fable-5-2"];

const INTERVALS: { value: string; label: string }[] = [
  { value: "15", label: "Every 15 seconds" },
  { value: "25", label: "Every 25 seconds" },
  { value: "45", label: "Every 45 seconds" },
  { value: "60", label: "Every 60 seconds" },
];

const CAPS: { value: string; label: string }[] = [
  { value: "0.5", label: "$0.50 per meeting" },
  { value: "1", label: "$1.00 per meeting" },
  { value: "2.5", label: "$2.50 per meeting" },
  { value: "5", label: "$5.00 per meeting" },
  { value: "0", label: "No limit" },
];

function capOptionValue(cap: number): string {
  if (cap <= 0) return "0";
  if (cap <= 0.5) return "0.5";
  if (cap <= 1.0) return "1";
  if (cap <= 2.5) return "2.5";
  return "5";
}

function intervalOptionValue(seconds: number): string {
  if (seconds <= 15) return "15";
  if (seconds <= 25) return "25";
  if (seconds <= 45) return "45";
  return "60";
}

/** Claude API key, model, cadence and summary toggle for the live meeting coach, under Settings -> General. */
export function MeetingCoachSettings() {
  const { settings, editSettings } = useStore();
  const client = useQueryClient();
  const statusQuery = useQuery(queries.coachStatus);
  const status = statusQuery.data;

  const [keyInput, setKeyInput] = useState("");
  const [replacing, setReplacing] = useState(false);
  const [busy, setBusy] = useState<"save" | "test" | "clear" | null>(null);
  const [note, setNote] = useState<{ text: string; error: boolean }>({ text: "", error: false });

  if (!settings) return null;
  const draft = settings.draft.coach ?? DEFAULT_COACH;
  const edit = (change: Partial<CoachSettings>) =>
    editSettings((current) => ({ ...current, coach: { ...(current.coach ?? DEFAULT_COACH), ...change } }));

  const saveKey = async () => {
    const trimmed = keyInput.trim();
    if (!trimmed) {
      setNote({ text: "Paste your Claude API key first.", error: true });
      return;
    }
    setBusy("save");
    setNote({ text: "", error: false });
    try {
      const updated = await api.put<CoachStatus>("/api/coach/api-key", { key: trimmed });
      client.setQueryData(["coach-status"], updated);
      setKeyInput("");
      setReplacing(false);
      setNote({ text: "API key saved.", error: false });
    } catch (error) {
      setNote({ text: errorText(error), error: true });
    } finally {
      setBusy(null);
    }
  };

  const removeKey = async () => {
    setBusy("clear");
    setNote({ text: "", error: false });
    try {
      const updated = await api.del<CoachStatus>("/api/coach/api-key");
      client.setQueryData(["coach-status"], updated);
      setReplacing(false);
      setKeyInput("");
      setNote({ text: "API key removed.", error: false });
    } catch (error) {
      setNote({ text: errorText(error), error: true });
    } finally {
      setBusy(null);
    }
  };

  const testKey = async () => {
    setBusy("test");
    setNote({ text: "", error: false });
    try {
      const reply = await api.post<{ message: string }>("/api/coach/test");
      setNote({ text: reply.message, error: false });
    } catch (error) {
      setNote({ text: errorText(error), error: true });
    } finally {
      setBusy(null);
    }
  };

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter") {
      event.preventDefault();
      void saveKey();
    } else if (event.key === "Escape" && replacing) {
      setReplacing(false);
      setKeyInput("");
      setNote({ text: "", error: false });
    }
  };

  const configured = status?.configured ?? false;
  const showInput = !configured || replacing;

  return (
    <Section
      title="Meeting coach"
      note="Claude can help during a meeting and write a summary afterwards. It uses your own Claude account, so you pay for it, and the meeting's text is sent to Anthropic. Nothing is sent until you turn this on or ask for a summary."
    >
      <Rows>
        <Row
          title="Coach me during meetings"
          description="You write down what you want from the meeting. Claude follows along and tells you what to ask or bring up."
        >
          <Switch
            aria-label="Coach me during meetings"
            checked={draft.enabled}
            onCheckedChange={(enabled) => edit({ enabled })}
          />
        </Row>

        <Row
          title="Claude API key"
          description={
            <>
              Kept encrypted on this PC, and left out when you export your settings.
              {!note.error && note.text ? (
                <span role="status" className="mt-1 block text-[12px] text-success">
                  {note.text}
                </span>
              ) : null}
            </>
          }
          stacked={showInput}
          error={note.error ? note.text : undefined}
        >
          {showInput ? (
            <div className="flex w-full flex-wrap items-center gap-2">
              <Input
                type="password"
                autoComplete="off"
                spellCheck={false}
                aria-label="Claude API key"
                placeholder="sk-ant-..."
                value={keyInput}
                onChange={(event) => setKeyInput(event.target.value)}
                onKeyDown={onKeyDown}
                className="min-w-[200px] flex-1 font-mono text-[12.5px]"
              />
              <Button size="sm" disabled={busy !== null} onClick={() => void saveKey()}>
                {busy === "save" ? <LoaderCircle className="animate-spin" /> : <KeyRound />}
                Save key
              </Button>
              {replacing ? (
                <Button
                  size="sm"
                  variant="ghost"
                  disabled={busy !== null}
                  onClick={() => {
                    setReplacing(false);
                    setKeyInput("");
                    setNote({ text: "", error: false });
                  }}
                >
                  Cancel
                </Button>
              ) : null}
            </div>
          ) : (
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="success" className="font-mono">
                <Check className="size-3" />
                {status?.hint || "Saved"}
              </Badge>
              <Button size="sm" variant="outline" disabled={busy !== null} onClick={() => void testKey()}>
                {busy === "test" ? <LoaderCircle className="animate-spin" /> : null}
                Test
              </Button>
              <Button size="sm" variant="outline" disabled={busy !== null} onClick={() => setReplacing(true)}>
                Change
              </Button>
              <Button
                size="icon-sm"
                variant="ghost"
                aria-label="Remove Claude API key"
                title="Remove Claude API key"
                disabled={busy !== null}
                onClick={() => void removeKey()}
                className="text-muted-foreground hover:text-destructive"
              >
                <Trash2 />
              </Button>
            </div>
          )}
        </Row>

        <Row
          title="Model"
          description={
            "An hour costs about $0.60 with Sonnet, $1.20 with Opus and $1.65 with Fable." +
            (KEPT_30_DAYS.includes(draft.model) ? " With this model, Anthropic keeps the meeting's text for 30 days." : "")
          }
        >
          <Select
            label="Coach model"
            className="w-[224px]"
            value={draft.model}
            options={MODELS}
            onChange={(value) => edit({ model: value as CoachModel })}
          />
        </Row>

        <Row title="Read the meeting">
          <Select
            label="Read the meeting"
            className="w-[224px]"
            value={intervalOptionValue(draft.interval_seconds)}
            options={INTERVALS}
            onChange={(value) => edit({ interval_seconds: Number(value) })}
          />
        </Row>

        <Row title="Spending limit" description="The coach stops when a meeting has cost about this much.">
          <Select
            label="Spending limit"
            className="w-[224px]"
            value={capOptionValue(draft.max_cost_usd)}
            options={CAPS}
            onChange={(value) => edit({ max_cost_usd: Number(value) })}
          />
        </Row>

        <Row
          title="Summarise every meeting"
          description="Claude writes a summary when the meeting ends."
        >
          <Switch
            aria-label="Summarise every meeting"
            checked={draft.auto_summarize}
            onCheckedChange={(auto_summarize) => edit({ auto_summarize })}
          />
        </Row>
      </Rows>
    </Section>
  );
}
