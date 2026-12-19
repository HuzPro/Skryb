import { useQuery } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { Link } from "react-router";
import { ActivityHeatmap, Bars, Card, Detail, dayBars, firstDayLabel, KeyCaps, PAGE_EDGE, PageTitle, parseIsoDate, Section, Segmented, Stat, StatusDot, TEXT_INSET, type Bar } from "../components/parts";
import { useEngineStatus } from "../components/shell";
import { Button } from "../components/ui/button";
import { queries } from "../lib/queries";
import { useStore } from "../lib/store";
import type { BindingMode, HistoryUsage, Usage } from "../lib/types";
import { cn, formatSaved, versusUsual } from "../lib/utils";
import { LevelMeter, useMicrophones } from "./microphone";

/** The typing speed time saved is measured against, in words a minute. */
export const TYPING_WPM = 40;

const HOW_IT_FIRES: Record<BindingMode, string> = {
  toggle: "Press to start, press again to stop",
  hold: "Hold while you talk",
  press: "Press once",
};

/** An estimate: typing the words at 40 words a minute, less all the time spent recording, lost recordings included; never below nothing. */
export function timeSaved(usage: Pick<Usage, "words" | "seconds"> & { lost_seconds?: number }): number {
  return Math.max(0, (usage.words / TYPING_WPM) * 60 - usage.seconds - (usage.lost_seconds ?? 0));
}

function MoreLink({ to, children }: { to: string; children: ReactNode }) {
  return (
    <Link to={to} draggable={false} className="mt-3 inline-block text-[12.5px] font-medium text-primary hover:underline">
      {children}
    </Link>
  );
}

function EngineCard() {
  const status = useEngineStatus();
  const saved = useQuery(queries.settings).data;
  const engine = status.app?.engine;
  return (
    <Card className="px-4 py-4">
      <h2 className="mb-2.5 text-[13px] font-semibold text-muted-foreground">Status</h2>
      <p className="flex items-center gap-2 text-[15px] font-medium">
        <StatusDot tone={status.tone} />
        {status.label}
      </p>
      <dl className="mt-3 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-[12.5px]">
        <Detail term="Model">{engine?.model || saved?.model_size || "No model"}</Detail>
        <Detail term="Runs on">{engine?.device ?? (engine?.ready ? "Not reported by this engine" : "Not loaded yet")}</Detail>
      </dl>
      {engine?.device_note ? <p className="mt-2 text-[12.5px] text-warning">{engine.device_note}</p> : null}
      <MoreLink to="/transcription">Change the model</MoreLink>
    </Card>
  );
}

function DictateCard() {
  const { settings } = useStore();
  const { microphones } = useMicrophones();
  const [testing, setTesting] = useState(false);
  const saved = settings?.saved;
  const shortcuts = saved?.hotkey_bindings.filter((binding) => binding.action === "dictate" && binding.keys.trim()) ?? [];
  const device = saved?.input_device ?? "";
  const microphone = device ? (microphones.find((candidate) => candidate.name === device)?.label ?? device) : "Windows default";
  return (
    <Card className="px-4 py-4">
      <h2 className="mb-2.5 text-[13px] font-semibold text-muted-foreground">Dictate</h2>
      {shortcuts.length ? (
        <ul className="flex flex-col gap-2">
          {shortcuts.map((binding) => (
            <li key={`${binding.keys}-${binding.mode}`} className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <KeyCaps combo={binding.keys} />
              <span className="text-[12.5px] text-muted-foreground">{HOW_IT_FIRES[binding.mode]}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-[12.5px] text-muted-foreground">{saved ? "No dictation shortcut is set." : "Loading…"}</p>
      )}
      <div className="mt-4 border-t pt-3">
        <div className="flex items-center gap-3">
          <span className="min-w-0 flex-1 truncate text-[12.5px]" title={microphone}>
            <span className="text-muted-foreground">Microphone </span>
            {microphone}
          </span>
          <Button variant="outline" size="sm" onClick={() => setTesting((on) => !on)} disabled={!saved}>
            {testing ? "Stop the test" : "Test the microphone"}
          </Button>
        </div>
        {testing ? (
          <div className="mt-2.5">
            <LevelMeter device={device} />
          </div>
        ) : null}
      </div>
      <MoreLink to="/shortcuts">Change the shortcuts</MoreLink>
    </Card>
  );
}

/** "1 word", "1,912 words", and from ten thousand on "169K words". */
export function count(value: number, one: string, many: string): string {
  const number = value >= 10_000 ? new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 }).format(value) : value.toLocaleString();
  return `${number} ${value === 1 ? one : many}`;
}

/** Words a minute of recording, pauses and all; null until there is a second of recording to measure. */
export function dictationPace(usage: Pick<Usage, "words" | "seconds">): number | null {
  return usage.seconds >= 1 ? Math.round(usage.words / (usage.seconds / 60)) : null;
}

/** The line under the streak: the longest run, or how one starts. */
export function streakNote(streak: number, longest: number): string {
  if (!longest) return "Starts with your next dictation";
  return longest > streak ? `Longest ${count(longest, "day", "days")}` : "Your longest yet";
}

/** Recordings that typed something, as a whole percentage; null below ten recordings. */
export function reliability({ typed, empty, failed }: HistoryUsage["reliability"]): number | null {
  const recorded = typed + empty + failed;
  return recorded >= 10 ? Math.floor((typed / recorded) * 100) : null;
}

type ChartMetric = "words" | "saved" | "pace";
type ChartRange = "30d" | "12w" | "1y";

const METRIC_OPTIONS: { value: ChartMetric; label: string }[] = [
  { value: "words", label: "Words" },
  { value: "saved", label: "Time saved" },
  { value: "pace", label: "Pace" },
];

const RANGE_OPTIONS: { value: ChartRange; label: string }[] = [
  { value: "30d", label: "30d" },
  { value: "12w", label: "12w" },
  { value: "1y", label: "1y" },
];

function metricValue(metric: ChartMetric, words: number, seconds: number): number {
  if (metric === "words") return words;
  if (metric === "saved") return Math.round(timeSaved({ words, seconds }));
  return seconds >= 1 ? Math.round(words / (seconds / 60)) : 0;
}

function weekBars(words: number[], seconds: number[], metric: ChartMetric, anchor: Date): Bar[] {
  const monday = new Date(anchor.getFullYear(), anchor.getMonth(), anchor.getDate() - ((anchor.getDay() + 6) % 7));
  return words.map((w, index) => {
    const back = words.length - 1 - index;
    const start = new Date(monday.getFullYear(), monday.getMonth(), monday.getDate() - back * 7);
    const label = back === 0 ? "This week" : `Week of ${start.toLocaleDateString(undefined, { day: "numeric", month: "short" })}`;
    return { value: metricValue(metric, w, seconds[index] ?? 0), label };
  });
}

function monthBars(words: number[], seconds: number[], labels: string[], metric: ChartMetric): Bar[] {
  return words.map((w, index) => ({
    value: metricValue(metric, w, seconds[index] ?? 0),
    label: index === words.length - 1 ? `${labels[index] ?? "This month"} (so far)` : (labels[index] ?? ""),
  }));
}

function UsageSection() {
  const usage = useQuery(queries.usage).data;
  const { settings } = useStore();
  const [metric, setMetric] = useState<ChartMetric>("words");
  const [range, setRange] = useState<ChartRange>("30d");
  const saved = settings?.saved;
  if (!usage) {
    return (
      <Section title="Your dictation">
        <p className="text-[12.5px] text-muted-foreground">Loading…</p>
      </Section>
    );
  }
  const { all, week, today, month } = usage;
  const pace = dictationPace(month);
  const reliable = reliability(usage.reliability);
  const { empty, failed } = usage.reliability;
  const retention = saved?.history_retention_days ?? 0;
  const anchor = parseIsoDate(usage.today_date);
  const words = (value: number) => count(value, "word", "words");
  const losses = [empty ? `${empty} empty` : "", failed ? `${failed} failed` : ""].filter(Boolean).join(", ");

  const daysSeconds = usage.days_seconds ?? usage.days.map(() => 0);
  const weeksWords = usage.weeks_words ?? [];
  const weeksSeconds = usage.weeks_seconds ?? weeksWords.map(() => 0);
  const monthsWords = usage.months_words ?? [];
  const monthsSeconds = usage.months_seconds ?? monthsWords.map(() => 0);
  const monthLabels = usage.month_labels ?? [];

  const formatMetric = (value: number) =>
    metric === "words" ? words(value) : metric === "saved" ? (value > 0 ? formatSaved(value) : "0s") : value > 0 ? `${value} wpm` : "–";

  let bars: Bar[];
  let axis: [string, string];
  let chartTitle: string;
  let usual: number | null = null;
  if (range === "12w" && weeksWords.length) {
    bars = weekBars(weeksWords, weeksSeconds, metric, anchor);
    axis = [bars[0]?.label.replace(/^Week of /, "") ?? "", "This week"];
    chartTitle = metric === "words" ? "Words a week, last 12 weeks" : metric === "saved" ? "Time saved a week, last 12 weeks" : "Dictation pace, last 12 weeks";
  } else if (range === "1y" && monthsWords.length) {
    bars = monthBars(monthsWords, monthsSeconds, monthLabels, metric);
    axis = [monthLabels[0] ?? "", monthLabels[monthLabels.length - 1] ?? "This month"];
    chartTitle = metric === "words" ? "Words a month, last 12 months" : metric === "saved" ? "Time saved a month, last 12 months" : "Dictation pace, last 12 months";
  } else {
    const dayValues = usage.days.map((w, i) => metricValue(metric, w, daysSeconds[i] ?? 0));
    bars = dayBars(dayValues, anchor);
    axis = [firstDayLabel(usage.days.length, anchor), "Today"];
    chartTitle = metric === "words" ? "Words a day, last 30 days" : metric === "saved" ? "Time saved a day, last 30 days" : "Dictation pace, last 30 days";
    usual = metric === "words" ? usage.usual_day : null;
  }

  const todayDetail = [
    count(today.dictations, "dictation", "dictations"),
    today.words === 0 && (today.not_saved ?? 0) > 0 ? "text not kept" : "",
    usage.usual_day ? `usual day ${count(usage.usual_day, "word", "words")}` : "",
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <Section title="Your dictation">
      <div className="grid grid-cols-2 gap-3 @min-[860px]:grid-cols-4">
        <Stat label="Today so far" value={words(today.words)} detail={todayDetail} rolls={{ to: today.words, format: words }} />
        <Stat
          label="This week so far"
          value={words(week.words)}
          detail={
            versusUsual(week.words, usage.usual_week) ??
            [count(week.dictations, "dictation", "dictations"), week.words === 0 && (week.not_saved ?? 0) > 0 ? "text not kept" : ""].filter(Boolean).join(" · ")
          }
        />
        <Stat label={retention ? `Last ${retention} days` : "All time"} value={words(all.words)} detail={`≈${formatSaved(timeSaved(all))} saved vs typing`} />
        <Stat label="Streak" value={count(usage.streak, "day", "days")} detail={streakNote(usage.streak, usage.longest_streak)} />
      </div>
      {/* The same four columns as the row above, the chart across three: every card edge here meets one up there. */}
      <div className="mt-3 grid gap-3 @min-[860px]:grid-cols-4">
        <Bars
          className="@min-[860px]:col-span-3"
          title={chartTitle}
          bars={bars}
          format={formatMetric}
          axis={axis}
          usual={usual}
          headerControls={
            <>
              <Segmented label="Chart metric" className="w-[216px]" value={metric} options={METRIC_OPTIONS} onChange={setMetric} />
              {weeksWords.length || monthsWords.length ? (
                <Segmented label="Chart range" className="w-[126px]" value={range} options={RANGE_OPTIONS} onChange={setRange} />
              ) : null}
            </>
          }
        />
        <div className="grid grid-cols-2 gap-3 @min-[860px]:grid-cols-1">
          <Stat label="Dictation pace" value={pace === null ? "–" : `${pace} wpm`} detail={`Pauses included · typing ≈${TYPING_WPM}`} />
          <Stat
            label="Typical dictation"
            value={usage.typical_words === null ? "–" : words(usage.typical_words)}
            detail={usage.typical_seconds === null ? undefined : `about ${Math.round(usage.typical_seconds)} s recorded`}
          />
          <Stat
            className="col-span-2 @min-[860px]:col-span-1"
            label="Recordings that typed"
            value={reliable === null ? "–" : `${reliable}%`}
            detail={reliable === null ? "Needs 10 recordings in 30 days" : losses ? `Last 30 days · ${losses}` : "None empty or failed"}
          />
        </div>
      </div>
      {usage.heatmap?.length === 7 ? <ActivityHeatmap matrix={usage.heatmap} className="mt-3" /> : null}
      <p className={cn(TEXT_INSET, "mt-2.5 text-[12.5px] text-muted-foreground")}>
        Time saved is an estimate: the same words typed at {TYPING_WPM} a minute, less all time spent recording. From{" "}
        <Link to="/history" draggable={false} className="font-medium text-primary hover:underline">
          History
        </Link>
        {saved?.capture_content === false ? ", which isn't saving new dictations." : "."}
      </p>
    </Section>
  );
}

/** Dictation's Home: whether it is ready, how to start it, and how much it has saved you. */
export function DictationHomePage() {
  return (
    <div className={cn(PAGE_EDGE, "w-full max-w-[1880px] pb-10")}>
      <PageTitle title="Dictation" />
      <div className="mt-4 grid gap-3 @min-[700px]:grid-cols-2">
        <EngineCard />
        <DictateCard />
      </div>
      <UsageSection />
    </div>
  );
}
