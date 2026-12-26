import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, FileDown, FileUp, FolderOpen, Trash2 } from "lucide-react";
import { useState, type ReactNode } from "react";
import { useLocation, useNavigate } from "react-router";
import { AgentAccess } from "../components/agents";
import { MeetingCoachSettings } from "../components/coach-settings";
import { installDescription, installTitle, useInstall } from "../components/install";
import { PAGE_TITLE, PageBody, ProgressBar, Row, Rows, Section, Segmented, TwoColumnGrid } from "../components/parts";
import { useAppInfo } from "../components/shell";
import { Button } from "../components/ui/button";
import { Switch } from "../components/ui/switch";
import { api, errorText } from "../lib/api";
import { chooseOpenPath, chooseSavePath } from "../lib/platform";
import { queries } from "../lib/queries";
import { useStore } from "../lib/store";
import { deleteUsageData, USAGE_DATA_PROMISE } from "../lib/telemetry";
import type { Appearance, Colourway, Theme, UpdateStatus } from "../lib/types";
import { cn } from "../lib/utils";

const THEMES: { value: Theme; label: string }[] = [
  { value: "default", label: "Default" },
  { value: "glass", label: "Glass" },
  { value: "material", label: "Material" },
  { value: "paper", label: "Paper" },
];

const APPEARANCES: { value: Appearance; label: string }[] = [
  { value: "system", label: "System" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
];

type Tab = "general" | "privacy";
const TABS: { value: Tab; label: string }[] = [
  { value: "general", label: "General" },
  { value: "privacy", label: "Privacy" },
];

const events = (count: number) => `${count.toLocaleString()} ${count === 1 ? "use" : "uses"}`;

/** The usage data row's title: "Nothing counted yet", "1 use counted", "1,234 uses counted". */
export function keptTitle(kept: number): string {
  return kept ? `${events(kept)} counted` : "Nothing counted yet";
}

/** Usage data: the switch that keeps it, how much is kept, and exporting or deleting all of it. */
function UsageData() {
  const { settings, editSettings, confirm } = useStore();
  // Asked again each time Settings opens, and each time the window's own events are kept (telemetry.ts).
  const kept = useQuery({ ...queries.telemetry, staleTime: 0 }).data?.events ?? 0;
  const [note, setNote] = useState({ text: "", error: false });
  const draft = settings?.draft;
  if (!draft) return null;
  const act = async (work: () => Promise<string>) => {
    try {
      setNote({ text: await work(), error: false });
    } catch (error) {
      setNote({ text: errorText(error), error: true });
    }
  };
  const exportData = () =>
    act(async () => {
      const path = await chooseSavePath("Export usage data", `skryb-usage-${new Date().toISOString().slice(0, 10)}.json`, "Usage data", "json");
      if (!path) return "";
      const exported = await api.post<{ events: number }>("/api/telemetry/export", { path });
      return `Exported ${events(exported.events)}.`;
    });
  const deleteData = () =>
    act(async () => {
      if (!(await confirm("Delete usage data?", "You can't undo it.", "Delete"))) return "";
      await deleteUsageData();
      return "Deleted.";
    });
  return (
    <Section title="Usage data">
      <Rows>
        <Row title="Count what I use" description={USAGE_DATA_PROMISE}>
          <Switch aria-label="Count what I use" checked={draft.telemetry} onCheckedChange={(telemetry) => editSettings((current) => ({ ...current, telemetry }))} />
        </Row>
        <Row
          title={keptTitle(kept)}
          description="It stays on this PC unless you export it."
          error={note.error ? note.text : undefined}
        >
          {!note.error && note.text ? <span className="text-[12.5px] text-muted-foreground">{note.text}</span> : null}
          <Button variant="outline" data-track="export-usage" disabled={!kept} onClick={() => void exportData()}>
            <FileDown />
            Export
          </Button>
          <Button variant="outline" data-track="delete-usage" disabled={!kept} onClick={() => void deleteData()}>
            <Trash2 />
            Delete
          </Button>
        </Row>
      </Rows>
    </Section>
  );
}

/** Opt-in timing logs: per-step durations kept beside Skryb's other logs on this PC, with no dictated text. */
function TimingData() {
  const { settings, editSettings } = useStore();
  const [error, setError] = useState("");
  const draft = settings?.draft;
  if (!draft) return null;
  const openLogs = async () => {
    setError("");
    try {
      await api.post("/api/logs/open");
    } catch (err) {
      setError(errorText(err));
    }
  };
  return (
    <Section title="Timing data">
      <Rows>
        <Row
          title="Record timing data"
          description="Saves how long each step takes on this PC. Never saves what you say."
        >
          <Switch
            aria-label="Record timing data"
            checked={draft.capture_profile}
            onCheckedChange={(capture_profile) => editSettings((current) => ({ ...current, capture_profile }))}
          />
        </Row>
        <Row
          title="Timing logs"
          description="Saved beside Skryb's other logs on this PC."
          error={error || undefined}
        >
          <Button variant="outline" data-track="open-timing-logs" onClick={() => void openLogs()}>
            <FolderOpen />
            Open folder
          </Button>
        </Row>
      </Rows>
    </Section>
  );
}

const COLOURWAYS: { value: Colourway; label: string }[] = [
  { value: "green", label: "Skryb green" },
  { value: "terracotta", label: "Terracotta" },
  { value: "ink", label: "Ink blue" },
  { value: "plum", label: "Plum" },
  { value: "graphite", label: "Graphite" },
];

/** One swatch per colourway, each drawn as the chosen theme draws it. */
function ColourSwatches({ theme, colourway, onPick }: { theme: Theme; colourway: Colourway; onPick: (colourway: Colourway) => void }) {
  return (
    <div role="radiogroup" aria-label="Colour" className="-mr-1 flex h-8 items-center gap-2">
      {COLOURWAYS.map(({ value, label }) => (
        <button
          key={value}
          role="radio"
          aria-checked={value === colourway}
          aria-label={label}
          title={label}
          onClick={() => onPick(value)}
          className={cn(
            "grid size-7 place-items-center rounded-full outline-none ring-offset-2 ring-offset-card transition-shadow focus-visible:ring-2 focus-visible:ring-ring/40",
            value === colourway && "ring-2 ring-primary",
          )}
        >
          <span data-theme={theme} data-colourway={value} className="size-5 rounded-full bg-primary" />
        </button>
      ))}
    </div>
  );
}

/** The same colourway for every theme, as one colour picked once. */
export function everyTheme(colourway: Colourway): Record<Theme, Colourway> {
  return Object.fromEntries(THEMES.map(({ value }) => [value, colourway])) as Record<Theme, Colourway>;
}

/** What the Updates section says about *update*; null means a git checkout, which updates through git. */
export function describeUpdate(update: UpdateStatus | null, running: string): { title: string; description: string } {
  if (update === null) {
    return { title: `Skryb ${running}`, description: "This copy runs from its source code, so update it with git." };
  }
  const percent = update.bytes_total > 0 ? Math.floor((update.bytes_done * 100) / update.bytes_total) : 0;
  switch (update.state) {
    case "checking":
      return { title: `Skryb ${running}`, description: "Looking for a newer version…" };
    case "up_to_date":
      return { title: `Skryb ${running}`, description: "You have the latest version." };
    case "downloading":
      // Said the same whether a check or "Restart and update" started it.
      return { title: `Downloading Skryb ${update.version}`, description: `${percent}%` };
    case "ready":
      return { title: `Skryb ${update.version} is ready`, description: "You can carry on while it installs. Then Skryb closes and opens again, after any dictation or meeting." };
    case "installing":
      return { title: `Installing Skryb ${update.version}`, description: "Skryb will close and open again in a moment, or when your meeting is over." };
    case "updated":
      return { title: `Skryb ${running}`, description: "Just updated. You have the latest version." };
    case "failed":
      // The row says why underneath. A version is named once there was one to install.
      return { title: update.version ? `Skryb is still ${running}` : `Skryb ${running}`, description: "" };
    case "off":
      return { title: `Skryb ${running}`, description: "Skryb isn't checking for updates by itself." };
    default:
      return { title: `Skryb ${running}`, description: "Skryb will check for updates in a moment." };
  }
}

/** What the Updates row offers: a bar while downloading, else the check, and "Restart and update" beside it once a version is ready. */
export function updateControls(update: UpdateStatus | null): ("progress" | "check" | "install")[] {
  if (update === null) return [];
  if (update.state === "downloading") return ["progress"];
  return update.state === "ready" ? ["check", "install"] : ["check"];
}

/**
 * The page title with a way out: back to the page Settings was opened from, or Home when the window opened on it.
 * The arrow fills the inset before the text line, starting at the cards' edge, so the title starts where every other page's does.
 */
function SettingsTitle({ children }: { children?: ReactNode }) {
  const navigate = useNavigate();
  const opened = useLocation().key === "default";
  return (
    <div className="mb-1 flex min-h-10 items-center pr-[17px]">
      <Button variant="ghost" size="icon" aria-label="Back" title="Back" className="-ml-[7px] size-6 text-muted-foreground hover:text-foreground" onClick={() => void (opened ? navigate("/home") : navigate(-1))}>
        <ArrowLeft />
      </Button>
      <h1 className={cn(PAGE_TITLE, "flex-1")}>Settings</h1>
      {children}
    </div>
  );
}

/**
 * Skryb's own settings, the same in both modes, on two tabs so neither scrolls in the window as it opens:
 * General is the look, updates and the settings file and logs; Privacy is usage data and what agents may read.
 */
export function SettingsPage() {
  const app = useAppInfo();
  const install = useInstall();
  const { settings, editSettings, discardSettings, anyDirty, askUnsaved, saveAll, flushDictionary } = useStore();
  const client = useQueryClient();
  const [requestError, setRequestError] = useState("");
  const [fileNote, setFileNote] = useState({ text: "", error: false });
  const [tab, setTab] = useState<Tab>("general");
  const draft = settings?.draft;
  // Skryb may be closed by now, so this shows without it.
  if (install) {
    return (
      <PageBody>
        <SettingsTitle />
        <Section title="Updates">
          <Rows>
            <Row title={installTitle(install)} description={<span className="selectable">{installDescription(install)}</span>} stacked>
              {install.progress.step === "failed" ? null : <ProgressBar value={install.estimate.fraction} className="w-full" />}
            </Row>
          </Rows>
        </Section>
      </PageBody>
    );
  }
  if (!app || !draft) return <PageBody><SettingsTitle /></PageBody>;

  const update = app.update;
  const colourway = draft.colourways[draft.theme];
  const { title, description } = describeUpdate(update, app.version);
  const busy = update !== null && ["checking", "downloading", "installing"].includes(update.state);
  const send = async (path: string) => {
    setRequestError("");
    try {
      await api.post(path);
    } catch (error) {
      setRequestError(errorText(error));
    }
  };
  // The window closes for the new version's, so unsaved changes are settled first, as on closing it.
  const restartAndUpdate = async () => {
    if (anyDirty()) {
      const choice = await askUnsaved();
      if (choice === "cancel" || (choice !== "discard" && !(await saveAll()))) return;
    }
    await flushDictionary();
    await send("/api/updates/install");
  };
  const tabs = (
    <SettingsTitle>
      <Segmented label="Settings" className="w-[176px]" value={tab} options={TABS} onChange={setTab} />
    </SettingsTitle>
  );
  const fileAction = async (work: () => Promise<string>) => {
    try {
      setFileNote({ text: await work(), error: false });
    } catch (error) {
      setFileNote({ text: errorText(error), error: true });
    }
  };
  const exportSettings = () =>
    fileAction(async () => {
      const path = await chooseSavePath("Export settings", "skryb-settings.json", "Settings", "json");
      if (!path) return "";
      await api.post("/api/settings/export", { path });
      return "Exported.";
    });
  const importSettings = () =>
    fileAction(async () => {
      const path = await chooseOpenPath("Import settings", "Settings", "json");
      if (!path) return "";
      await api.post("/api/settings/import", { path });
      discardSettings();
      await client.invalidateQueries({ queryKey: ["settings"] });
      await client.invalidateQueries({ queryKey: ["dictionary"] });
      return "Imported.";
    });

  if (tab === "privacy") {
    return (
      <PageBody>
        {tabs}
        <TwoColumnGrid>
          <div>
            <UsageData />
            <TimingData />
          </div>
          <AgentAccess />
        </TwoColumnGrid>
      </PageBody>
    );
  }
  return (
    <PageBody>
      {tabs}
      <TwoColumnGrid>
      <div>
      <Section title="Appearance">
        <Rows>
          <Row title="Mode">
            <Segmented
              label="Light or dark mode"
              className="w-[228px]"
              value={draft.appearance}
              options={APPEARANCES}
              onChange={(appearance) => editSettings((current) => ({ ...current, appearance }))}
            />
          </Row>
          <Row
            title="Style"
            description={
              // Glass shows the screen behind the pill by leaving the pill out of every picture of the screen. Solid, it is in them.
              <span className="forced-colors:hidden [@media(prefers-reduced-transparency:reduce)]:hidden">
                With Glass, the recording pill stays out of recordings and shared screens.
              </span>
            }
          >
            <Segmented
              label="Style"
              className="w-[302px]"
              value={draft.theme}
              options={THEMES}
              onChange={(theme) => editSettings((current) => ({ ...current, theme, colourways: everyTheme(current.colourways[current.theme]) }))}
            />
          </Row>
          <Row title="Colour">
            <ColourSwatches theme={draft.theme} colourway={colourway} onPick={(picked) => editSettings((current) => ({ ...current, colourways: everyTheme(picked) }))} />
          </Row>
        </Rows>
      </Section>

      <Section title="Updates">
        <Rows>
          <Row
            title={title}
            description={description}
            error={requestError || update?.error || ""}
            stacked={update?.state === "downloading"}
          >
            {updateControls(update).map((control) =>
              control === "progress" ? (
                <ProgressBar key={control} value={update && update.bytes_total > 0 ? update.bytes_done / update.bytes_total : 0} className="w-full" />
              ) : control === "check" ? (
                <Button key={control} variant="outline" disabled={busy} onClick={() => void send("/api/updates/check")}>
                  Check for updates
                </Button>
              ) : (
                <Button key={control} onClick={() => void restartAndUpdate()}>Restart and update</Button>
              ),
            )}
          </Row>
          <Row
            title="Check for updates every hour"
            description="Nothing installs until you say so."
          >
            <Switch
              aria-label="Check for updates every hour"
              checked={draft.check_for_updates}
              onCheckedChange={(check_for_updates) => editSettings((current) => ({ ...current, check_for_updates }))}
            />
          </Row>
        </Rows>
      </Section>

      <Section title="Files">
        <Rows>
          <Row
            title="Your settings, names and words"
            description="Take them to another PC."
            error={fileNote.error ? fileNote.text : undefined}
          >
            {!fileNote.error && fileNote.text ? <span className="text-[12.5px] text-muted-foreground">{fileNote.text}</span> : null}
            <Button variant="outline" onClick={() => void exportSettings()}>
              <FileDown />
              Export
            </Button>
            <Button variant="outline" onClick={() => void importSettings()}>
              <FileUp />
              Import
            </Button>
          </Row>
          <Row title="Your history and Skryb's logs" description={<span className="selectable">{app.diagnostics_directory}</span>}>
            <Button variant="outline" onClick={() => void fileAction(async () => (await api.post("/api/logs/open"), ""))}>
              <FolderOpen />
              Open folder
            </Button>
          </Row>
        </Rows>
      </Section>
      </div>

      <div>
      <MeetingCoachSettings />
      </div>
      </TwoColumnGrid>
    </PageBody>
  );
}
