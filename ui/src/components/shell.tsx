import { useQuery } from "@tanstack/react-query";
import { CircleAlert, Download, LoaderCircle, Mic, Minus, RefreshCw, Settings, Square, Users, X, type LucideIcon } from "lucide-react";
import { createContext, useContext, useEffect, useId, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { Link } from "react-router";
import { api } from "../lib/api";
import { isDirty } from "../lib/draft";
import { windowControls } from "../lib/platform";
import { queries } from "../lib/queries";
import { useStore } from "../lib/store";
import type { AppInfo } from "../lib/types";
import { cn, partName } from "../lib/utils";
import { useInstall } from "./install";
import { Mark } from "./mark";
import { StatusDot, type Tone } from "./parts";
import { Button } from "./ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogTitle } from "./ui/dialog";

export type Mode = "dictation" | "meetings";

/** One sidebar item; both modes show the same items, each opening its own page per mode. */
export interface NavItem {
  label: string;
  icon: LucideIcon;
  dictation: string;
  meetings: string;
  /** What it is called in meetings, where that differs. */
  inMeetings?: { label: string; icon: LucideIcon };
}

export function useAppInfo(): AppInfo | undefined {
  return useQuery(queries.app).data;
}

/** True once the core has been unreachable for five seconds. */
export const LostContext = createContext(false);

export function useEngineStatus(): { tone: Tone; label: string; app: AppInfo | undefined } {
  const app = useAppInfo();
  const install = useInstall();
  const updating = install !== null && install.progress.step !== "failed";
  return { ...engineStatus(app, useContext(LostContext), updating), app };
}

export function engineStatus(app: AppInfo | undefined, lost: boolean, updating = false): { tone: Tone; label: string } {
  if (updating) return { tone: "primary", label: "Updating" };
  if (lost) return { tone: "destructive", label: "Not running" };
  if (!app) return { tone: "muted", label: "Connecting" };
  if (app.state === "recording") return { tone: "destructive", label: "Recording" };
  if (app.state === "transcribing" && !app.engine.loading) return { tone: "primary", label: "Transcribing" };
  if (app.engine.error) return { tone: "destructive", label: "The model didn't load" };
  if (app.engine.loading || app.state === "loading") return { tone: "warning", label: "Loading the model" };
  if (app.engine.ready) {
    return { tone: app.engine.device_note ? "warning" : "success", label: app.engine.device ? `Ready on your ${partName(app.engine.device)}` : "Ready" };
  }
  return { tone: "muted", label: "No model loaded" };
}

function WindowButton({ label, onClick, danger, children }: { label: string; onClick: () => void; danger?: boolean; children: ReactNode }) {
  return (
    <button
      aria-label={label}
      title={label}
      onClick={onClick}
      className={cn(
        "grid h-full w-11 place-items-center text-muted-foreground transition-colors hover:bg-accent hover:text-foreground [&_svg]:size-3.5",
        danger && "hover:bg-[#e81123] hover:text-white",
      )}
    >
      {children}
    </button>
  );
}

/** The draggable strip above the content; it shows the engine's status only where the sidebar doesn't, in setup. */
export function TopBar({ nativeTitlebar, onClose, showStatus, children }: { nativeTitlebar: boolean; onClose: () => void; showStatus: boolean; children?: ReactNode }) {
  const status = useEngineStatus();
  return (
    <div data-tauri-drag-region className="flex h-10 shrink-0 items-stretch justify-end">
      <div data-tauri-drag-region className="flex flex-1 items-center px-4">
        {children}
      </div>
      {showStatus ? (
        <div data-tauri-drag-region className="flex items-center pr-2">
          <span className="pointer-events-none flex items-center gap-1.5 rounded-[var(--r-pill)] border bg-card px-2.5 py-0.5 text-[11.5px] text-muted-foreground">
            <StatusDot tone={status.tone} />
            {status.label}
          </span>
        </div>
      ) : null}
      {nativeTitlebar ? null : (
        <div className="flex">
          <WindowButton label="Minimise" onClick={windowControls.minimize}>
            <Minus />
          </WindowButton>
          <WindowButton label="Maximise" onClick={windowControls.toggleMaximize}>
            <Square className="!size-3" />
          </WindowButton>
          <WindowButton label="Close" onClick={onClose} danger>
            <X />
          </WindowButton>
        </div>
      )}
    </div>
  );
}

const MODES: { value: Mode; label: string; icon: LucideIcon; tip: string }[] = [
  { value: "dictation", label: "Dictation", icon: Mic, tip: "Type with your voice" },
  { value: "meetings", label: "Meetings", icon: Users, tip: "Transcribe your meetings" },
];

/**
 * A segmented switch: the thumb glides to the chosen mode without overshooting its track; arrow keys move it too.
 * Hovering a side shows what it is for, kept inside the sidebar by hanging from that side's outer edge.
 */
export function ModeToggle({ mode, onChange, recording }: { mode: Mode; onChange: (mode: Mode) => void; recording: boolean }) {
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  const tipId = useId();
  const at = Math.max(0, MODES.findIndex((choice) => choice.value === mode));
  const keys = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1 : event.key === "ArrowLeft" || event.key === "ArrowUp" ? -1 : 0;
    if (!step) return;
    event.preventDefault();
    const next = (at + step + MODES.length) % MODES.length;
    onChange(MODES[next]!.value);
    buttons.current[next]?.focus();
  };
  return (
    <div role="radiogroup" aria-label="Mode" onKeyDown={keys} className="relative grid h-8 grid-cols-2 rounded-[calc(var(--r-button)+3px)] bg-muted p-[3px]">
      <span
        aria-hidden
        className="absolute inset-y-[3px] left-[3px] w-[calc(50%-3px)] transition-transform duration-[var(--page-dur)] rounded-button border border-edge bg-[var(--thumb-seg)] shadow-xs"
        style={{ transform: `translateX(${at * 100}%)` }}
      />
      {MODES.map(({ value, label, icon: Icon, tip }, index) => {
        const selected = value === mode;
        const live = value === "meetings" && recording;
        const hint = live ? `${label} (recording now)` : label;
        return (
          <button
            key={value}
            ref={(element) => {
              buttons.current[index] = element;
            }}
            role="radio"
            data-track={`mode-${value}`}
            aria-checked={selected}
            aria-label={hint}
            aria-describedby={`${tipId}-${value}`}
            tabIndex={selected ? 0 : -1}
            onClick={() => onChange(value)}
            className={cn(
              "group relative flex cursor-pointer items-center justify-center gap-1.5 rounded-button text-[12.5px] font-medium text-muted-foreground outline-none transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/40 [&_svg]:-ml-0.5 [&_svg]:size-3.5",
              selected && "text-foreground",
            )}
          >
            <Icon />
            <span className="label-centred">{label}</span>
            {live ? <span className="size-1.5 rounded-full bg-destructive motion-safe:animate-pulse" /> : null}
            <span
              id={`${tipId}-${value}`}
              role="tooltip"
              className={cn(
                "surface-float pointer-events-none absolute top-full z-30 mt-2 w-max rounded-md border border-edge bg-popover px-2 py-1 text-[12px] font-normal text-foreground opacity-0 shadow-lg transition-opacity delay-0 group-hover:opacity-100 group-hover:delay-300 group-focus-visible:opacity-100",
                index === 0 ? "-left-[3px]" : "-right-[3px]",
              )}
            >
              {live ? "Recording a meeting" : tip}
            </span>
          </button>
        );
      })}
    </div>
  );
}

export const SIDEBAR = { standard: 212, least: 180, most: 520 };
// The page beside the sidebar keeps enough room for History's list and reader without crushing either.
const PAGE_ROOM = 600;
const SIDEBAR_WIDTH = "sidebar-width";

type WidthMemory = Pick<Storage, "getItem" | "setItem">;

function browserStorage(): WidthMemory | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

/** A sidebar width that fits the window: never narrower than 180 px, never so wide the page has no room. */
export function fitSidebar(width: number, windowWidth: number): number {
  return Math.round(Math.max(SIDEBAR.least, Math.min(width, SIDEBAR.most, windowWidth - PAGE_ROOM)));
}

/** The width saved under *key*; *standard* the first time, when what is saved isn't a width, or when storage is blocked. */
export function savedWidth(key: string, standard: number, memory: WidthMemory | null = browserStorage()): number {
  try {
    const width = Number(memory?.getItem(key));
    return Number.isFinite(width) && width > 0 ? width : standard;
  } catch {
    return standard;
  }
}

export function saveWidth(key: string, width: number, memory: WidthMemory | null = browserStorage()): void {
  try {
    memory?.setItem(key, String(Math.round(width)));
  } catch {
    // Storage blocked: it opens at the standard width next time.
  }
}

/** The width the sidebar was last dragged to; the standard width the first time or when storage is blocked. */
export function savedSidebarWidth(memory: WidthMemory | null = browserStorage()): number {
  return savedWidth(SIDEBAR_WIDTH, SIDEBAR.standard, memory);
}

export function saveSidebarWidth(width: number, memory: WidthMemory | null = browserStorage()): void {
  saveWidth(SIDEBAR_WIDTH, width, memory);
}

function useSidebarWidth(): [number, (width: number) => void] {
  const [wanted, setWanted] = useState(savedSidebarWidth);
  const [windowWidth, setWindowWidth] = useState(window.innerWidth);
  useEffect(() => {
    const resized = () => setWindowWidth(window.innerWidth);
    window.addEventListener("resize", resized);
    return () => window.removeEventListener("resize", resized);
  }, []);
  return [fitSidebar(wanted, windowWidth), setWanted];
}

/**
 * The right edge of something *width* wide: drag it, or use the arrow keys, to widen it; double-click puts
 * it back to *standard*. *fit* keeps a wanted width within what there is room for; *onSettle* gets the
 * width once a drag, a nudge or a reset is over, to remember it.
 */
export function ResizeEdge({
  label,
  width,
  standard,
  least,
  most,
  fit,
  onResize,
  onSettle,
  className,
}: {
  label: string;
  width: number;
  standard: number;
  least: number;
  most: number;
  fit: (width: number) => number;
  onResize: (width: number) => void;
  onSettle: (width: number) => void;
  className?: string;
}) {
  const resize = (next: number) => {
    onResize(next);
    onSettle(next);
  };
  const drag = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    event.preventDefault();
    const edge = event.currentTarget;
    const from = event.clientX;
    let last = width;
    const move = (moved: globalThis.PointerEvent) => {
      last = fit(width + moved.clientX - from);
      onResize(last);
    };
    const stop = () => {
      edge.removeEventListener("pointermove", move);
      edge.removeEventListener("pointerup", stop);
      edge.removeEventListener("pointercancel", stop);
      onSettle(last);
    };
    edge.setPointerCapture(event.pointerId);
    edge.addEventListener("pointermove", move);
    edge.addEventListener("pointerup", stop);
    edge.addEventListener("pointercancel", stop);
  };
  const nudge = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = event.key === "ArrowRight" ? 16 : event.key === "ArrowLeft" ? -16 : 0;
    if (!step) return;
    event.preventDefault();
    resize(fit(width + step));
  };
  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label={label}
      aria-valuemin={least}
      aria-valuemax={most}
      aria-valuenow={width}
      tabIndex={0}
      title="Drag to resize. Double-click to reset."
      onPointerDown={drag}
      onDoubleClick={() => resize(fit(standard))}
      onKeyDown={nudge}
      className={cn(
        "absolute inset-y-0 -right-[3px] z-10 w-[6px] cursor-col-resize outline-none transition-colors hover:bg-primary/40 focus-visible:bg-primary/60 active:bg-primary/60",
        className,
      )}
    />
  );
}

/** The footer's left corner, as tall as the settings button: checks for an update, then says how it's going. */
function UpdateButton() {
  const app = useAppInfo();
  const [failed, setFailed] = useState(false);
  // Its icon sits on the page links' icon column and its words on their text column: a 14 px icon in their 16 px slot.
  const line = "flex h-8 min-w-0 items-center gap-2.5 rounded-lg px-2.5 text-[12px] text-muted-foreground [&_svg]:mx-px";
  // Cut short sideways only: `truncate` hides overflow both ways, and would clip the descenders that centring on the capitals leaves outside the box.
  if (!app) return <span />;
  const update = app.update;
  if (update === null) return <span className={line}><span className="label-centred">Skryb {app.version}</span></span>;
  if (update.state === "ready") {
    return (
      <Link to="/updates" draggable={false} title={`Install Skryb ${update.version}`} className={cn(line, "font-medium text-primary transition-colors hover:bg-accent")}>
        <Download className="size-3.5 shrink-0" />
        <span className="label-centred overflow-x-clip text-ellipsis whitespace-nowrap">Update to {update.version}</span>
      </Link>
    );
  }
  const busy = update.state === "checking" || update.state === "downloading" || update.state === "installing";
  const percent = update.bytes_total > 0 ? Math.floor((update.bytes_done * 100) / update.bytes_total) : 0;
  const label = {
    checking: "Checking…",
    downloading: `Downloading ${percent}%`,
    installing: "Installing…",
    up_to_date: "Up to date",
    updated: "Up to date",
  }[update.state as string] ?? (failed || update.state === "failed" ? "Check again" : "Check for updates");
  const check = () => {
    setFailed(false);
    api.post("/api/updates/check").catch(() => setFailed(true));
  };
  return (
    <button
      type="button"
      disabled={busy}
      title={`Skryb ${app.version}. Check for updates`}
      onClick={check}
      className={cn(line, "transition-colors hover:bg-accent hover:text-foreground disabled:pointer-events-none")}
    >
      {busy ? <LoaderCircle className="size-3.5 shrink-0 motion-safe:animate-spin" /> : <RefreshCw className="size-3.5 shrink-0" />}
      <span className="label-centred overflow-x-clip text-ellipsis whitespace-nowrap">{label}</span>
    </button>
  );
}

export function Sidebar({
  items,
  mode,
  onMode,
  pathname,
  isActive,
}: {
  items: NavItem[];
  mode: Mode;
  onMode: (mode: Mode) => void;
  pathname: string;
  isActive: (item: NavItem, pathname: string) => boolean;
}) {
  const [width, setWidth] = useSidebarWidth();
  const app = useAppInfo();
  const settingsOpen = pathname === "/updates";
  return (
    <aside style={{ width }} className="surface-float relative flex shrink-0 flex-col border-r border-[var(--sidebar-edge)] bg-sidebar">
      <ResizeEdge
        label="Sidebar width"
        width={width}
        standard={SIDEBAR.standard}
        least={SIDEBAR.least}
        most={SIDEBAR.most}
        fit={(wanted) => fitSidebar(wanted, window.innerWidth)}
        onResize={setWidth}
        onSettle={saveSidebarWidth}
      />
      <div data-tauri-drag-region className="flex h-10 shrink-0 items-center gap-2 px-4">
        <span className="pointer-events-none flex">
          <Mark />
        </span>
        <span className="pointer-events-none text-[13px] font-semibold">Skryb</span>
      </div>
      <div className="px-2 pt-0.5">
        <ModeToggle mode={mode} onChange={onMode} recording={app?.meeting_recording ?? false} />
      </div>
      <nav aria-label="Pages" className="flex flex-col gap-0.5 px-2 pt-3">
        {items.map((item) => {
          const active = isActive(item, pathname);
          const { label, icon: Icon } = (mode === "meetings" && item.inMeetings) || item;
          return (
            <Link
              key={item.label}
              to={item[mode]}
              data-track={`nav-${item[mode].slice(1)}`}
              draggable={false}
              aria-current={active ? "page" : undefined}
              className={cn(
                "flex h-8 items-center gap-2.5 rounded-nav px-2.5 text-[13px] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground",
                active && "bg-[var(--nav-active)] font-medium text-foreground shadow-[0_0_0_1px_var(--edge)] hover:bg-[var(--nav-active)]",
              )}
            >
              <Icon className="size-4" />
              <span className="label-centred">{label}</span>
            </Link>
          );
        })}
      </nav>
      <div className="mt-auto flex items-center justify-between gap-1.5 px-2 py-3">
        <UpdateButton />
        <Link
          to="/updates"
          data-track="nav-updates"
          draggable={false}
          aria-label="Settings"
          title="Settings"
          aria-current={settingsOpen ? "page" : undefined}
          className={cn(
            "surface grid size-8 shrink-0 place-items-center rounded-lg border border-edge bg-card text-muted-foreground shadow-card transition-[color,background-color,scale] hover:bg-accent hover:text-foreground active:scale-[0.97]",
            settingsOpen && "text-foreground",
          )}
        >
          <Settings className="size-4" />
        </Link>
      </div>
    </aside>
  );
}

/** Floats over the bottom of the page while settings differ from what the core has, or are being applied. */
export function SaveBar() {
  const { settings, saveSettings, discardSettings, savePhase, saveNote, saveError, dismissSaveError } = useStore();
  const dirty = isDirty(settings);
  const open = dirty || savePhase !== "idle" || Boolean(saveError);
  const busy = savePhase !== "idle";
  useEffect(() => {
    document.documentElement.style.setProperty("--save-bar-pad", open ? "72px" : "0px");
    return () => {
      document.documentElement.style.setProperty("--save-bar-pad", "0px");
    };
  }, [open]);
  return (
    <div className="pointer-events-none absolute inset-x-0 bottom-4 z-20 flex justify-center px-6">
      <div
        role="status"
        aria-hidden={!open}
        inert={!open}
        className={cn(
          "surface-float spring flex w-full max-w-[720px] items-center gap-3 rounded-xl border border-edge bg-popover py-2 pr-2 pl-4 shadow-lg",
          open ? "pointer-events-auto" : "translate-y-3 scale-[0.98] opacity-0",
        )}
      >
        {busy ? <LoaderCircle className="size-4 shrink-0 animate-spin text-primary" /> : saveError ? <CircleAlert className="size-4 shrink-0 text-destructive" /> : null}
        <span className={cn("min-w-0 flex-1 text-[13px]", saveError && !busy && "text-destructive")}>
          {savePhase === "saving" ? "Saving…" : savePhase === "applying" ? saveNote || "Applying your changes…" : saveError || "You have unsaved changes"}
        </span>
        {dirty && !busy ? (
          <>
            <Button variant="ghost" onClick={discardSettings}>
              Discard
            </Button>
            <Button onClick={() => void saveSettings()}>Save</Button>
          </>
        ) : !busy ? (
          <Button variant="ghost" onClick={dismissSaveError}>
            Close
          </Button>
        ) : null}
      </div>
    </div>
  );
}

export function ConnectionBanner({ onQuit }: { onQuit: () => void }) {
  return (
    <div role="alert" className="surface-float enter-fade relative z-10 flex shrink-0 items-center gap-3 border-b border-destructive/30 bg-popover px-4 py-2.5 shadow-md">
      <CircleAlert className="size-4 shrink-0 text-destructive" />
      <span className="flex-1 text-[13px] font-medium">Skryb isn't running</span>
      <span className="text-[12.5px] text-muted-foreground">Open it from the Start menu and this window will reconnect.</span>
      <Button variant="outline" onClick={onQuit}>
        Close window
      </Button>
    </div>
  );
}

/** The open question, kept on screen while its dialog animates out after it is answered. */
export function Prompts() {
  const { prompt, closePrompt } = useStore();
  const last = useRef(prompt);
  if (prompt) last.current = prompt;
  const shown = last.current;
  if (!shown) return null;
  const open = prompt !== null;
  const answer = <T,>(resolve: (value: T) => void, value: T) => {
    if (!open) return;
    closePrompt();
    resolve(value);
  };
  if (shown.kind === "license") {
    return (
      <Dialog open={open} onOpenChange={() => answer(shown.resolve, false)}>
        <DialogContent className="w-[min(560px,calc(100vw-48px))]">
          <DialogTitle>{shown.license.title}</DialogTitle>
          <DialogDescription>You need to accept this licence before you can download the model.</DialogDescription>
          <pre className="selectable max-h-[46vh] overflow-y-auto rounded-lg border bg-muted/50 p-3 font-sans text-[12.5px] whitespace-pre-wrap">{shown.license.text}</pre>
          {shown.license.url ? <p className="selectable -mt-2 truncate text-[12px] text-muted-foreground">Source: {shown.license.url}</p> : null}
          <DialogFooter>
            <Button variant="ghost" onClick={() => answer(shown.resolve, false)}>
              Cancel
            </Button>
            <Button onClick={() => answer(shown.resolve, true)}>Accept</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    );
  }
  if (shown.kind === "confirm") {
    return (
      <Dialog open={open} onOpenChange={() => answer(shown.resolve, false)}>
        <DialogContent>
          <DialogTitle>{shown.title}</DialogTitle>
          <DialogDescription>{shown.message}</DialogDescription>
          <DialogFooter>
            <Button variant="ghost" onClick={() => answer(shown.resolve, false)}>
              Cancel
            </Button>
            <Button variant="destructive" onClick={() => answer(shown.resolve, true)}>
              {shown.action}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    );
  }
  return (
    <Dialog open={open} onOpenChange={() => answer(shown.resolve, "cancel")}>
      <DialogContent>
        <DialogTitle>Save your changes?</DialogTitle>
        <DialogDescription>You changed some settings but haven't saved them.</DialogDescription>
        <DialogFooter>
          <Button variant="ghost" onClick={() => answer(shown.resolve, "cancel")}>
            Cancel
          </Button>
          <Button variant="outline" onClick={() => answer(shown.resolve, "discard")}>
            Discard
          </Button>
          <Button onClick={() => answer(shown.resolve, "save")}>Save</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
