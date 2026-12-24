import { QueryClientProvider, useQueryClient } from "@tanstack/react-query";
import { AudioLines, BookA, ClipboardPaste, FolderOpen, History, House, Keyboard, Mic } from "lucide-react";
import { Suspense, createContext, lazy, startTransition, useCallback, useContext, useEffect, useMemo, useRef, useState, ViewTransition } from "react";
import { createMemoryRouter, Outlet, RouterProvider, useLocation, useNavigate } from "react-router";
import { InstallBanner, InstallContext, useInstallWatch, useRestoredScroll } from "./components/install";
import { markSvg } from "./components/mark";
import { ConnectionBanner, LostContext, Prompts, SaveBar, Sidebar, TopBar, useAppInfo, type Mode, type NavItem } from "./components/shell";
import { useCoachEvents } from "./lib/coach-events";
import { useMeetingEvents } from "./lib/meeting-events";
import { appliedAppearance, applyAppearance, applyTheme, guardClose, onRelaunch, presentWindow, runBeforeClose, setWindowIcon, showWindow, windowControls, type LaunchArgs, type Page } from "./lib/platform";
import { prefetchPages, queryClient } from "./lib/queries";
import { useServerEvent, useServerEvents } from "./lib/sse";
import { StoreProvider, useStore, useStoreRef } from "./lib/store";
import { openedPage, setTelemetry, watchUsage } from "./lib/telemetry";
import { DictationHomePage } from "./pages/home";
import { MicrophonePage } from "./pages/microphone";

const DictionaryPage = lazy(() => import("./pages/dictionary").then((m) => ({ default: m.DictionaryPage })));
const HistoryPage = lazy(() => import("./pages/history").then((m) => ({ default: m.HistoryPage })));
const MeetingHistoryPage = lazy(() => import("./pages/meetings").then((m) => ({ default: m.MeetingHistoryPage })));
const MeetingHomePage = lazy(() => import("./pages/meetings").then((m) => ({ default: m.MeetingHomePage })));
const MeetingMicrophonePage = lazy(() => import("./pages/meetings").then((m) => ({ default: m.MeetingMicrophonePage })));
const MeetingModelPage = lazy(() => import("./pages/meetings").then((m) => ({ default: m.MeetingModelPage })));
const MeetingOutputPage = lazy(() => import("./pages/meetings").then((m) => ({ default: m.MeetingOutputPage })));
const SavedMeetingPage = lazy(() => import("./pages/meetings").then((m) => ({ default: m.SavedMeetingPage })));
const OutputPage = lazy(() => import("./pages/output").then((m) => ({ default: m.OutputPage })));
const SetupPage = lazy(() => import("./pages/setup").then((m) => ({ default: m.SetupPage })));
const SetupRail = lazy(() => import("./pages/setup").then((m) => ({ default: m.SetupRail })));
const ShortcutsPage = lazy(() => import("./pages/shortcuts").then((m) => ({ default: m.ShortcutsPage })));
const TranscriptionPage = lazy(() => import("./pages/transcription").then((m) => ({ default: m.TranscriptionPage })));
const SettingsPage = lazy(() => import("./pages/updates").then((m) => ({ default: m.SettingsPage })));

/** The same items in the same order in both modes; the page behind each changes with the mode, and so does the name of the one about where things go. */
export const NAV: NavItem[] = [
  { label: "Home", icon: House, dictation: "/home", meetings: "/meeting-home" },
  { label: "History", icon: History, dictation: "/history", meetings: "/meetings" },
  { label: "Dictionary", icon: BookA, dictation: "/dictionary", meetings: "/dictionary" },
  { label: "Shortcuts", icon: Keyboard, dictation: "/shortcuts", meetings: "/shortcuts" },
  { label: "Microphone & sounds", icon: Mic, dictation: "/microphone", meetings: "/meeting-microphone" },
  { label: "Pasting", icon: ClipboardPaste, dictation: "/output", meetings: "/meeting-output", inMeetings: { label: "Meetings folder", icon: FolderOpen } },
  { label: "Model", icon: AudioLines, dictation: "/transcription", meetings: "/meeting-model" },
];

// Pages both modes share: opening one keeps the mode it was opened from.
const SHARED = new Set(["/dictionary", "/shortcuts", "/updates", "/setup", "/idle"]);
// A saved meeting sits under History in meeting mode.
const MEETING = /^\/meetings\/./;

/** Whether `pathname` is one of `item`'s pages. */
export function isNavActive(item: NavItem, pathname: string): boolean {
  return pathname === item.dictation || pathname === item.meetings || (item.meetings === "/meetings" && MEETING.test(pathname));
}

/** The mode a page belongs to; null for a page both modes share. */
export function modeOf(pathname: string): Mode | null {
  if (SHARED.has(pathname)) return null;
  return MEETING.test(pathname) || NAV.some((item) => item.meetings === pathname) ? "meetings" : "dictation";
}

/** The page behind the same sidebar item in `mode`; from a page outside the sidebar, such as Settings, that mode's Home. */
export function pageInMode(pathname: string, mode: Mode): string {
  const item = NAV.find((candidate) => isNavActive(candidate, pathname)) ?? NAV[0]!;
  return item[mode];
}

/** The window opens on Home; the tray's Meetings opens meeting mode's Home. */
export function launchPath(page: Page): string {
  if (page === "settings") return "/home";
  if (page === "meetings") return "/meeting-home";
  return `/${page}`;
}

/** The page the last version's window showed when it handed over, if it is one this version has. */
export function restoredPath(route: string | null | undefined): string | null {
  return route && route !== "/idle" && PAGES.some((page) => `/${page.path}` === route) ? route : null;
}

const LaunchContext = createContext<LaunchArgs | null>(null);
const VALID_PAGES = new Set<Page>(["settings", "history", "microphone", "setup", "updates", "meetings", "transcription"]);

/**
 * Shows the window as soon as the shell has mounted (main.tsx already loaded settings, app info
 * and the theme before first render), then prefetches the remaining pages' data in the background.
 */
function ShowWhenReady() {
  const client = useQueryClient();
  useEffect(() => {
    showWindow();
    const timer = setTimeout(() => prefetchPages(client), 50);
    return () => clearTimeout(timer);
  }, [client]);
  return null;
}

/**
 * Shows the theme and the light or dark mode being picked before they are saved; discarding puts the saved one back. The whole window
 * cross-fades as one picture, with colour transitions held off so no part of it fades on its own.
 */
function ThemeSync() {
  const draft = useStore().settings?.draft;
  const theme = draft?.theme;
  const colourway = theme ? draft?.colourways[theme] : undefined;
  const appearance = draft?.appearance;
  useEffect(paintWindowIcon, []);
  useEffect(() => {
    const root = document.documentElement;
    if (!theme) return;
    const restyled = root.dataset.theme !== theme || root.dataset.colourway !== colourway;
    const relit = (appearance ?? "system") !== appliedAppearance();
    if (!restyled && !relit) return;
    const swap = async () => {
      root.setAttribute("data-theme-switch", "");
      applyTheme(theme, colourway);
      await applyAppearance(appearance).catch(() => undefined);
      paintWindowIcon();
    };
    const fade = document.startViewTransition?.(swap);
    if (!fade) void swap();
    void (fade?.ready ?? Promise.resolve()).catch(() => undefined).finally(() => root.removeAttribute("data-theme-switch"));
  }, [theme, colourway, appearance]);
  return null;
}

/** While usage data is on, records each page opened and each control used; nothing while it is off. */
function TelemetrySync() {
  const on = useStore().settings?.saved.telemetry ?? false;
  const { pathname } = useLocation();
  useEffect(watchUsage, []);
  useEffect(() => setTelemetry(on), [on]);
  useEffect(() => {
    if (pathname !== "/idle") openedPage(pathname);
  }, [pathname]);
  return null;
}

/** The taskbar shows the window's icon: the mark in the colourway now applied. */
function paintWindowIcon(): void {
  const style = getComputedStyle(document.documentElement);
  setWindowIcon(markSvg(style.getPropertyValue("--mark-light").trim(), style.getPropertyValue("--mark-deep").trim())).catch(() => undefined);
}

function Shell() {
  const launch = useContext(LaunchContext);
  const client = useQueryClient();
  const lost = useServerEvents();
  const store = useStoreRef();
  const navigate = useNavigate();
  const navigateRef = useRef(navigate);
  navigateRef.current = navigate;
  const { pathname } = useLocation();
  const main = useRef<HTMLElement>(null);
  const install = useInstallWatch(useAppInfo(), lost, () => ({ route: pathname, scroll: main.current?.scrollTop ?? 0 }));
  useRestoredScroll(main, launch?.restored?.scroll);
  const setup = pathname === "/setup";
  const [chosenMode, setChosenMode] = useState<Mode>(() => modeOf(pathname) ?? "dictation");
  const mode = modeOf(pathname) ?? chosenMode;
  useMeetingEvents();
  useCoachEvents();
  useServerEvent((name, data) => {
    if (name === "quit") {
      windowControls.close();
      return;
    }
    if (name === "show") {
      const requested = (data as { page?: string } | null)?.page;
      const target: Page = requested && VALID_PAGES.has(requested as Page) ? (requested as Page) : "settings";
      void navigateRef.current(launchPath(target));
      presentWindow();
      setTimeout(() => prefetchPages(client), 50);
    }
  });
  useEffect(() => {
    if (lost && pathname === "/idle") windowControls.close();
  }, [lost, pathname]);

  // Invalidate history/usage right after local midnight so "Today so far" and day labels never go stale.
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;
    const schedule = () => {
      const now = new Date();
      const next = new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1, 0, 0, 1);
      timer = setTimeout(() => {
        void client.invalidateQueries({ queryKey: ["history"] });
        schedule();
      }, Math.max(1000, next.getTime() - now.getTime()));
    };
    schedule();
    return () => clearTimeout(timer);
  }, [client]);

  useEffect(() => {
    const owner = modeOf(pathname);
    if (owner) setChosenMode(owner);
  }, [pathname]);
  const switchMode = useCallback(
    (next: Mode) => {
      startTransition(() => setChosenMode(next));
      const target = pageInMode(pathname, next);
      if (target !== pathname) void navigateRef.current(target);
    },
    [pathname],
  );

  const mayClose = useCallback(async (): Promise<boolean> => {
    if (!store.current.anyDirty()) return true;
    const choice = await store.current.askUnsaved();
    if (choice === "cancel") return false;
    return choice === "discard" || store.current.saveAll();
  }, [store]);

  const close = useCallback(async () => {
    if (!(await mayClose())) return;
    await runBeforeClose();
    if (setup || lost) {
      windowControls.close();
      return;
    }
    // Keep the process warm in low-memory standby while unmounting page DOM and heavy caches.
    void navigateRef.current("/idle");
    client.removeQueries({ queryKey: ["history"] });
    client.removeQueries({ queryKey: ["meetings"] });
    client.removeQueries({ queryKey: ["meeting"] });
    client.removeQueries({ queryKey: ["meeting-search"] });
    client.removeQueries({ queryKey: ["agent-setup"] });
    windowControls.hide();
  }, [mayClose, setup, lost, client]);

  const closeRef = useRef(close);
  closeRef.current = close;

  useEffect(() => {
    const unguard = guardClose(() => closeRef.current());
    onRelaunch((next) => {
      if (next.port !== launch?.port || next.token !== launch?.token) {
        window.location.reload();
        return;
      }
      void navigateRef.current(launchPath(next.page));
      presentWindow();
      setTimeout(() => prefetchPages(client), 50);
    });
    return unguard;
  }, [launch, client]);

  return (
    <LostContext.Provider value={lost}>
      <InstallContext.Provider value={install}>
        <ThemeSync />
        <TelemetrySync />
        <div className="relative flex h-full">
          {setup ? (
            <Suspense fallback={null}>
              <SetupRail />
            </Suspense>
          ) : (
            <Sidebar
              items={NAV}
              mode={mode}
              onMode={switchMode}
              pathname={pathname}
              isActive={isNavActive}
            />
          )}
          <div className="relative flex min-w-0 flex-1 flex-col">
            <TopBar nativeTitlebar={launch?.native_titlebar ?? false} onClose={() => void close()} showStatus={setup} />
            {/* Each page gets its own scroll area, so only a change of page animates; the panel stays put. */}
            <div className="content-panel flex min-h-0 flex-1 flex-col overflow-hidden">
              {/* In the panel's flow, so a banner pushes the page down instead of covering its header. */}
              {install ? (
                pathname === "/updates" ? null : <InstallBanner view={install} />
              ) : lost ? (
                <ConnectionBanner onQuit={windowControls.close} />
              ) : null}
              {/* Outside the keyed page: a new boundary per page would show it empty for React's 300 ms while its code loads. */}
              <Suspense fallback={null}>
                <ViewTransition key={pathname} name="page" update="none">
                  <main ref={main} className="@container min-h-0 flex-1 overflow-y-auto pb-[var(--save-bar-pad,0px)] [scrollbar-gutter:stable]">
                    <Outlet />
                  </main>
                </ViewTransition>
              </Suspense>
            </div>
            {setup ? null : <SaveBar />}
          </div>
          <Prompts />
        </div>
        <ShowWhenReady />
      </InstallContext.Provider>
    </LostContext.Provider>
  );
}

const PAGES = [
  { path: "idle", element: null },
  { path: "home", element: <DictationHomePage /> },
  { path: "meeting-home", element: <MeetingHomePage /> },
  { path: "history", element: <HistoryPage /> },
  { path: "dictionary", element: <DictionaryPage /> },
  { path: "shortcuts", element: <ShortcutsPage /> },
  { path: "microphone", element: <MicrophonePage /> },
  { path: "output", element: <OutputPage /> },
  { path: "transcription", element: <TranscriptionPage /> },
  { path: "updates", element: <SettingsPage /> },
  { path: "setup", element: <SetupPage /> },
  { path: "meetings", element: <MeetingHistoryPage /> },
  { path: "meetings/:id", element: <SavedMeetingPage /> },
  { path: "meeting-microphone", element: <MeetingMicrophonePage /> },
  { path: "meeting-output", element: <MeetingOutputPage /> },
  { path: "meeting-model", element: <MeetingModelPage /> },
];

export function App({ launch }: { launch: LaunchArgs }) {
  const router = useMemo(
    () => createMemoryRouter([{ path: "/", element: <Shell />, children: PAGES }], { initialEntries: [restoredPath(launch.restored?.route) ?? launchPath(launch.page)] }),
    [launch],
  );
  return (
    <QueryClientProvider client={queryClient}>
      <LaunchContext.Provider value={launch}>
        <StoreProvider>
          <RouterProvider router={router} />
        </StoreProvider>
      </LaunchContext.Provider>
    </QueryClientProvider>
  );
}
