import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { Image } from "@tauri-apps/api/image";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { open, save } from "@tauri-apps/plugin-dialog";

export type Page = "settings" | "history" | "microphone" | "setup" | "updates" | "meetings" | "transcription";

export interface LaunchArgs {
  port: number;
  token: string;
  page: Page;
  native_titlebar: boolean;
  /** The page and scroll the last version's window showed when it handed over on updating. */
  restored?: { route: string; scroll: number } | null;
}

export const inTauri = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
const appWindow = inTauri ? getCurrentWindow() : null;

/** In a plain browser (the mock during development) the arguments come from the query string. */
export async function readLaunchArgs(): Promise<LaunchArgs> {
  if (inTauri) return invoke<LaunchArgs>("launch_args");
  const query = new URLSearchParams(location.search);
  return {
    port: Number(query.get("port") ?? 8765),
    token: query.get("token") ?? "dev",
    page: (query.get("page") ?? "settings") as Page,
    native_titlebar: true,
  };
}

/** Setup's progress file while an update installs, as written; null outside the app or with none. */
export async function readUpdateProgress(): Promise<string | null> {
  if (!inTauri) return null;
  return invoke<string | null>("update_progress");
}

/** Saves where this window is and what it shows for the new version, then closes it. */
export async function handOver(route: string, scroll: number): Promise<void> {
  if (inTauri) await invoke("hand_over", { route, scroll });
}

/** For just before a request that makes the core open another window, which would otherwise land behind this one. */
export async function letCoreComeToTheFront(): Promise<void> {
  if (inTauri) await invoke("let_core_come_to_the_front");
}

/** A second launch focuses this window and forwards its arguments. */
export function onRelaunch(handler: (args: LaunchArgs) => void): void {
  if (inTauri) void listen<LaunchArgs>("launch", (event) => handler(event.payload));
}

const beforeClose = new Set<() => Promise<unknown>>();

/** Work that must reach the core before the window goes: stopping the meter or a shortcut capture. */
export function onBeforeClose(task: () => Promise<unknown>): () => void {
  beforeClose.add(task);
  return () => beforeClose.delete(task);
}

export async function runBeforeClose(): Promise<void> {
  const timeout = new Promise((resolve) => setTimeout(resolve, 500));
  await Promise.race([Promise.allSettled([...beforeClose].map((task) => task())), timeout]);
}

export const windowControls = {
  minimize: () => void appWindow?.minimize(),
  toggleMaximize: () => void appWindow?.toggleMaximize(),
  hide: () => {
    if (inTauri) void invoke("hide_window");
    else window.close();
  },
  close: () => (appWindow ? void appWindow.destroy() : window.close()),
};

let shown = false;

/** The window starts hidden and shows once, when its first page has what it needs; Rust shows it anyway after four seconds. */
export function showWindow(): void {
  if (shown) return;
  shown = true;
  void appWindow?.show();
}

/** Wakes a warm hidden window back to the front and restores normal memory priority. */
export function presentWindow(): void {
  shown = true;
  if (inTauri) void invoke("present_window");
  else void appWindow?.show();
}

/** Themes hang off `data-theme` on <html>, and the theme's colourway off `data-colourway`; anything unknown is the default look. */
export function applyTheme(theme: string | undefined, colourway: string | undefined): void {
  const root = document.documentElement;
  root.dataset.theme = theme ?? "default";
  if (colourway) root.dataset.colourway = colourway;
  else delete root.dataset.colourway;
}

let appearanceNow = "system";
const SCHEME_WAIT_MS = 250;

/** The light or dark mode last asked for. */
export function appliedAppearance(): string {
  return appearanceNow;
}

/**
 * Light, dark, or Windows' own setting. The window takes it and hands it to the page as its
 * `prefers-color-scheme`, so every theme's dark half in index.css follows with no rule of its own.
 * Resolves once the page has it, or after a moment when nothing had to change; a browser has no window to ask.
 */
export async function applyAppearance(appearance: string | undefined): Promise<void> {
  const next = appearance === "light" || appearance === "dark" ? appearance : "system";
  if (next === appearanceNow) return;
  appearanceNow = next;
  if (!appWindow) return;
  const dark = window.matchMedia("(prefers-color-scheme: dark)");
  const was = dark.matches;
  await appWindow.setTheme(next === "system" ? null : next);
  const arrived = () => (next === "system" ? dark.matches !== was : dark.matches === (next === "dark"));
  for (let waited = 0; !arrived() && waited < SCHEME_WAIT_MS; waited += 16) await new Promise((resolve) => setTimeout(resolve, 16));
}

/** Draws *svg* as the window's icon, which the taskbar shows; outside the app there is no window to draw it on. */
export async function setWindowIcon(svg: string, size = 64): Promise<void> {
  if (!appWindow) return;
  const picture = new window.Image(size, size);
  picture.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
  await picture.decode();
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const context = canvas.getContext("2d");
  if (!context) return;
  context.drawImage(picture, 0, 0, size, size);
  await appWindow.setIcon(await Image.new(context.getImageData(0, 0, size, size).data.buffer, size, size));
}

/** Alt+F4 and the taskbar close delegate to `onClose`; returns the listener unsubscriber. */
export function guardClose(onClose: () => Promise<void>): () => void {
  if (!appWindow) return () => undefined;
  let stop: (() => void) | null = null;
  let stopped = false;
  void appWindow
    .onCloseRequested(async (event) => {
      event.preventDefault();
      await onClose();
    })
    .then((unlisten) => {
      if (stopped) unlisten();
      else stop = unlisten;
    });
  return () => {
    stopped = true;
    stop?.();
  };
}

export async function chooseSavePath(title: string, defaultPath: string, name: string, extension: string, others: [name: string, extension: string][] = []): Promise<string | null> {
  if (!inTauri) return window.prompt(title, defaultPath);
  const kinds: [string, string][] = [[name, extension], ...others];
  return save({ title, defaultPath, filters: kinds.map(([kind, ending]) => ({ name: kind, extensions: [ending] })) });
}

export async function chooseOpenPath(title: string, name: string, extension: string): Promise<string | null> {
  if (!inTauri) return window.prompt(title, "");
  const chosen = await open({ title, multiple: false, directory: false, filters: [{ name, extensions: [extension] }] });
  return typeof chosen === "string" ? chosen : null;
}

export async function chooseFolder(title: string, defaultPath: string): Promise<string | null> {
  if (!inTauri) return window.prompt(title, defaultPath);
  const chosen = await open({ title, defaultPath, multiple: false, directory: true });
  return typeof chosen === "string" ? chosen : null;
}

/** A video or audio file picked in Windows' open dialog; outside the app, a typed path. */
export async function chooseMediaFile(extensions: string[]): Promise<string | null> {
  if (!inTauri) return window.prompt("Path of a video or audio file", "C:\\Videos\\meeting.mp4");
  const chosen = await open({
    title: "Choose a video or audio file",
    multiple: false,
    directory: false,
    filters: [{ name: "Video and audio", extensions }, { name: "All files", extensions: ["*"] }],
  });
  return typeof chosen === "string" ? chosen : null;
}

export type FileDrag = { type: "over" } | { type: "leave" } | { type: "drop"; paths: string[] };

/** Files dragged over and dropped on the window. The app hands over their paths; a browser has none to give. */
export function onFileDrag(handler: (drag: FileDrag) => void): () => void {
  if (!inTauri) return () => undefined;
  let stop: (() => void) | null = null;
  let stopped = false;
  void getCurrentWebview()
    .onDragDropEvent((event) => {
      const payload = event.payload;
      if (payload.type === "drop") handler({ type: "drop", paths: payload.paths });
      else if (payload.type === "leave") handler({ type: "leave" });
      else handler({ type: "over" });
    })
    .then((unlisten) => {
      if (stopped) unlisten();
      else stop = unlisten;
    });
  return () => {
    stopped = true;
    stop?.();
  };
}

export async function copyText(text: string): Promise<void> {
  await navigator.clipboard.writeText(text);
}
