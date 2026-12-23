import type { License } from "./types";

let base = "";
let token = "";

export function connectTo(port: number, bearer: string): void {
  base = `http://127.0.0.1:${port}`;
  token = bearer;
}

export function eventsUrl(): string {
  return `${base}/api/events?token=${encodeURIComponent(token)}`;
}

export class ApiError extends Error {
  readonly status: number;
  readonly license: License | null;
  readonly detail: string;
  /** The page of Windows' settings that helps, or "". */
  readonly settings: string;

  constructor(status: number, message: string, license: License | null, detail: string, settings = "") {
    super(message);
    this.status = status;
    this.license = license;
    this.detail = detail;
    this.settings = settings;
  }
}

interface ErrorBody {
  error?: string;
  detail?: string;
  license?: License;
  settings?: string;
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { Authorization: `Bearer ${token}` };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(base + path, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  }).catch(() => {
    throw new Error("Skryb isn't running. Open it from the Start menu, then try again.");
  });
  if (response.ok) {
    const text = await response.text();
    return (text ? JSON.parse(text) : undefined) as T;
  }
  const parsed = (await response.json().catch(() => ({}))) as ErrorBody;
  const message = parsed.error ?? (parsed.license ? parsed.license.title : `Request failed (${response.status}).`);
  throw new ApiError(response.status, message, parsed.license ?? null, parsed.detail ?? "", parsed.settings);
}

/** A sound or image the core serves, as a URL an <audio> or <img> can load; the token rides in the address. */
function streamUrl(path: string): string {
  return `${base}${path}?token=${encodeURIComponent(token)}`;
}

/** Why the core won't serve `path`, or null when it will; the file itself is not read. */
async function refusal(path: string): Promise<{ status: number; message: string } | null> {
  const stop = new AbortController();
  const response = await fetch(base + path, { headers: { Authorization: `Bearer ${token}` }, signal: stop.signal });
  if (response.ok) {
    stop.abort();
    return null;
  }
  const parsed = (await response.json().catch(() => ({}))) as ErrorBody;
  return { status: response.status, message: parsed.error ?? `Request failed (${response.status}).` };
}

export const api = {
  get: <T>(path: string) => request<T>("GET", path),
  streamUrl,
  refusal,
  put: <T = void>(path: string, body: unknown) => request<T>("PUT", path, body),
  post: <T = void>(path: string, body?: unknown) => request<T>("POST", path, body ?? {}),
  del: <T = void>(path: string) => request<T>("DELETE", path),
};

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** The page of Windows' settings that helps with `error`, or "". */
export function windowsSettingsFor(error: unknown): string {
  return error instanceof ApiError ? error.settings : "";
}
