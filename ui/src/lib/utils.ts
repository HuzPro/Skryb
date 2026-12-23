import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

/** What people call the part a model runs on; the core says "GPU", "CPU" or "NPU". */
export function partName(device: string): string {
  return device === "GPU" ? "graphics card" : device === "CPU" ? "processor" : device;
}

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

/** "0 min", "Under a minute", "12 min", "3 h 5 min". */
export function formatSaved(seconds: number): string {
  if (seconds <= 0) return "0 min";
  const minutes = Math.round(seconds / 60);
  if (minutes < 1) return "Under a minute";
  const hours = Math.floor(minutes / 60);
  return hours ? `${hours.toLocaleString()} h ${minutes % 60} min` : `${minutes} min`;
}

/**
 * Where a number rolling from *from* to *to* stands, *progress* (0 to 1) of the way through: quick at first,
 * settling at the end, and never outside the two. Progress is clamped because a frame's time can be earlier than
 * the moment the roll began, and the number would dip the wrong way on its first frame.
 */
export function rolled(from: number, to: number, progress: number): number {
  const t = Math.min(Math.max(progress, 0), 1);
  return t === 1 ? to : from + (to - from) * (1 - (1 - t) ** 3);
}
