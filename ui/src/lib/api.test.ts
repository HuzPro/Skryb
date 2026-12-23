import { afterEach, expect, it, vi } from "vitest";
import { api } from "./api";

afterEach(() => void vi.unstubAllGlobals());

it("says that Skryb isn't running when nothing answers, where the browser says \"Failed to fetch\"", async () => {
  vi.stubGlobal("fetch", () => Promise.reject(new TypeError("Failed to fetch")));

  await expect(api.post("/api/dictate")).rejects.toThrow("Skryb isn't running. Open it from the Start menu, then try again.");
});
