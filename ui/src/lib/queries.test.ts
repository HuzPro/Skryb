import { QueryClient } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import { api } from "./api";
import { prefetchPages } from "./queries";

/** The addresses asked for ahead of the pages, by a window that knows whether this is the first setup. */
async function askedAhead(first_run: boolean): Promise<string[]> {
  const get = vi.spyOn(api, "get").mockResolvedValue([]);
  const client = new QueryClient();
  client.setQueryData(["app"], { first_run });
  client.setQueryData(["settings"], { model_size: "phonon-2.5-english" });
  prefetchPages(client);
  await vi.waitFor(() => expect(get).toHaveBeenCalled());
  const asked = get.mock.calls.map(([path]) => path.split("?")[0]!);
  get.mockRestore();
  client.clear();
  return asked.sort();
}

describe("what the window asks for ahead", () => {
  it("is what every page shows, so none fills in after it opens", async () => {
    expect(await askedAhead(false)).toEqual([
      "/api/coach/draft", "/api/coach/status", "/api/dictionary", "/api/engines", "/api/history", "/api/history/usage",
      "/api/meetings", "/api/meetings/live", "/api/microphones", "/api/models",
    ]);
  });

  it("is only what the setup shows while there is nothing else yet", async () => {
    expect(await askedAhead(true)).toEqual(["/api/microphones", "/api/models"]);
  });
});
