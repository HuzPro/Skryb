import { InfiniteQueryObserver, QueryClient } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import { api } from "./api";
import { HISTORY_PAGE, prefetchPages, queries } from "./queries";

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

describe("the history list", () => {
  it("keeps the newest dictations however far down it is scrolled", async () => {
    const saved = 1_350;
    const get = vi.spyOn(api, "get").mockImplementation(async (path) => {
      const offset = Number(new URL(path, "http://skryb").searchParams.get("offset"));
      return Array.from({ length: Math.min(HISTORY_PAGE, saved - offset) }, (_, i) => ({ id: offset + i })) as never;
    });
    const list = new InfiniteQueryObserver(new QueryClient(), queries.historyList(""));
    const stop = list.subscribe(() => {});
    let shown = await list.fetchNextPage();
    while (shown.hasNextPage) shown = await list.fetchNextPage();
    stop();
    get.mockRestore();
    expect(shown.data?.pages.flat().map((entry) => Number(entry.id))).toEqual(Array.from({ length: saved }, (_, i) => i));
  });
});
