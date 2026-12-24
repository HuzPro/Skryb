import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, TriangleAlert } from "lucide-react";
import { useState, type MouseEvent } from "react";
import { api, errorText } from "../lib/api";
import { queries } from "../lib/queries";
import { useStore } from "../lib/store";
import type { Download, MeetingLanguage, Model } from "../lib/types";
import { cn } from "../lib/utils";
import { InlineError, ProgressBar } from "./parts";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";

// Models a text on the page is about, by the names the core uses.
export const COHERE = "cohere-transcribe-2.0";
export const COHERE_NANO = "cohere-transcribe-2.0-nano";
export const QWEN = "qwen3-asr-1.7b";
export const JAIS = "jais-asr";
export const isCohere = (name: string) => name === COHERE || name === COHERE_NANO;

const MB = 1_000_000;
const GB = 1_000_000_000;

export function useModels(): Model[] | undefined {
  return useQuery(queries.models).data;
}

/** "1.8 GB of 4.1 GB", or in MB for a download under a gigabyte. */
export function sizeSoFar({ bytes_done: done, bytes_total: total }: Download): string {
  const small = total < GB;
  const size = (bytes: number) => (small ? `${Math.round(bytes / MB)} MB` : `${(bytes / GB).toFixed(1)} GB`);
  return `${size(done)} of ${size(total)}`;
}

/**
 * How a sentence about a running download goes on: ", about 3 minutes left", or that the server is silent. "" until the core can tell,
 * and once all has arrived.
 */
export function timeLeft({ state, minutes_left: minutes, bytes_done: done, bytes_total: total, silent }: Download): string {
  if (silent) return ", but nothing is coming from the server right now";
  if (state !== "downloading" || minutes == null || done >= total) return "";
  if (minutes < 1) return ", less than a minute left";
  const [count, unit] = minutes < 60 ? [minutes, "minute"] : [Math.round(minutes / 60), "hour"];
  return `, about ${count} ${unit}${count === 1 ? "" : "s"} left`;
}

/** How far a running or paused download has got. */
export function downloadLine(download: Download): string {
  if (download.silent) return "Nothing is coming from the server right now, but Skryb keeps trying.";
  if (!download.bytes_total) return download.state === "paused" ? "Paused" : "Downloading"; // its size comes with the first piece
  // Checking and unpacking it takes from a few seconds to minutes, on a slow disk.
  if (download.state === "downloading" && download.bytes_done >= download.bytes_total) return "Downloaded, getting it ready";
  const got = `${Math.round((download.bytes_done / download.bytes_total) * 100)}% (${sizeSoFar(download)})`;
  return download.state === "paused" ? `Paused at ${got}` : `Downloading, ${got}${timeLeft(download)}`;
}

/** What deleting a model frees, and what goes with it. */
export function deleteNote(model: Model, models: Model[], meetingLanguage: MeetingLanguage): string {
  const here = models.filter((other) => other.installed).map((other) => other.name);
  if (model.name !== QWEN || !here.some(isCohere)) return `This frees ${model.display_size}. You can download it again any time.`;
  // Jais-ASR writes Arabic meetings down in its place.
  const meetings = meetingLanguage === "ar" && here.includes(JAIS) ? "" : " Meetings need it too.";
  return `This frees ${model.display_size}. When Cohere isn't sure what you said, Skryb asks Qwen3-ASR, so without it Urdu and Hindi come out as nonsense.${meetings}`;
}

/** One speech model: select it when installed, or download, pause, resume, cancel or delete it. `note` is a second sentence about it. */
export function ModelCard({ model, note, selected, onSelect }: { model: Model; note?: string; selected: boolean; onSelect: () => void }) {
  const { settings, withLicense, confirm } = useStore();
  const models = useModels() ?? [];
  const client = useQueryClient();
  const [error, setError] = useState("");
  const path = `/api/models/${encodeURIComponent(model.name)}`;
  const download = model.download;
  const active = download?.state === "downloading" || download?.state === "paused";
  const queued = download?.state === "queued";
  // Only a model still to download can be in the way; one already here is the user's to use.
  const blocked = model.installed ? null : (model.blocked ?? null);

  const act = (verb: string) => async (event: MouseEvent) => {
    event.stopPropagation();
    setError("");
    try {
      if (verb === "download") {
        await withLicense(() => api.post(`${path}/download`));
      } else if (verb === "delete") {
        const sure = await confirm(`Delete ${model.label}?`, deleteNote(model, models, settings?.saved.meetings.language ?? "en"), "Delete");
        if (!sure) return;
        await api.post(`${path}/delete`);
        await client.invalidateQueries({ queryKey: ["models"] });
      } else {
        await api.post(`${path}/${verb}`);
      }
    } catch (failure) {
      setError(errorText(failure));
    }
  };

  return (
    <div
      onClick={() => model.installed && onSelect()}
      className={cn(
        "surface rounded-xl border border-edge bg-card px-4 py-3 shadow-card transition-colors has-[[role=radio]:focus-visible]:ring-2 has-[[role=radio]:focus-visible]:ring-ring/40",
        model.installed && "hover:bg-accent/40",
        selected && "border-primary bg-selected hover:bg-selected",
      )}
    >
      <div className="flex items-center gap-4">
        <button
          role="radio"
          aria-checked={selected}
          disabled={!model.installed}
          aria-label={`${model.label}, ${model.display_size}${model.installed ? ", installed" : ""}`}
          className="min-w-0 flex-1 text-left outline-none"
        >
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            {model.tier ? <Badge variant="primary">{model.tier}</Badge> : null}
            <span className="self-baseline text-[13.5px] font-medium">{model.label}</span>
            <span className="self-baseline text-[12px] text-muted-foreground">{model.display_size}</span>
            {model.recommended ? <Badge variant="success">Recommended for this PC</Badge> : null}
            {model.installed ? (
              <Badge variant="success">
                <Check className="size-3" />
                Installed
              </Badge>
            ) : null}
          </div>
          <div className="mt-0.5 text-[12.5px] text-muted-foreground">{model.description}</div>
          {note ? <div className="mt-0.5 text-[12.5px] text-muted-foreground">{note}</div> : null}
          {model.needs ? <div className="mt-0.5 text-[12px] text-muted-foreground">Needs {model.needs}.</div> : null}
          {blocked ? (
            <div className="mt-1.5 flex items-start gap-1.5 text-[12px]">
              <TriangleAlert aria-hidden className="mt-px size-3.5 shrink-0 text-warning" />
              <span>
                <span className="text-warning">{blocked.reason}</span> <span className="text-muted-foreground">{blocked.fix}</span>
              </span>
            </div>
          ) : null}
        </button>
        <div className="flex shrink-0 gap-2">
          {active ? (
            <>
              <Button variant="outline" size="sm" onClick={act(download?.state === "paused" ? "resume" : "pause")}>
                {download?.state === "paused" ? "Resume" : "Pause"}
              </Button>
              <Button variant="outline" size="sm" onClick={act("cancel")}>
                Cancel
              </Button>
            </>
          ) : queued ? (
            <Button variant="outline" size="sm" onClick={act("cancel")}>
              Cancel
            </Button>
          ) : model.installed ? (
            <Button variant="outline" size="sm" onClick={act("delete")}>
              Delete
            </Button>
          ) : (
            <>
              <Button size="sm" disabled={Boolean(blocked)} onClick={act("download")}>
                {download?.state === "failed" ? "Try again" : "Download"}
              </Button>
              {download?.state === "failed" ? (
                <Button variant="outline" size="sm" onClick={act("cancel")}>
                  Cancel
                </Button>
              ) : null}
            </>
          )}
        </div>
      </div>
      {active && download ? (
        <div className="mt-3">
          <ProgressBar value={download.bytes_total ? download.bytes_done / download.bytes_total : 0} />
          <div className="mt-1.5 text-[12px] text-muted-foreground">{downloadLine(download)}</div>
        </div>
      ) : null}
      {queued ? (
        <div className="mt-3 text-[12px] text-muted-foreground">Waiting for the other download to finish.</div>
      ) : null}
      {download?.state === "failed" ? <InlineError>The download stopped. {download.error}</InlineError> : null}
      {error ? <InlineError>{error}</InlineError> : null}
    </div>
  );
}
