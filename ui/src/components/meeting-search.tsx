import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { NotebookPen } from "lucide-react";
import { useMemo, useState } from "react";
import { Link } from "react-router";
import { errorText } from "../lib/api";
import { colourOf, defaultLabel, meetingName } from "../lib/meetings";
import { queries } from "../lib/queries";
import { groupHits, liveHits, plainSnippet, snippetParts, type HitGroup } from "../lib/search";
import type { LiveMeeting, MeetingSummary, SearchHit } from "../lib/types";
import { cn } from "../lib/utils";
import { dayLabel, formatDuration } from "../pages/history";
import { Card, InlineError, TEXT_INSET } from "./parts";
import type { Landing } from "./transcript-tools";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";

/** The search opens on this many matches; Show more asks for the most the core gives. */
const FIRST = 50;
const MOST = 200;
/** A meeting shows this many of its matches until asked for the rest. */
const BEST = 3;
// One letter matches nearly every line.
const LEAST_LETTERS = 2;

export interface Found {
  /** True while the box holds enough to search what was said. */
  active: boolean;
  groups: HitGroup[];
  searching: boolean;
  /** The list was cut short: more can be asked for, or it is already as long as it gets. */
  more: "ask" | "most" | null;
  showMore: () => void;
  problem: string;
  /** What the page says when neither a name nor a line matches. */
  nothing: string;
  /** The meeting being recorded, whose matches open the live page. */
  liveId: string | null;
}

/** What was said, and noted, that holds `search`: the core's answer over saved meetings, and the lines of the meeting being recorded now. */
export function useMeetingSearch(search: string, recording: LiveMeeting | null | undefined): Found {
  const needle = search.trim();
  const active = needle.length >= LEAST_LETTERS;
  const [asked, setAsked] = useState({ needle, limit: FIRST });
  const limit = asked.needle === needle ? asked.limit : FIRST;
  const answer = useQuery({ ...queries.meetingSearch(needle, limit), enabled: active, placeholderData: keepPreviousData });
  const hits = active ? answer.data?.hits : undefined;
  const liveId = recording?.id ?? null;
  const groups = useMemo(
    () => groupHits([...(active && recording ? liveHits(recording.id, recording.entries, recording.names, needle) : []), ...(hits ?? [])]),
    [active, recording, needle, hits],
  );
  const searching = active && answer.isFetching;
  const problem = active && answer.isError ? errorText(answer.error) : "";
  return {
    active,
    groups,
    searching,
    more: active && answer.data?.more ? (limit < MOST ? "ask" : "most") : null,
    showMore: () => setAsked({ needle, limit: MOST }),
    problem,
    nothing: !active ? "No meetings match." : problem ? "" : searching ? "Looking through what was said…" : "Nothing matches. Search looks in meeting names, what was said and your notes.",
    liveId,
  };
}

function Snippet({ hit }: { hit: SearchHit }) {
  return (
    <p dir="auto" className="line-clamp-2 min-w-0 text-[13px] leading-snug">
      {hit.field === "english" ? <span className="mr-1.5 text-[11.5px] text-muted-foreground">English</span> : null}
      {snippetParts(hit.snippet).map((part, at) =>
        part.match ? (
          <mark key={at} className="rounded-[3px] bg-[color-mix(in_oklab,var(--warning)_32%,transparent)] text-inherit">
            {part.text}
          </mark>
        ) : (
          part.text
        ),
      )}
    </p>
  );
}

/** One meeting and the lines in it that match; a line opens the meeting at that line. */
function HitCard({ group, meeting, live }: { group: HitGroup; meeting: MeetingSummary | undefined; live: boolean }) {
  const [all, setAll] = useState(false);
  const page = live ? "/meeting-home" : `/meetings/${encodeURIComponent(group.meeting)}`;
  const count = group.hits.length;
  const shown = all ? group.hits : group.hits.slice(0, BEST);
  return (
    <Card className="flex min-w-0 flex-col px-4 py-3">
      <div className="flex items-baseline gap-3">
        <Link to={page} draggable={false} title={group.meeting} className="min-w-0 truncate rounded-sm text-[13.5px] font-medium outline-none hover:underline focus-visible:ring-2 focus-visible:ring-ring/40">
          {meetingName(group.meeting)}
        </Link>
        {live ? <Badge variant="destructive" className="self-center">Recording</Badge> : null}
        <span className="ml-auto shrink-0 text-[12px] text-muted-foreground tabular-nums">
          {meeting ? `${dayLabel(meeting.started, new Date())}, ${meeting.started.slice(11, 16)} · ` : ""}
          {count} {count === 1 ? "match" : "matches"}
        </span>
      </div>
      {/* Opened to all its matches, a meeting scrolls in its own card: the cards beside it share its row's height. */}
      <ul className={cn("mt-1.5 flex flex-col", all && "-mx-2 max-h-[270px] overflow-y-auto px-2")}>
        {shown.map((hit, at) => {
          const note = hit.field === "note";
          const landing: Landing = note ? { moment: hit.start, note: { start: hit.start, snippet: plainSnippet(hit.snippet) } } : { line: hit.entry_id };
          return (
            <li key={at}>
              <Link
                to={page}
                state={landing}
                draggable={false}
                className="-mx-1.5 grid grid-cols-[112px_48px_minmax(0,1fr)] items-baseline gap-x-3 rounded-md px-1.5 py-1 outline-none transition-colors hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/40"
              >
                {/* The icon sits in the line of text, so "Note" keeps the row's baseline. */}
                <span style={hit.key ? { color: colourOf(hit.key) } : undefined} className={cn("min-w-0 truncate text-[12.5px] font-semibold", !hit.key && "text-muted-foreground")}>
                  {note ? <NotebookPen className="mr-1.5 inline size-3.5 align-[-2px]" aria-hidden /> : null}
                  {note ? "Note" : hit.speaker || (hit.key ? defaultLabel(hit.key) : "")}
                </span>
                <time className="text-right text-[11.5px] text-muted-foreground tabular-nums">{hit.start === null ? "" : formatDuration(hit.start)}</time>
                <Snippet hit={hit} />
              </Link>
            </li>
          );
        })}
      </ul>
      {count > BEST ? (
        <Button variant="link" aria-expanded={all} className="mt-1 self-start text-[12.5px]" onClick={() => setAll(!all)}>
          {all ? `Show the best ${BEST}` : `Show all ${count}`}
        </Button>
      ) : null}
    </Card>
  );
}

/** Under the meetings whose names match: each meeting in which the words were said or noted, with those lines. */
export function MeetingSearchResults({ found, meetings, spaced }: { found: Found; meetings: MeetingSummary[]; spaced: boolean }) {
  const byId = useMemo(() => new Map(meetings.map((meeting) => [meeting.id, meeting])), [meetings]);
  if (!found.active || (!found.groups.length && !found.problem)) return null;
  return (
    <section aria-label="Matches in transcripts and notes" className={cn(spaced && "mt-6")}>
      <h2 className={cn(TEXT_INSET, "mb-2 text-[13px] font-semibold text-muted-foreground")}>In transcripts and notes</h2>
      {found.problem ? <div className={TEXT_INSET}><InlineError>{found.problem}</InlineError></div> : null}
      <div className="grid grid-cols-[repeat(auto-fill,minmax(min(520px,100%),1fr))] gap-3">
        {found.groups.map((group) => (
          <HitCard key={group.meeting} group={group} meeting={byId.get(group.meeting)} live={group.meeting === found.liveId} />
        ))}
      </div>
      {found.more ? (
        <p className={cn(TEXT_INSET, "mt-3 flex items-baseline gap-2 text-[12.5px] text-muted-foreground")}>
          {found.more === "ask" ? `These are the best ${FIRST} matches.` : `These are the best ${MOST} matches. Add a word to narrow them down.`}
          {found.more === "ask" ? (
            <Button variant="link" className="text-[12.5px]" onClick={found.showMore}>
              Show more
            </Button>
          ) : null}
        </p>
      ) : null}
    </section>
  );
}
