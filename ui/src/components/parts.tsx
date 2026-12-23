import { ChevronRight, type LucideIcon } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { keyCaps } from "../lib/keys";
import { cn, rolled } from "../lib/utils";
import { Input } from "./ui/input";

/**
 * One alignment rule for every page. Cards start PAGE_EDGE from the sidebar and the window; everything
 * read (a page's title, a section's heading, a card's first word) starts on one line inside that, so text
 * runs down one line and the cards sit just outside it. A card's own text is its 1 px border plus `px-4`
 * in, so text outside a card is inset by TEXT_INSET, the same 17 px. Settings pages keep to a readable width.
 */
// The page keeps a 10 px gutter for its scrollbar on the right whether or not it scrolls, so the right
// padding is 2 px: 12 px from the cards to the window on that side too, with the scrollbar inside it.
export const PAGE_EDGE = "pt-3 pr-0.5 pl-3";
export const TEXT_INSET = "px-[17px]";
/** A page's title: centred on its capitals, so it is level with the buttons and fields on its line; cut short sideways only, so its descenders show. */
export const PAGE_TITLE = "page-title label-centred min-w-0 overflow-x-clip text-ellipsis whitespace-nowrap";

export function PageBody({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cn(PAGE_EDGE, "w-full max-w-[1260px] pb-28", className)}>{children}</div>;
}

/** Responsive two-column layout for widescreen monitors (1440p+), collapsing cleanly to one column below 960 px container width. */
export function TwoColumnGrid({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cn("grid gap-x-6 gap-y-0 @min-[960px]:grid-cols-2 @min-[960px]:items-start", className)}>{children}</div>;
}

export function PageTitle({ title, children }: { title: ReactNode; children?: ReactNode }) {
  return (
    <div className={cn(TEXT_INSET, "mb-1 flex min-h-10 items-center justify-between gap-4")}>
      <h1 className={PAGE_TITLE}>{title}</h1>
      {children}
    </div>
  );
}

export function Section({ title, note, children, action }: { title: string; note?: ReactNode; children: ReactNode; action?: ReactNode }) {
  return (
    <section className="mt-7">
      <div className={cn(TEXT_INSET, "mb-2 flex items-end justify-between gap-4")}>
        <h2 className="text-[13px] font-semibold text-muted-foreground">{title}</h2>
        {action}
      </div>
      {note ? <p className={cn(TEXT_INSET, "-mt-1 mb-2.5 text-[12.5px] text-muted-foreground")}>{note}</p> : null}
      {children}
    </section>
  );
}

export function Card({ className, children, title }: { className?: string; children?: ReactNode; title?: string }) {
  return (
    <div title={title} className={cn("surface rounded-xl border border-edge bg-card shadow-card", className)}>
      {children}
    </div>
  );
}

/** Rows inside one card, separated by hairlines. */
export function Rows({ children, className }: { children: ReactNode; className?: string }) {
  return <Card className={cn("divide-y", className)}>{children}</Card>;
}

export function Row({
  title,
  description,
  children,
  note,
  error,
  stacked = false,
}: {
  title: ReactNode;
  description?: ReactNode;
  children?: ReactNode;
  /** A line under the whole row, for where the control leaves the description too little room. */
  note?: string;
  error?: string;
  stacked?: boolean;
}) {
  return (
    <div className="px-4 py-3">
      <div className={cn("flex gap-x-6 gap-y-2.5", stacked ? "flex-col" : "items-center justify-between")}>
        <div className="min-w-0 flex-1">
          <div className="text-[13.5px] font-medium">{title}</div>
          {description ? <div className="mt-0.5 max-w-[440px] text-[12.5px] text-muted-foreground">{description}</div> : null}
        </div>
        {children ? <div className={cn("flex shrink-0 items-center gap-2", stacked && "w-full")}>{children}</div> : null}
      </div>
      {note ? <p className="mt-2 text-[12.5px] text-pretty text-muted-foreground">{note}</p> : null}
      {error ? <InlineError>{error}</InlineError> : null}
    </div>
  );
}

export function InlineError({ children }: { children: ReactNode }) {
  return <p className="selectable mt-2 text-[12.5px] text-destructive">{children}</p>;
}

export function Detail({ term, children }: { term: string; children: ReactNode }) {
  return (
    <>
      <dt className="text-muted-foreground">{term}</dt>
      <dd className="min-w-0 break-words">{children}</dd>
    </>
  );
}

export interface Choice<T extends string> {
  value: T;
  title: ReactNode;
  description: string;
  disabled?: boolean;
}

export function RadioDot({ selected }: { selected: boolean }) {
  return (
    <span className={cn("grid size-3.5 shrink-0 place-items-center rounded-full border", selected ? "border-primary" : "border-input")}>
      {selected ? <span className="size-1.5 rounded-full bg-primary" /> : null}
    </span>
  );
}

/**
 * A few mutually exclusive options on one line, equal in width, the chosen one on a card that slides to it
 * for a click and jumps to it for the arrow keys: a key held down would otherwise leave the card trailing behind.
 * Give it a width that is a whole number of segments, so two of them stacked share their dividing lines.
 */
export function Segmented<T extends string>({
  value,
  options,
  onChange,
  label,
  className,
}: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (value: T) => void;
  label: string;
  className?: string;
}) {
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  const [byKeys, setByKeys] = useState(false);
  const at = Math.max(options.findIndex((option) => option.value === value), 0);
  const keys = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1 : event.key === "ArrowLeft" || event.key === "ArrowUp" ? -1 : 0;
    if (!step) return;
    event.preventDefault();
    const next = (at + step + options.length) % options.length;
    setByKeys(true);
    onChange(options[next]!.value);
    buttons.current[next]?.focus();
  };
  return (
    <div
      role="radiogroup"
      aria-label={label}
      onKeyDown={keys}
      onPointerDown={() => setByKeys(false)}
      className={cn("relative grid h-8 rounded-[calc(var(--r-button)+3px)] bg-muted p-[3px]", className)}
      style={{ gridTemplateColumns: `repeat(${options.length}, minmax(0, 1fr))` }}
    >
      <span
        aria-hidden
        className={cn("absolute inset-y-[3px] left-[3px] rounded-button border border-edge bg-[var(--thumb-seg)] shadow-xs transition-transform duration-[var(--page-dur)]", byKeys && "transition-none")}
        style={{ width: `calc((100% - 6px) / ${options.length})`, transform: `translateX(${at * 100}%)` }}
      />
      {options.map((option, index) => {
        const selected = index === at;
        return (
          <button
            key={option.value}
            ref={(element) => {
              buttons.current[index] = element;
            }}
            role="radio"
            aria-checked={selected}
            tabIndex={selected ? 0 : -1}
            onClick={() => onChange(option.value)}
            className={cn(
              "relative flex cursor-pointer items-center justify-center rounded-button text-[12.5px] font-medium text-muted-foreground outline-none transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/40",
              selected && "text-foreground",
            )}
          >
            <span className="label-centred">{option.label}</span>
          </button>
        );
      })}
    </div>
  );
}

/** Mutually exclusive options as cards with a radio dot: Mode, Output mode. */
export function ChoiceCards<T extends string>({ value, choices, onChange, label }: { value: T; choices: Choice<T>[]; onChange: (value: T) => void; label: string }) {
  return (
    <div role="radiogroup" aria-label={label} className="grid gap-3" style={{ gridTemplateColumns: `repeat(${choices.length}, minmax(0, 1fr))` }}>
      {choices.map((choice) => {
        const selected = choice.value === value;
        return (
          <button
            key={choice.value}
            role="radio"
            aria-checked={selected}
            disabled={choice.disabled}
            onClick={() => onChange(choice.value)}
            className={cn(
              "flex flex-col items-start surface rounded-xl border border-edge bg-card px-4 py-3 text-left shadow-card outline-none transition-colors hover:bg-accent/50 focus-visible:ring-2 focus-visible:ring-ring/40 disabled:pointer-events-none disabled:opacity-55",
              selected && "border-primary bg-selected hover:bg-selected",
            )}
          >
            <span className="flex items-center gap-2 text-[13.5px] font-medium">
              <RadioDot selected={selected} />
              {choice.title}
            </span>
            <span className="mt-1 pl-5.5 text-[12.5px] text-muted-foreground">{choice.description}</span>
          </button>
        );
      })}
    </div>
  );
}

export function KeyCaps({ combo, placeholder = "Not set" }: { combo: string; placeholder?: string }) {
  const caps = keyCaps(combo);
  if (!caps.length) return <span className="text-[12.5px] text-muted-foreground">{placeholder}</span>;
  return (
    <span className="flex flex-wrap items-center gap-1">
      {caps.map((cap, index) => (
        <kbd
          key={`${cap}-${index}`}
          className="inline-flex h-6 min-w-6 items-center justify-center rounded-md border border-b-2 border-input bg-card px-1.5 font-sans text-[12px] font-medium shadow-xs"
        >
          {cap}
        </kbd>
      ))}
    </span>
  );
}

export function ProgressBar({ value, className }: { value: number; className?: string }) {
  return (
    <div className={cn("h-1 overflow-hidden rounded-full bg-muted", className)}>
      <div className="h-full rounded-full bg-primary transition-[width] duration-150" style={{ width: `${Math.round(Math.min(Math.max(value, 0), 1) * 100)}%` }} />
    </div>
  );
}

/** A number box that holds what is typed and commits a clamped value when the user leaves it. */
export function NumberField({
  value,
  min,
  max,
  step,
  onChange,
  suffix,
  label,
}: {
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  suffix: string;
  label: string;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const commit = () => {
    const parsed = Number.parseFloat(text);
    const next = Number.isFinite(parsed) ? Math.min(Math.max(parsed, min), max) : value;
    setText(String(next));
    if (next !== value) onChange(next);
  };
  return (
    <label className="flex items-center gap-1.5 text-[12.5px] text-muted-foreground">
      <Input
        aria-label={label}
        type="number"
        className="w-[72px] text-foreground"
        value={text}
        min={min}
        max={max}
        step={step}
        onChange={(event) => setText(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => event.key === "Enter" && commit()}
      />
      {suffix}
    </label>
  );
}

/** A native disclosure styled as a quiet link: "Advanced". */
export function Disclosure({ label, children, defaultOpen = false }: { label: string; children: ReactNode; defaultOpen?: boolean }) {
  return (
    <details className="group mt-3" open={defaultOpen}>
      <summary className="ml-[17px] inline-flex cursor-default list-none items-center gap-1 text-[13px] font-medium text-primary [&::-webkit-details-marker]:hidden">
        {label}
        <ChevronRight className="size-3.5 transition-transform group-open:rotate-90" />
      </summary>
      {/* Padding, not a margin: a margin would sit outside the part that opens and closes, and jump. */}
      <div className="pt-2">{children}</div>
    </details>
  );
}

/** One icon that turns into another while `on`, in the same spot: Copy into a tick. Words nearby must say it too; the icons are hidden from screen readers. */
export function IconSwap({ idle: Idle, done: Done, on }: { idle: LucideIcon; done: LucideIcon; on: boolean }) {
  return (
    <span className="swap" data-done={on || undefined} aria-hidden>
      <Idle />
      <Done />
    </span>
  );
}

export type Tone = "success" | "warning" | "destructive" | "muted" | "primary";

export function StatusDot({ tone }: { tone: Tone }) {
  const color = {
    success: "text-success",
    warning: "text-warning",
    destructive: "text-destructive",
    muted: "text-muted-foreground/60",
    primary: "text-primary",
  }[tone];
  return <span className={cn("inline-block size-1.5 shrink-0 rounded-[var(--r-dot)] bg-current shadow-[var(--dot-glow)]", color)} />;
}

const EXIT_MS = 160;

export interface MenuItem {
  label: string;
  icon?: LucideIcon;
  /** A speaker's colour, shown as that speaker's square where the icon would be. */
  swatch?: string;
  onSelect: () => void;
  /** The key that does the same without the menu, shown on the right. */
  shortcut?: string;
  danger?: boolean;
}

/** A right-click menu at (x, y), kept inside the window. Escape, a click elsewhere, scrolling or leaving the window closes it. */
export function ContextMenu({ x, y, label, items, onClose: closed }: { x: number; y: number; label: string; items: MenuItem[]; onClose: () => void }) {
  const menu = useRef<HTMLDivElement>(null);
  const opener = useRef<Element | null>(null);
  const [place, setPlace] = useState({ left: x, top: y });
  const [leaving, setLeaving] = useState(false);
  // It fades out before it goes; reduced motion makes that fade a millisecond.
  const onClose = useCallback(() => setLeaving(true), []);
  useEffect(() => {
    if (!leaving) return;
    const timer = setTimeout(closed, EXIT_MS);
    return () => clearTimeout(timer);
  }, [leaving, closed]);
  useLayoutEffect(() => {
    opener.current = document.activeElement;
    const box = menu.current!.getBoundingClientRect();
    setPlace({ left: Math.max(4, Math.min(x, window.innerWidth - box.width - 4)), top: Math.max(4, Math.min(y, window.innerHeight - box.height - 4)) });
    menu.current!.querySelector("button")?.focus();
  }, [x, y]);
  useEffect(() => {
    const elsewhere = (event: Event) => {
      if (!menu.current?.contains(event.target as Node)) onClose();
    };
    window.addEventListener("pointerdown", elsewhere, true);
    window.addEventListener("scroll", elsewhere, true);
    window.addEventListener("blur", onClose);
    window.addEventListener("resize", onClose);
    return () => {
      window.removeEventListener("pointerdown", elsewhere, true);
      window.removeEventListener("scroll", elsewhere, true);
      window.removeEventListener("blur", onClose);
      window.removeEventListener("resize", onClose);
    };
  }, [onClose]);
  const close = () => {
    onClose();
    if (opener.current instanceof HTMLElement) opener.current.focus();
  };
  const keys = (event: KeyboardEvent<HTMLDivElement>) => {
    const buttons = [...menu.current!.querySelectorAll("button")];
    const at = buttons.indexOf(document.activeElement as HTMLButtonElement);
    const step = event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0;
    if (event.key === "Escape" || event.key === "Tab") {
      event.preventDefault();
      close();
    } else if (step) {
      event.preventDefault();
      buttons[(at + step + buttons.length) % buttons.length]?.focus();
    }
  };
  return (
    <div
      ref={menu}
      role="menu"
      aria-label={label}
      onKeyDown={keys}
      onContextMenu={(event) => event.preventDefault()}
      style={place}
      // Its own width whatever room is left of the window where it opens: it is measured, then moved inside.
      className={cn("surface-float fixed z-50 w-max min-w-[176px] origin-top-left rounded-lg border border-edge bg-popover p-1 shadow-lg", leaving ? "pointer-events-none exit-pop" : "enter-pop")}
    >
      {items.map(({ label: name, icon: Icon, swatch, onSelect, shortcut, danger }) => (
        <button
          key={name}
          role="menuitem"
          onClick={() => {
            close();
            onSelect();
          }}
          className={cn(
            "flex h-8 w-full items-center gap-2.5 rounded-md px-2.5 text-[13px] outline-none hover:bg-accent focus:bg-accent [&_svg]:size-4",
            danger ? "text-destructive" : "text-foreground",
          )}
        >
          {swatch ? <span className="mx-[3px] size-2.5 shrink-0 rounded-[3px]" style={{ background: swatch }} /> : Icon ? <Icon /> : null}
          <span className="flex-1 text-left">{name}</span>
          {shortcut ? <span className="text-[11.5px] text-muted-foreground">{shortcut}</span> : null}
        </button>
      ))}
    </div>
  );
}

/** How long a number takes to roll to a new value. */
const ROLL_MS = 600;

/**
 * *target*, reached by rolling from the number last shown when it changes while it is on screen. The first number
 * is shown as it is, so nothing counts up when a page opens; a change part-way through a roll carries on from there.
 */
function useCountUp(target: number): number {
  const [shown, setShown] = useState(target);
  const current = useRef(target);
  useEffect(() => {
    const from = current.current;
    if (from === target || matchMedia("(prefers-reduced-motion: reduce)").matches) {
      current.current = target;
      setShown(target);
      return;
    }
    const began = performance.now();
    let frame = requestAnimationFrame(function tick(now) {
      current.current = rolled(from, target, (now - began) / ROLL_MS);
      setShown(current.current);
      if (current.current !== target) frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [target]);
  return shown;
}

/**
 * One number on a card: what it counts, the number, and a line under it. Given `rolls` (the number behind `value`
 * and how to write it), a change while the card is on screen rolls from the old number to the new one.
 */
export function Stat({
  label,
  value,
  detail,
  className,
  title,
  rolls,
}: {
  label: string;
  value: string;
  detail?: ReactNode;
  className?: string;
  title?: string;
  rolls?: { to: number; format: (value: number) => string };
}) {
  const shown = Math.round(useCountUp(rolls?.to ?? 0));
  return (
    <Card className={cn("px-4 py-4", className)} title={title}>
      <p className="text-[12.5px] text-muted-foreground">{label}</p>
      <p className="mt-1 text-[24px] leading-tight font-semibold tabular-nums">
        {rolls && shown !== rolls.to ? (
          <>
            {/* The moving number is for the eye; a screen reader gets where it ends. */}
            <span aria-hidden>{rolls.format(shown)}</span>
            <span className="sr-only">{value}</span>
          </>
        ) : (
          value
        )}
      </p>
      {detail ? <p className="mt-0.5 text-[12.5px] text-muted-foreground">{detail}</p> : null}
    </Card>
  );
}

/** One bar of a `Bars` chart: its value and what hovering it says it is. */
export interface Bar {
  value: number;
  label: string;
}

/**
 * Bars from a shared zero baseline, the last one drawn lighter while its period is still running. A dashed line marks
 * the usual value when there is one. Each bar's whole column takes the hover, so a short bar is as easy to point at as
 * a tall one; a table carries the numbers for screen readers.
 */
export function Bars({
  title,
  bars,
  format,
  axis,
  usual,
  partial = true,
  headerControls,
  className,
}: {
  title: string;
  bars: Bar[];
  format: (value: number) => string;
  axis: [string, string];
  usual?: number | null;
  partial?: boolean;
  headerControls?: ReactNode;
  className?: string;
}) {
  const [hovered, setHovered] = useState<number | null>(null);
  const [focused, setFocused] = useState<number | null>(null);
  const active = hovered ?? focused;
  const top = Math.max(...bars.map((bar) => bar.value), usual ?? 0, 0);
  const shown = bars[active ?? bars.length - 1];
  const usualAt = usual && top > 0 ? (usual / top) * 100 : null;
  const onKeys = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!bars.length) return;
    const current = focused ?? bars.length - 1;
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      setFocused(Math.max(0, current - 1));
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      setFocused(Math.min(bars.length - 1, current + 1));
    } else if (event.key === "Home") {
      event.preventDefault();
      setFocused(0);
    } else if (event.key === "End") {
      event.preventDefault();
      setFocused(bars.length - 1);
    }
  };
  return (
    <Card className={cn("flex flex-col px-4 py-4", className)}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-baseline gap-3">
          <h3 className="text-[12.5px] text-muted-foreground">{title}</h3>
          {shown ? (
            <p className="text-[12.5px] tabular-nums" aria-live="polite">
              <span className="text-muted-foreground">{shown.label} </span>
              <span className="font-medium">{format(shown.value)}</span>
            </p>
          ) : null}
        </div>
        {headerControls ? <div className="flex flex-wrap items-center gap-2">{headerControls}</div> : null}
      </div>
      <div
        role="group"
        aria-label={`${title}. The left and right arrow keys read out each bar.`}
        tabIndex={0}
        onKeyDown={onKeys}
        onFocus={() => setFocused((prev) => prev ?? bars.length - 1)}
        onBlur={() => setFocused(null)}
        onPointerLeave={() => setHovered(null)}
        className="relative mt-3 flex min-h-32 flex-1 items-end gap-[2px] border-b border-border outline-none focus-visible:ring-2 focus-visible:ring-ring/40 focus-visible:rounded-sm"
      >
        {top > 0 ? (
          <>
            <span aria-hidden className="pointer-events-none absolute top-0 left-0 z-10 rounded bg-popover/90 px-1 text-[10.5px] text-muted-foreground tabular-nums">
              {format(top)}
            </span>
            <div aria-hidden className="pointer-events-none absolute inset-x-0 bottom-1/2 border-t border-dashed border-border/70" />
          </>
        ) : null}
        {bars.map((bar, index) => {
          const unfinished = partial && index === bars.length - 1;
          const isCurrent = active === index;
          return (
            <div key={index} className="flex h-full flex-1 items-end" onPointerEnter={() => setHovered(index)}>
              <div
                className={cn(
                  "w-full rounded-t-[4px] transition-colors",
                  bar.value <= 0 ? "bg-muted" : unfinished ? "bg-primary/45" : "bg-primary",
                  active !== null && !isCurrent && bar.value > 0 && "opacity-50",
                  focused === index && "ring-1 ring-ring",
                )}
                style={{ height: bar.value > 0 && top > 0 ? `max(3px, ${(bar.value / top) * 100}%)` : "2px" }}
              />
            </div>
          );
        })}
        {usualAt !== null ? (
          <div className="pointer-events-none absolute inset-x-0 border-t border-dashed border-foreground/40" style={{ bottom: `${usualAt}%` }}>
            <span className={cn("absolute right-0 rounded bg-popover px-1 text-[11px] text-muted-foreground tabular-nums", usualAt > 80 ? "top-[2px]" : "-top-[17px]")}>
              usually {format(usual ?? 0)}
            </span>
          </div>
        ) : null}
      </div>
      <div aria-hidden className="mt-1.5 flex justify-between text-[11.5px] text-muted-foreground">
        <span>{axis[0]}</span>
        <span>{axis[1]}</span>
      </div>
      <table className="sr-only">
        <caption>{title}</caption>
        <tbody>
          {bars.map((bar, index) => (
            <tr key={index}>
              <th scope="row">{bar.label}</th>
              <td>{format(bar.value)}</td>
            </tr>
          ))}
          {usual ? (
            <tr>
              <th scope="row">Usually</th>
              <td>{format(usual)}</td>
            </tr>
          ) : null}
        </tbody>
      </table>
    </Card>
  );
}

const WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

function formatHour(hour: number): string {
  const period = hour < 12 ? "am" : "pm";
  const h = hour % 12 || 12;
  return `${h}${period}`;
}

const HOURS = Array.from({ length: 24 }, (_, hour) => hour);

/** One square of the heatmap: a day of the week, Monday first, and an hour of it. */
export interface WeekHour {
  day: number;
  hour: number;
}

/** Where `key` goes from a square, no further than the edge; null for a key the heatmap has no use for. */
export function movedOnHeatmap({ day, hour }: WeekHour, key: string): WeekHour | null {
  if (key === "ArrowLeft") return { day, hour: Math.max(0, hour - 1) };
  if (key === "ArrowRight") return { day, hour: Math.min(23, hour + 1) };
  if (key === "ArrowUp") return { day: Math.max(0, day - 1), hour };
  if (key === "ArrowDown") return { day: Math.min(6, day + 1), hour };
  if (key === "Home") return { day, hour: 0 };
  if (key === "End") return { day, hour: 23 };
  return null;
}

/** The square with the most dictations, the first of them in the week. */
export function busiestHour(matrix: number[][]): WeekHour {
  const peak = Math.max(0, ...matrix.flat());
  const day = Math.max(0, matrix.findIndex((hours) => hours.includes(peak)));
  return { day, hour: Math.max(0, matrix[day]?.indexOf(peak) ?? 0) };
}

/**
 * 7x24 dictation activity heatmap (Monday-Sunday across 0-23h). One stop for the Tab key, as `Bars` is: the arrow keys
 * go from square to square, starting at the busiest, and a table carries the numbers for screen readers.
 */
export function ActivityHeatmap({ matrix, className }: { matrix: number[][]; className?: string }) {
  const [hovered, setHovered] = useState<WeekHour | null>(null);
  const [focused, setFocused] = useState<WeekHour | null>(null);
  const active = hovered ?? focused;
  const peak = Math.max(0, ...matrix.flat());
  const dictations = (value: number) => `${value} ${value === 1 ? "dictation" : "dictations"}`;
  const onKeys = (event: KeyboardEvent<HTMLDivElement>) => {
    const next = movedOnHeatmap(focused ?? busiestHour(matrix), event.key);
    if (!next) return;
    event.preventDefault();
    setHovered(null);
    setFocused(next);
  };
  const tone = (value: number) => {
    if (value <= 0 || peak <= 0) return "bg-muted";
    const ratio = value / peak;
    if (ratio >= 0.75) return "bg-primary";
    if (ratio >= 0.45) return "bg-primary/70";
    if (ratio >= 0.2) return "bg-primary/45";
    return "bg-primary/25";
  };
  const readout = active
    ? `${WEEKDAYS[active.day]} ${formatHour(active.hour)}, ${dictations(matrix[active.day]?.[active.hour] ?? 0)}`
    : peak > 0
      ? `At most ${peak.toLocaleString()} in an hour`
      : "No dictations yet";
  return (
    <Card className={cn("flex flex-col px-4 py-4", className)}>
      <div className="flex items-baseline justify-between gap-3">
        <h3 className="text-[12.5px] text-muted-foreground">When you dictate</h3>
        <p className="text-[12px] text-muted-foreground tabular-nums" aria-live="polite">
          {readout}
        </p>
      </div>
      <div
        role="group"
        aria-label="When you dictate. The arrow keys read out each hour."
        tabIndex={0}
        onKeyDown={onKeys}
        onFocus={() => setFocused((prev) => prev ?? hovered ?? busiestHour(matrix))}
        onBlur={() => setFocused(null)}
        onPointerLeave={() => setHovered(null)}
        className="-mx-1 mt-2 -mb-1 flex flex-col gap-1 rounded-md p-1 outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
      >
        {WEEKDAYS.map((dayName, day) => (
          <div key={dayName} aria-hidden className="grid grid-cols-[28px_repeat(24,minmax(0,1fr))] items-center gap-[3px]">
            <span className="text-[10.5px] text-muted-foreground">{dayName}</span>
            {HOURS.map((hour) => {
              const value = matrix[day]?.[hour] ?? 0;
              return (
                <div
                  key={hour}
                  onPointerEnter={() => setHovered({ day, hour })}
                  className={cn(
                    "h-3.5 w-full rounded-[3px] transition-opacity",
                    tone(value),
                    active && (active.day !== day || active.hour !== hour) && value > 0 && "opacity-75",
                    focused?.day === day && focused.hour === hour && "ring-1 ring-ring",
                  )}
                />
              );
            })}
          </div>
        ))}
        <div aria-hidden className="mt-0.5 grid grid-cols-[28px_1fr] items-center gap-[3px] text-[10.5px] text-muted-foreground">
          <span />
          <div className="flex justify-between">
            <span>12am</span>
            <span>6am</span>
            <span>12pm</span>
            <span>6pm</span>
            <span>11pm</span>
          </div>
        </div>
      </div>
      <div className="sr-only">
        <table>
          <caption>When you dictate</caption>
          <thead>
            <tr>
              <td />
              {HOURS.map((hour) => (
                <th key={hour} scope="col">
                  {formatHour(hour)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {WEEKDAYS.map((dayName, day) => (
              <tr key={dayName}>
                <th scope="row">{dayName}</th>
                {HOURS.map((hour) => (
                  <td key={hour}>{dictations(matrix[day]?.[hour] ?? 0)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

const DAY_LABEL: Intl.DateTimeFormatOptions = { weekday: "short", day: "numeric", month: "short" };

/** Parses a server-supplied local "YYYY-MM-DD" date, falling back to the browser's current day. */
export function parseIsoDate(iso?: string): Date {
  if (iso && /^\d{4}-\d{2}-\d{2}$/.test(iso)) {
    const [y, m, d] = iso.split("-").map(Number);
    return new Date(y!, m! - 1, d!);
  }
  return new Date();
}

/** Bars for the last `values.length` days, today last. */
export function dayBars(values: number[], now: Date = new Date()): Bar[] {
  return values.map((value, index) => {
    const back = values.length - 1 - index;
    const day = new Date(now.getFullYear(), now.getMonth(), now.getDate() - back);
    return { value, label: back ? day.toLocaleDateString(undefined, DAY_LABEL) : "Today" };
  });
}

/** "4 Oct" for the first of `count` days ending today. */
export function firstDayLabel(count: number, now: Date = new Date()): string {
  return new Date(now.getFullYear(), now.getMonth(), now.getDate() - (count - 1)).toLocaleDateString(undefined, { day: "numeric", month: "short" });
}
