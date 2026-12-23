import { Check, Copy } from "lucide-react";
import { useEffect, useState } from "react";
import { copyText } from "../lib/platform";
import { IconSwap } from "./parts";
import { Button } from "./ui/button";

/** How long the tick, or the news that it failed, stays. */
const SHOWN_MS = 2500;

/** Puts what `read` gives on the clipboard and shows a tick for a moment. `small` is the icon alone, for a card's heading. */
export function CopyButton({ label, read, small = false, disabled }: { label: string; read: () => string | Promise<string>; small?: boolean; disabled?: boolean }) {
  const [shown, setShown] = useState<"copied" | "failed" | null>(null);
  useEffect(() => {
    if (!shown) return;
    const timer = setTimeout(() => setShown(null), SHOWN_MS);
    return () => clearTimeout(timer);
  }, [shown]);
  const copy = async () => {
    try {
      await copyText(await read());
      setShown("copied");
    } catch {
      setShown("failed");
    }
  };
  const said = shown === "failed" ? "Couldn't copy" : shown === "copied" ? "Copied" : label;
  return (
    <Button variant={small ? "ghost" : "outline"} size={small ? "icon-sm" : "default"} className={small ? "size-6" : undefined} disabled={disabled} aria-label={small ? said : undefined} title={small ? said : undefined} onClick={() => void copy()}>
      <IconSwap idle={Copy} done={Check} on={shown === "copied"} />
      {small ? null : said}
    </Button>
  );
}
