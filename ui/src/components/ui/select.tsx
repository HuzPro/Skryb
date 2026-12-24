import * as SelectPrimitive from "@radix-ui/react-select";
import { Check, ChevronDown } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "../../lib/utils";

export interface Option {
  value: string;
  label: string;
  /** Shown before the label, in the list and once chosen. */
  icon?: ReactNode;
  disabled?: boolean;
}

/** A shadcn-style select over a plain list of options; Radix needs a non-empty value, so "" maps to a sentinel. */
export function Select({
  value,
  options,
  onChange,
  disabled,
  className,
  label,
  onOpenChange,
  align = "start",
}: {
  value: string;
  options: Option[];
  onChange: (value: string) => void;
  disabled?: boolean;
  className?: string;
  label?: string;
  onOpenChange?: (open: boolean) => void;
  /** Which edge of the field a list wider than it keeps to; "end" for a field at a card's right edge. */
  align?: "start" | "end";
}) {
  const encode = (raw: string) => (raw === "" ? "\u0000" : raw);
  const decode = (raw: string) => (raw === "\u0000" ? "" : raw);
  return (
    <SelectPrimitive.Root value={encode(value)} onValueChange={(next) => onChange(decode(next))} onOpenChange={onOpenChange} disabled={disabled ?? false}>
      <SelectPrimitive.Trigger
        aria-label={label}
        className={cn(
          "flex h-8 w-full min-w-0 items-center justify-between gap-2 rounded-md border border-input bg-card px-2.5 text-[13px] shadow-xs outline-none transition-colors hover:bg-accent/60 focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/25 disabled:opacity-50 [&>span]:truncate",
          className,
        )}
      >
        <SelectPrimitive.Value />
        <ChevronDown className="size-3.5 shrink-0 text-muted-foreground" />
      </SelectPrimitive.Trigger>
      <SelectPrimitive.Portal>
        {/* As high as the 14 languages. A longer list ends in the middle of a row, which shows that it goes on. */}
        <SelectPrimitive.Content
          position="popper"
          align={align}
          sideOffset={4}
          className="surface-float z-50 data-[state=closed]:exit-pop data-[state=open]:enter-pop max-h-[min(414px,var(--radix-select-content-available-height))] min-w-[var(--radix-select-trigger-width)] origin-[var(--radix-select-content-transform-origin)] overflow-hidden rounded-lg border border-edge bg-popover p-1 shadow-lg"
        >
          <SelectPrimitive.Viewport>
            {options.map((option) => (
              <SelectPrimitive.Item
                key={option.value}
                value={encode(option.value)}
                disabled={option.disabled}
                className="relative flex h-7 items-center rounded-md pr-7 pl-2 text-[13px] outline-none select-none data-[highlighted]:bg-accent data-[disabled]:opacity-50"
              >
                <SelectPrimitive.ItemText>
                  {option.icon ? (
                    <span className="flex items-center gap-2">
                      {option.icon}
                      {option.label}
                    </span>
                  ) : (
                    option.label
                  )}
                </SelectPrimitive.ItemText>
                <SelectPrimitive.ItemIndicator className="absolute right-2">
                  <Check className="size-3.5" />
                </SelectPrimitive.ItemIndicator>
              </SelectPrimitive.Item>
            ))}
          </SelectPrimitive.Viewport>
        </SelectPrimitive.Content>
      </SelectPrimitive.Portal>
    </SelectPrimitive.Root>
  );
}
