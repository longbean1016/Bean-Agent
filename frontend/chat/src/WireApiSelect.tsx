import { Check, ChevronDown } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";

import type { ModelWireApi } from "./types";

export const WIRE_API_OPTIONS: ReadonlyArray<{ id: ModelWireApi; label: string; shortLabel: string }> = [
  { id: "chat_completions", label: "Chat Completions (/chat/completions)", shortLabel: "Chat Completions" },
  { id: "responses", label: "Responses (/responses)", shortLabel: "Responses" },
];

export function WireApiSelect(props: {
  value: ModelWireApi;
  onChange: (value: ModelWireApi) => void;
  ariaLabel: string;
  disabled?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const selectedIndex = Math.max(0, WIRE_API_OPTIONS.findIndex((option) => option.id === props.value));
  const selected = WIRE_API_OPTIONS[selectedIndex];
  const listId = useId();

  useEffect(() => {
    if (!open) return undefined;
    optionRefs.current[selectedIndex]?.focus();
    const closeOnOutsidePointer = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", closeOnOutsidePointer);
    return () => document.removeEventListener("pointerdown", closeOnOutsidePointer);
  }, [open, selectedIndex]);

  const focusOption = (index: number) => {
    const nextIndex = (index + WIRE_API_OPTIONS.length) % WIRE_API_OPTIONS.length;
    optionRefs.current[nextIndex]?.focus();
  };

  return <div className="model-adapter-select" ref={rootRef}>
    <button
      type="button"
      className="model-adapter-trigger"
      aria-label={`${props.ariaLabel}：${selected.shortLabel}`}
      aria-haspopup="listbox"
      aria-expanded={open}
      aria-controls={listId}
      disabled={props.disabled}
      onClick={() => setOpen((value) => !value)}
      onKeyDown={(event) => {
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
          event.preventDefault();
          setOpen(true);
        }
      }}
    >
      <span>{selected.shortLabel}</span>
      <ChevronDown size={15} aria-hidden="true" />
    </button>
    {open ? <div id={listId} className="model-adapter-menu" role="listbox" aria-label={`${props.ariaLabel}选项`}>
      {WIRE_API_OPTIONS.map((option, index) => <button
        key={option.id}
        ref={(element) => { optionRefs.current[index] = element; }}
        type="button"
        role="option"
        aria-selected={option.id === props.value}
        onClick={() => {
          props.onChange(option.id);
          setOpen(false);
        }}
        onKeyDown={(event) => {
          if (event.key === "ArrowDown") {
            event.preventDefault();
            focusOption(index + 1);
          } else if (event.key === "ArrowUp") {
            event.preventDefault();
            focusOption(index - 1);
          } else if (event.key === "Home") {
            event.preventDefault();
            focusOption(0);
          } else if (event.key === "End") {
            event.preventDefault();
            focusOption(WIRE_API_OPTIONS.length - 1);
          } else if (event.key === "Escape") {
            event.preventDefault();
            setOpen(false);
            rootRef.current?.querySelector<HTMLButtonElement>(".model-adapter-trigger")?.focus();
          }
        }}
      >
        <span>{option.label}</span>
        <Check size={15} aria-hidden="true" />
      </button>)}
    </div> : null}
  </div>;
}
