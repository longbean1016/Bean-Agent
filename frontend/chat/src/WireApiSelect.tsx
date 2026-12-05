import { Check, ChevronDown } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";

import type { ModelWireApi } from "./types";

export const WIRE_API_OPTIONS: ReadonlyArray<{ id: ModelWireApi; label: string }> = [
  { id: "chat_completions", label: "Chat Completions (/chat/completions)" },
  { id: "responses", label: "Responses (/responses)" },
];

export function WireApiSelect(props: {
  value: ModelWireApi;
  onChange: (value: ModelWireApi) => void;
  ariaLabel: string;
  disabled?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const selected = WIRE_API_OPTIONS.find((option) => option.id === props.value) ?? WIRE_API_OPTIONS[0];
  const listId = useId();

  useEffect(() => {
    if (!open) return undefined;
    const closeOnOutsidePointer = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", closeOnOutsidePointer);
    return () => document.removeEventListener("pointerdown", closeOnOutsidePointer);
  }, [open]);

  return <div className="model-adapter-select" ref={rootRef}>
    <button
      type="button"
      className="model-adapter-trigger"
      aria-label={`${props.ariaLabel}：${selected.id === "responses" ? "Responses" : "Chat Completions"}`}
      aria-haspopup="listbox"
      aria-expanded={open}
      aria-controls={listId}
      disabled={props.disabled}
      onClick={() => setOpen((value) => !value)}
    >
      <span>{selected.id === "responses" ? "Responses" : "Chat Completions"}</span>
      <ChevronDown size={15} aria-hidden="true" />
    </button>
    {open ? <div id={listId} className="model-adapter-menu" role="listbox" aria-label={`${props.ariaLabel}选项`}>
      {WIRE_API_OPTIONS.map((option) => <button
        key={option.id}
        type="button"
        role="option"
        aria-selected={option.id === props.value}
        onClick={() => {
          props.onChange(option.id);
          setOpen(false);
        }}
      >
        <span>{option.label}</span>
        <Check size={15} aria-hidden="true" />
      </button>)}
    </div> : null}
  </div>;
}
