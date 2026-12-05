import { Check, ChevronDown } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";

export interface OptionSelectOption<T extends string> {
  id: T;
  label: string;
  triggerLabel?: string;
}

export function OptionSelect<T extends string>(props: {
  value: T;
  options: ReadonlyArray<OptionSelectOption<T>>;
  ariaLabel: string;
  disabled?: boolean;
  onChange: (value: T) => void;
}) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const selectedIndex = Math.max(0, props.options.findIndex((option) => option.id === props.value));
  const selected = props.options[selectedIndex];
  const listId = useId();

  useEffect(() => {
    if (!open) return undefined;
    // 打开即聚焦当前选项，键盘用户无需再从触发器跨过整个菜单。
    optionRefs.current[selectedIndex]?.focus();
    const closeOnOutsidePointer = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", closeOnOutsidePointer);
    return () => document.removeEventListener("pointerdown", closeOnOutsidePointer);
  }, [open, selectedIndex]);

  const focusOption = (index: number) => {
    const nextIndex = (index + props.options.length) % props.options.length;
    optionRefs.current[nextIndex]?.focus();
  };

  return <div className="model-adapter-select" ref={rootRef}>
    <button
      type="button"
      className="model-adapter-trigger"
      aria-label={`${props.ariaLabel}：${selected.triggerLabel ?? selected.label}`}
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
      <span>{selected.triggerLabel ?? selected.label}</span>
      <ChevronDown size={15} aria-hidden="true" />
    </button>
    {open ? <div id={listId} className="model-adapter-menu" role="listbox" aria-label={`${props.ariaLabel}选项`}>
      {props.options.map((option, index) => <button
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
            focusOption(props.options.length - 1);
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
