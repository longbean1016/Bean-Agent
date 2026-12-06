import { OptionSelect } from "./OptionSelect";
import type { ModelWireApi } from "./types";

export const WIRE_API_OPTIONS: ReadonlyArray<{ id: ModelWireApi; label: string; triggerLabel: string }> = [
  { id: "chat_completions", label: "Chat Completions (/chat/completions)", triggerLabel: "Chat Completions" },
  { id: "responses", label: "Responses (/responses)", triggerLabel: "Responses" },
  { id: "anthropic_messages", label: "Anthropic Messages (/v1/messages)", triggerLabel: "Anthropic Messages" },
];

export function wireApiLabel(value: ModelWireApi): string {
  return WIRE_API_OPTIONS.find((option) => option.id === value)?.triggerLabel ?? value;
}

export function WireApiSelect(props: {
  value: ModelWireApi;
  onChange: (value: ModelWireApi) => void;
  ariaLabel: string;
  disabled?: boolean;
}) {
  return <OptionSelect
    value={props.value}
    options={WIRE_API_OPTIONS}
    ariaLabel={props.ariaLabel}
    disabled={props.disabled}
    onChange={props.onChange}
  />;
}
