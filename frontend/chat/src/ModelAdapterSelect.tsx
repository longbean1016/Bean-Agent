import { OptionSelect } from "./OptionSelect";
import type { ModelAdapterId } from "./types";

export const MODEL_ADAPTER_OPTIONS: ReadonlyArray<{ id: ModelAdapterId; label: string }> = [
  { id: "generic_openai", label: "通用 OpenAI" },
  { id: "deepseek", label: "DeepSeek" },
  { id: "qwen_dashscope", label: "Qwen / DashScope" },
  { id: "openai_reasoning", label: "OpenAI Reasoning" },
];

export function ModelAdapterSelect(props: {
  value: ModelAdapterId;
  onChange: (value: ModelAdapterId) => void;
  ariaLabel: string;
  disabled?: boolean;
}) {
  return <OptionSelect
    value={props.value}
    options={MODEL_ADAPTER_OPTIONS}
    ariaLabel={props.ariaLabel}
    disabled={props.disabled}
    onChange={props.onChange}
  />;
}
