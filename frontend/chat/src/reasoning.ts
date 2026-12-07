export const REASONING_CHOICES = [
  "none", "enabled", "minimal", "low", "medium", "high", "xhigh", "max",
] as const;

// 空值表示由模型决定默认档位，不能在前端合成具体强度，避免改变 Provider 默认行为。
export function reasoningEffortLabel(value: string | null | undefined): string {
  switch (value) {
    case null:
    case undefined:
    case "":
      return "模型默认";
    case "none":
      return "关闭";
    case "enabled":
      return "开启";
    case "minimal":
      return "极低";
    case "low":
      return "低";
    case "medium":
      return "中";
    case "high":
      return "高";
    case "xhigh":
      return "极高";
    case "max":
      return "最高";
    default:
      return value;
  }
}

export interface ReasoningCapableModel {
  supports_reasoning?: boolean | null;
  reasoning_options: string[];
}

export function reasoningOptionsForModel(model: ReasoningCapableModel): string[] {
  // 后端只接受明确支持推理且出现在 reasoning_options 中的档位，前端不能从目录提示另造可选值。
  if (model.supports_reasoning !== true) return [];
  return [...new Set(model.reasoning_options)];
}
export function normalizeReasoningEffortForModel(
  model: ReasoningCapableModel,
  requested: string | null | undefined,
): string | null {
  const value = String(requested ?? "").trim();
  if (!value) return null;
  return reasoningOptionsForModel(model).includes(value) ? value : null;
}

export function reasoningStatusForModel(model: {
  supports_reasoning: boolean | null;
  capability_confidence?: string;
}): string {
  if (model.supports_reasoning === false) return "思考关闭";
  if (model.supports_reasoning == null) return "思考能力待验证";
  if (model.capability_confidence === "high") return "思考已验证";
  return "思考能力待验证";
}

export function updateReasoningOptions(
  current: string[],
  option: string,
  checked: boolean,
): string[] {
  let next = checked
    ? [...new Set([...current, option])]
    : current.filter((item) => item !== option);
  if (checked && option === "enabled") {
    next = next.filter((item) => !isExplicitEffort(item));
  } else if (checked && isExplicitEffort(option)) {
    next = next.filter((item) => item !== "enabled");
  }
  return REASONING_CHOICES.filter((item) => next.includes(item));
}

function isExplicitEffort(value: string): boolean {
  return !["none", "enabled"].includes(value);
}
