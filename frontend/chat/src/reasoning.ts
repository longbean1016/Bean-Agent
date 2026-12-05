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

export function reasoningOptionsForModel(model: {
  supports_reasoning?: boolean | null;
  reasoning_options: string[];
  user_overrides?: Record<string, unknown>;
  capabilities_json?: { reasoning?: { native?: string[] } };
}): string[] {
  if (model.supports_reasoning === false) return [];
  // 用户显式保存的模型档位优先于目录探测结果，避免设置页修改后仍显示旧 native 档位。
  const hasExplicitOptions = Object.prototype.hasOwnProperty.call(
    model.user_overrides ?? {},
    "reasoning_options",
  );
  if (hasExplicitOptions) return [...new Set(model.reasoning_options)];
  const native = model.capabilities_json?.reasoning?.native;
  return [...new Set(native?.length ? native : model.reasoning_options)];
}

export function normalizeReasoningEffortForModel(
  model: {
    supports_reasoning?: boolean | null;
    reasoning_options: string[];
    user_overrides?: Record<string, unknown>;
    capabilities_json?: { reasoning?: { native?: string[] } };
  },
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
