import type { ModelProfile } from "./types";

/**
 * 设置页、对话选择器和发送前校验共享同一可用性口径。
 * enabled 是模板或用户显式停用，available 是发现结果标记是否仍存在。
 */
export function isSelectableModel(
  model: Pick<ModelProfile, "available" | "enabled"> | null | undefined,
): boolean {
  return Boolean(model?.available && model.enabled !== false);
}
