import { expect, it } from "vitest";

import {
  REASONING_CHOICES,
  normalizeReasoningEffortForModel,
  reasoningEffortLabel,
  reasoningOptionsForModel,
  updateReasoningOptions,
} from "./reasoning";

it("区分推理开关和明确强度", () => {
  expect(REASONING_CHOICES).toContain("enabled");
  expect(updateReasoningOptions(["none", "enabled"], "high", true)).toEqual(["none", "high"]);
  expect(updateReasoningOptions(["none", "high"], "enabled", true)).toEqual(["none", "enabled"]);
});

it("把内部思考档位转换为可读中文", () => {
  expect(reasoningEffortLabel(null)).toBe("模型默认");
  expect(reasoningEffortLabel("none")).toBe("关闭");
  expect(reasoningEffortLabel("enabled")).toBe("开启");
  expect(reasoningEffortLabel("minimal")).toBe("极低");
  expect(reasoningEffortLabel("low")).toBe("低");
  expect(reasoningEffortLabel("medium")).toBe("中");
  expect(reasoningEffortLabel("high")).toBe("高");
  expect(reasoningEffortLabel("xhigh")).toBe("极高");
  expect(reasoningEffortLabel("max")).toBe("最高");
  expect(reasoningEffortLabel("custom")).toBe("custom");
});

it("按模型显式能力归一化思考档位", () => {
  const model = {
    supports_reasoning: true,
    reasoning_options: ["none", "high"],
    user_overrides: { reasoning_options: ["none", "high"] },
    capabilities_json: { reasoning: { native: ["stale"] } },
  };
  expect(reasoningOptionsForModel(model)).toEqual(["none", "high"]);
  expect(normalizeReasoningEffortForModel(model, "high")).toBe("high");
  expect(normalizeReasoningEffortForModel(model, "max")).toBeNull();
expect(normalizeReasoningEffortForModel({ ...model, supports_reasoning: false }, "high")).toBeNull();
  expect(reasoningOptionsForModel({
    supports_reasoning: null,
    reasoning_options: ["high"],
  })).toEqual([]);
  const withStaleNative = {
    supports_reasoning: true,
    reasoning_options: [],
    capabilities_json: { reasoning: { native: ["stale"] } },
  };
  expect(reasoningOptionsForModel(withStaleNative)).toEqual([]);
});
