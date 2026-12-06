import type { ModelAdapterId, ModelWireApi } from "./types";

export type ModelConnectionTemplate = {
  id: string;
  name: string;
  provider: string;
  baseUrl: string;
  defaultAdapter: ModelAdapterId;
  wireApi: ModelWireApi;
  description: string;
  builtinModels: ReadonlyArray<string>;
};

export const MODEL_CONNECTION_TEMPLATE_GROUPS: ReadonlyArray<{
  id: "common" | "custom";
  title: string;
  templates: ReadonlyArray<ModelConnectionTemplate>;
}> = [
  {
    id: "common",
    title: "内置模板",
    templates: [
      {
        id: "deepseek",
        name: "DeepSeek 官方",
        provider: "deepseek",
        baseUrl: "https://api.deepseek.com/v1",
        defaultAdapter: "deepseek",
        wireApi: "chat_completions",
        description: "DeepSeek 官方 Chat Completions 接入",
        builtinModels: [
          "deepseek-v4.1-flash",
          "deepseek-v4-flash",
          "deepseek-v4-pro",
          "deepseek-v4-flash-vision-exp",
        ],
      },
      {
        id: "qwen",
        name: "Qwen / DashScope",
        provider: "qwen",
        baseUrl: "https://dashscope.aliyuncs.com/compatible-mode/v1",
        defaultAdapter: "qwen_dashscope",
        wireApi: "chat_completions",
        description: "DashScope OpenAI-compatible 接入",
        builtinModels: [
          "qwen3.8-max",
          "qwen3.8-flash",
          "qwen3.7-plus",
          "qwen3.7-flash",
          "qwen3-vl-plus",
        ],
      },
      {
        id: "openai",
        name: "OpenAI",
        provider: "openai",
        baseUrl: "https://api.openai.com/v1",
        defaultAdapter: "openai_reasoning",
        wireApi: "chat_completions",
        description: "OpenAI Chat Completions 接入",
        builtinModels: [
          "gpt-6-luna",
          "gpt-5.6-luna",
          "gpt-5.6",
          "gpt-5.4",
          "gpt-5.3-codex",
        ],
      },
      {
        id: "anthropic",
        name: "Anthropic Messages",
        provider: "anthropic",
        baseUrl: "https://api.anthropic.com",
        defaultAdapter: "generic_openai",
        wireApi: "anthropic_messages",
        description: "Anthropic Messages 原生协议接入",
        builtinModels: [
          "claude-opus-5-5",
          "claude-sonnet-5-5",
          "claude-haiku-5-5",
          "claude-opus-5",
          "claude-sonnet-5",
        ],
      },
      {
        id: "kimi",
        name: "Kimi / Moonshot",
        provider: "moonshot",
        baseUrl: "https://api.moonshot.cn/anthropic",
        defaultAdapter: "generic_openai",
        wireApi: "anthropic_messages",
        description: "Kimi Messages 原生协议接入",
        builtinModels: [
          "kimi-k3.1-pro",
          "kimi-k3.1-pro-highspeed",
          "kimi-k3",
          "kimi-k2.7-code",
          "kimi-k2.6",
        ],
      },
      {
        id: "zai",
        name: "Z.ai",
        provider: "zai",
        baseUrl: "https://api.z.ai/api/paas/v4",
        defaultAdapter: "generic_openai",
        wireApi: "chat_completions",
        description: "GLM 系列 Chat Completions 接入",
        builtinModels: [
          "GLM-5.3",
          "GLM-5.3-Flash",
          "GLM-5V-Turbo",
          "GLM-5.1",
          "GLM-4.7",
          "GLM-4.6",
        ],
      },
      {
        id: "bigmodel",
        name: "BigModel",
        provider: "bigmodel",
        baseUrl: "https://open.bigmodel.cn/api/anthropic",
        defaultAdapter: "generic_openai",
        wireApi: "anthropic_messages",
        description: "智谱 BigModel Messages 接入",
        builtinModels: [
          "GLM-5.3",
          "GLM-5.3-Flash",
          "GLM-5V-Turbo",
          "GLM-5.1",
          "GLM-4.7",
        ],
      },
      {
        id: "minimax",
        name: "MiniMax",
        provider: "minimax",
        baseUrl: "https://api.minimaxi.com/anthropic",
        defaultAdapter: "generic_openai",
        wireApi: "anthropic_messages",
        description: "MiniMax Messages 原生协议接入",
        builtinModels: [
          "MiniMax-M3.1-Flash",
          "MiniMax-M3",
          "MiniMax-M2.7",
          "MiniMax-M2.7-highspeed",
          "MiniMax-M2.5",
        ],
      },
      {
        id: "xai",
        name: "xAI",
        provider: "xai",
        baseUrl: "https://api.x.ai/v1",
        defaultAdapter: "generic_openai",
        wireApi: "responses",
        description: "Grok Responses API 接入",
        builtinModels: ["grok-build-0.1", "grok-4.7", "grok-4.6", "grok-4.3"],
      },
      {
        id: "openrouter",
        name: "OpenRouter",
        provider: "openrouter",
        baseUrl: "https://openrouter.ai/api",
        defaultAdapter: "generic_openai",
        wireApi: "anthropic_messages",
        description: "多模型路由 Messages 接入",
        builtinModels: [
          "anthropic/claude-opus-5.5",
          "openai/gpt-6-luna",
          "deepseek/deepseek-v4.1-flash",
          "qwen/qwen3.8-max",
          "moonshotai/kimi-k3.1-pro",
          "z-ai/glm-5.3",
          "minimax/minimax-m3.1-flash",
          "x-ai/grok-4.7",
        ],
      },
      {
        id: "openai-responses",
        name: "OpenAI Responses",
        provider: "openai",
        baseUrl: "https://api.openai.com/v1",
        defaultAdapter: "openai_reasoning",
        wireApi: "responses",
        description: "OpenAI Responses API 接入",
        builtinModels: ["gpt-6-luna", "gpt-5.6-luna", "gpt-5.6", "gpt-5.4", "gpt-5.3-codex"],
      },
    ],
  },
  {
    id: "custom",
    title: "自定义连接",
    templates: [],
  },
];
