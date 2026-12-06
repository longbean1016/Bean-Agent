import type { ModelAdapterId, ModelWireApi } from "./types";

export type ModelConnectionTemplate = {
  id: string;
  name: string;
  provider: string;
  baseUrl: string;
  defaultAdapter: ModelAdapterId;
  wireApi: ModelWireApi;
  description: string;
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
        description: "DeepSeek Chat Completions 兼容接入",
      },
      {
        id: "qwen",
        name: "Qwen / DashScope",
        provider: "qwen",
        baseUrl: "https://dashscope.aliyuncs.com/compatible-mode/v1",
        defaultAdapter: "qwen_dashscope",
        wireApi: "chat_completions",
        description: "DashScope OpenAI-compatible 接入",
      },
      {
        id: "openai",
        name: "OpenAI",
        provider: "openai",
        baseUrl: "https://api.openai.com/v1",
        defaultAdapter: "generic_openai",
        wireApi: "chat_completions",
        description: "OpenAI Chat Completions 接入",
      },
      {
        id: "openai-responses",
        name: "OpenAI Responses",
        provider: "openai",
        baseUrl: "https://api.openai.com/v1",
        defaultAdapter: "generic_openai",
        wireApi: "responses",
        description: "OpenAI Responses API 接入",
      },
      {
        id: "anthropic",
        name: "Anthropic Messages",
        provider: "anthropic",
        baseUrl: "https://api.anthropic.com",
        defaultAdapter: "generic_openai",
        wireApi: "anthropic_messages",
        description: "Anthropic Messages 原生协议接入",
      },
    ],
  },
  {
    id: "custom",
    title: "自定义连接",
    templates: [],
  },
];
