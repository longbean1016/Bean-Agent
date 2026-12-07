import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { ModelSettingsPage } from "./ModelSettingsPage";
import type { ModelSettingsPayload, ProviderTemplate } from "./types";

const providerTemplates: ProviderTemplate[] = [
  {
    template_id: "deepseek",
    name: "DeepSeek",
    provider: "deepseek",
    base_url: "https://api.deepseek.com/v1",
    default_adapter: "deepseek",
    wire_api: "chat_completions",
    description: "DeepSeek 官方 Chat Completions 接入",
    models: [
      { model_id: "deepseek-flash", display_name: "DeepSeek Flash", aliases: [], enabled: true },
      { model_id: "deepseek-v4-pro", display_name: "DeepSeek V4 Pro", aliases: [], enabled: true },
    ],
  },
  {
    template_id: "qwen",
    name: "Qwen / DashScope",
    provider: "qwen",
    base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1",
    default_adapter: "qwen_dashscope",
    wire_api: "chat_completions",
    description: "DashScope OpenAI-compatible 接入",
    models: [],
  },
  {
    template_id: "openai",
    name: "OpenAI Responses",
    provider: "openai",
    base_url: "https://api.openai.com/v1",
    default_adapter: "generic_openai",
    wire_api: "responses",
    description: "OpenAI Responses API 接入",
    models: [],
  },
  {
    template_id: "openrouter",
    name: "OpenRouter",
    provider: "openrouter",
    base_url: "https://openrouter.ai/api",
    default_adapter: "generic_openai",
    wire_api: "chat_completions",
    description: "多模型路由接入",
    models: [],
  },
  {
    template_id: "anthropic",
    name: "Anthropic Messages",
    provider: "anthropic",
    base_url: "https://api.anthropic.com",
    default_adapter: "generic_openai",
    wire_api: "anthropic_messages",
    description: "Anthropic Messages 原生协议接入",
    models: [],
  },
];

const settings: ModelSettingsPayload = {
  provider_config: { schema_version: 1, revision: 7, request_profiles: [], templates: providerTemplates },
  routing_required: true,
  default_route: { connection_id: "company", model_id: "model-a" },
  catalog: {},
  connections: [{
    id: "company",
    name: "公司 API",
    provider: "",
    base_url: "https://example.com/v1",
    has_api_key: true,
    api_key_preview: "sk-t...5678",
    enabled: true,
    default_adapter: "generic_openai",
    revision: 1,
    created_at: "",
    updated_at: "",
    models: [{
      connection_id: "company",
      model_id: "model-a",
      display_name: "Model A",
      context_window: 128000,
      max_output_tokens: 8192,
      supports_tools: true,
      supports_vision: false,
      supports_reasoning: false,
      reasoning_options: [],
      adapter: "generic_openai",
      metadata_source: "models.dev:test",
      metadata_updated_at: null,
      user_overrides: {},
      available: true,
      revision: 1,
      discovered_at: "",
    }],
  }],
};

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("模型列表只在模型支持视觉时显示视觉能力徽标", () => {
  const visionSettings: ModelSettingsPayload = {
    ...settings,
    connections: [{
      ...settings.connections[0],
      models: [
        { ...settings.connections[0].models[0], model_id: "vision", display_name: "Vision", supports_vision: true },
        { ...settings.connections[0].models[0], model_id: "text", display_name: "Text", supports_vision: false },
        { ...settings.connections[0].models[0], model_id: "unknown", display_name: "Unknown", supports_vision: null },
      ],
    }],
  };
  render(<ModelSettingsPage
    settings={visionSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => visionSettings)}
    onDefaultRoute={vi.fn()}
  />);

  const badges = screen.getAllByText("视觉", { selector: '[data-model-capability="vision"]' });
  expect(badges).toHaveLength(1);
  expect(badges[0]).toBeVisible();
  expect(badges[0]).toHaveAccessibleName("支持视觉输入");
});

it("明确显示密钥状态并反馈模型列表和所选模型测试结果", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/api-key")) return {
      ok: true,
      json: async () => ({ api_key: "sk-company-complete-key" }),
    } as Response;
    if (url.endsWith("/models/model-a/test")) return {
      ok: true,
      json: async () => ({
        ok: true,
        connection_id: "company",
        connection_name: "公司 API",
        model_id: "model-a",
        model_display_name: "Model A",
        adapter: "generic_openai",
        duration_ms: 36,
      }),
    } as Response;
    return {
      ok: true,
      json: async () => ({
        ok: true,
        connection_id: "company",
        connection_name: "公司 API",
        model_count: 3,
      }),
    } as Response;
  }));

  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  expect(await screen.findByText("已配置", { selector: ".api-key-state" })).toBeVisible();
  expect(screen.getByRole("heading", { name: "模型设置" })).toBeVisible();
  expect(screen.queryByRole("dialog", { name: "模型连接" })).not.toBeInTheDocument();
  expect(screen.getByText("sk-t...5678")).toBeVisible();
  expect(screen.getByText("仅显示掩码")).toBeVisible();
  expect(screen.getByRole("button", { name: "显示完整 API Key" })).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "显示完整 API Key" }));
  expect(await screen.findByText("sk-company-complete-key")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "隐藏完整 API Key" }));
  expect(screen.queryByText("sk-company-complete-key")).not.toBeInTheDocument();
  expect(screen.getByText("上下文 128K")).toBeVisible();

  expect(screen.getByRole("button", { name: "获取模型" })).toBeVisible();
  expect(screen.queryByRole("button", { name: "测试模型列表" })).not.toBeInTheDocument();

  fireEvent.click(screen.getByRole("button", { name: "测试所选模型" }));
  await waitFor(() => expect(screen.getByText(/公司 API \/ Model A.*调用成功/)).toBeVisible());
});

it("连接启停开关立即持久化并保留服务端状态", async () => {
  let savedBody: Record<string, unknown> | undefined;
  const disabledSettings: ModelSettingsPayload = {
    ...settings,
    connections: [{ ...settings.connections[0], enabled: false }],
  };
  const refresh = vi.fn(async () => disabledSettings);
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input).endsWith("/connections/company") && init?.method === "PUT") {
      savedBody = JSON.parse(String(init.body));
      return { ok: true, json: async () => disabledSettings.connections[0] } as Response;
    }
    return { ok: true, json: async () => ({}) } as Response;
  }));
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={refresh}
    onDefaultRoute={vi.fn()}
  />);

  const enabled = screen.getByRole("switch", { name: "启用连接" });
  expect(enabled).toBeChecked();
  expect(enabled.closest(".connection-editor-header")).not.toBeNull();
  fireEvent.click(enabled);

  await waitFor(() => expect(savedBody).toEqual({ enabled: false }));
  await waitFor(() => expect(screen.getByRole("switch", { name: "启用连接" })).not.toBeChecked());
  expect(refresh).toHaveBeenCalled();
});

it("连接启停已保存但刷新失败时不回滚服务端结果", async () => {
  const disabledConnection = { ...settings.connections[0], enabled: false };
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: true,
    json: async () => disabledConnection,
  }) as Response));
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => { throw new Error("刷新失败"); })}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("switch", { name: "启用连接" }));

  await waitFor(() => expect(screen.getByRole("switch", { name: "启用连接" })).not.toBeChecked());
  expect(await screen.findByText("刷新失败")).toBeVisible();
});

it("连接启停持久化失败时回滚开关", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: false,
    status: 500,
    json: async () => ({ detail: "保存失败" }),
  }) as Response));
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("switch", { name: "启用连接" }));

  await waitFor(() => expect(screen.getByRole("switch", { name: "启用连接" })).toBeChecked());
  expect(await screen.findByText("保存失败")).toBeVisible();
});

it("模型能力编辑器不再暴露适配器选择", async () => {
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(await screen.findByRole("button", { name: /Model Amodel-a/ }));
  expect(screen.queryByText("模型适配器")).not.toBeInTheDocument();
  expect(screen.getByText("连接 Wire API")).toBeVisible();
});

it("Embedding 入口默认跟随主模型，独立模式隐藏手动适配器并支持能力测试", async () => {
  const capabilitySettings: ModelSettingsPayload = {
    ...settings,
    capability_routes: {
      primary: { capability: "primary", route: settings.default_route, mode: "primary", follows_primary: false },
      embedding: { capability: "embedding", route: settings.default_route, mode: "follow", follows_primary: true },
      vision: { capability: "vision", route: settings.default_route, mode: "follow", follows_primary: true },
    },
  };
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/capabilities/embedding") && init?.method === "PUT") {
      return { ok: true, json: async () => ({ capability: "embedding", mode: "independent", follows_primary: false, route: { connection_id: "company", model_id: "model-a" } }) } as Response;
    }
    if (url.endsWith("/capabilities/embedding/test")) {
      return { ok: true, json: async () => ({ ok: true, capability: "embedding", dimensions: 1024, duration_ms: 18 }) } as Response;
    }
    return { ok: true, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  render(<ModelSettingsPage
    settings={capabilitySettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => ({ ...capabilitySettings, capability_routes: {
      ...capabilitySettings.capability_routes,
      embedding: { capability: "embedding", mode: "independent", follows_primary: false, route: { connection_id: "company", model_id: "model-a" } },
    } }))}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("button", { name: /Embedding 模型/ }));
  expect(screen.getByRole("radio", { name: "跟随主模型" })).toBeChecked();
  expect(screen.queryByText("默认适配器")).not.toBeInTheDocument();
  expect(screen.getByText("使用 /embeddings 验证向量维度，适配器由系统自动选择")).toBeVisible();

  fireEvent.click(screen.getByRole("radio", { name: "独立连接" }));
  expect(screen.getByText("独立模式复用连接列表中的连接；需要不同 URL 或密钥时，请先在左侧新增连接。")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "设为当前" }));
  await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
    "/api/settings/capabilities/embedding",
    expect.objectContaining({ method: "PUT" }),
  ));
  fireEvent.click(screen.getByRole("button", { name: "测试所选模型" }));
  await waitFor(() => expect(screen.getByText(/Embedding 调用成功.*1024/)).toBeVisible());
});

it("独立能力尚未选择路由时不展示主模型为当前模型", () => {
  const independentSettings: ModelSettingsPayload = {
    ...settings,
    capability_routes: {
      embedding: {
        capability: "embedding",
        mode: "independent",
        follows_primary: false,
        route: null,
        override_route: null,
      },
    },
  };
  render(<ModelSettingsPage
    settings={independentSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => independentSettings)}
    onDefaultRoute={vi.fn()}
  />);

  expect(screen.getByRole("button", { name: /Embedding 模型当前：未选择模型独立/ })).toBeVisible();
});

it("切换能力标签后保留独立连接草稿，不回落主模型", () => {
  const followSettings: ModelSettingsPayload = {
    ...settings,
    capability_routes: {
      embedding: {
        capability: "embedding",
        mode: "follow",
        follows_primary: true,
        route: settings.default_route,
      },
    },
  };
  render(<ModelSettingsPage
    settings={followSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => followSettings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("button", { name: /Embedding 模型/ }));
  fireEvent.click(screen.getByRole("radio", { name: "独立连接" }));
  fireEvent.click(screen.getByRole("button", { name: /主模型/ }));
  fireEvent.click(screen.getByRole("button", { name: /Embedding 模型/ }));

  expect(screen.getByRole("button", { name: /Embedding 模型当前：未选择模型独立/ })).toBeVisible();
  expect(screen.getByRole("button", { name: "设为当前" })).toBeVisible();
});

it("独立模式保存主连接草稿时新增连接，不更新主连接", async () => {
  const capabilitySettings: ModelSettingsPayload = {
    ...settings,
    capability_routes: {
      embedding: { capability: "embedding", mode: "follow", follows_primary: true, route: settings.default_route },
    },
  };
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/settings/connections" && init?.method === "POST") {
      return { ok: true, json: async () => ({ ...settings.connections[0], id: "embedding-copy", name: "Embedding 独立连接" }) } as Response;
    }
    return { ok: true, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);
  render(<ModelSettingsPage
    settings={capabilitySettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => capabilitySettings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("button", { name: /Embedding 模型/ }));
  fireEvent.click(screen.getByRole("radio", { name: "独立连接" }));
  fireEvent.change(screen.getByPlaceholderText("例如：DeepSeek 官方"), { target: { value: "Embedding 独立连接" } });
  fireEvent.click(screen.getByRole("button", { name: "保存连接" }));

  await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
    "/api/settings/connections",
    expect.objectContaining({ method: "POST" }),
  ));
  expect(fetchMock).not.toHaveBeenCalledWith(
    "/api/settings/connections/company",
    expect.objectContaining({ method: "PUT" }),
  );
  expect(await screen.findByText("新增连接成功")).toBeVisible();
});

it("即使后端返回未掩码预览，前端也只展示首尾片段", async () => {
  const unsafeSettings: ModelSettingsPayload = {
    ...settings,
    connections: settings.connections.map((connection) => ({ ...connection, api_key_preview: "sk-live-secret-value" })),
  };
  render(<ModelSettingsPage settings={unsafeSettings} onBack={vi.fn()} onRefresh={vi.fn(async () => unsafeSettings)} onDefaultRoute={vi.fn()} />);
  expect(screen.getByText("sk-…alue")).toBeVisible();
  expect(screen.queryByText("sk-live-secret-value")).not.toBeInTheDocument();
});

it("新增连接保持独立草稿，不会切回并覆盖已有连接", async () => {
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("button", { name: "新增连接" }));
  fireEvent.click(screen.getByRole("button", { name: /^自定义连接/ }));

  const nameInput = screen.getByPlaceholderText("例如：DeepSeek 官方");
  expect(nameInput).toHaveValue("");
  expect(screen.queryByRole("button", { name: "删除" })).not.toBeInTheDocument();
  fireEvent.change(nameInput, { target: { value: "新连接" } });
  await waitFor(() => expect(nameInput).toHaveValue("新连接"));
});

it("按名称或 ID 搜索当前连接已获取的模型", async () => {
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  const search = await screen.findByRole("searchbox", { name: "搜索当前连接的模型" });
  expect(screen.getByText("1/1")).toBeVisible();
  fireEvent.change(search, { target: { value: "model-a" } });
  expect(screen.getByRole("button", { name: /Model Amodel-a/ })).toBeVisible();
  fireEvent.change(search, { target: { value: "不存在" } });
  expect(screen.queryByRole("button", { name: /Model Amodel-a/ })).not.toBeInTheDocument();
  expect(screen.getByText("没有匹配的模型。")).toBeVisible();
});

it("设置页能力入口显示当前模型，当前模型在列表中置顶", async () => {
  const modelB = {
    ...settings.connections[0].models[0],
    model_id: "model-b",
    display_name: "Model B",
  };
  const orderedSettings: ModelSettingsPayload = {
    ...settings,
    default_route: { connection_id: "company", model_id: "model-b" },
    connections: [{ ...settings.connections[0], models: [settings.connections[0].models[0], modelB] }],
  };
  render(<ModelSettingsPage
    settings={orderedSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => orderedSettings)}
    onDefaultRoute={vi.fn()}
  />);

  expect(screen.getByRole("button", { name: /主模型当前：Model B/ })).toBeVisible();
  expect(screen.getByRole("button", { name: /Embedding 模型.*跟随主模型.*Model B/ })).toBeVisible();
  expect(screen.queryByRole("button", { name: /视觉模型/ })).not.toBeInTheDocument();
  const rows = screen.getAllByRole("button", { name: /Model [AB]model-/ });
  expect(rows[0]).toHaveAccessibleName("Model Bmodel-b");
});

it("删除连接前展示影响范围并要求确认", async () => {
  const fetchMock = vi.fn(async () => ({ ok: true, json: async () => ({}) }) as Response);
  vi.stubGlobal("fetch", fetchMock);
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => ({ ...settings, connections: [] }))}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(await screen.findByRole("button", { name: "删除" }));
  expect(screen.getByRole("dialog", { name: "删除连接“公司 API”？" })).toBeVisible();
  expect(screen.getByText(/已获取的模型和数据库中的 API Key/)).toBeVisible();
  expect(fetchMock).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "取消" }));
  expect(screen.queryByRole("dialog", { name: "删除连接“公司 API”？" })).not.toBeInTheDocument();

  fireEvent.click(screen.getByRole("button", { name: "删除" }));
  fireEvent.click(screen.getByRole("button", { name: "确认删除" }));
  await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
    "/api/settings/connections/company",
    expect.objectContaining({ method: "DELETE" }),
  ));
});

it("设置默认模型后通知上层同步当前会话路由", async () => {
  const route = { connection_id: "company", model_id: "model-a" };
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: true,
    json: async () => ({ route }),
  }) as Response));
  const onDefaultRoute = vi.fn();
  render(<ModelSettingsPage
    settings={{ ...settings, default_route: null }}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => ({ ...settings, default_route: route }))}
    onDefaultRoute={onDefaultRoute}
  />);

  fireEvent.click(await screen.findByRole("button", { name: "设为默认" }));
  await waitFor(() => expect(onDefaultRoute).toHaveBeenCalledWith(route));
});

it("设为默认后选中对应模型，直到用户手动选择其他模型", async () => {
  const modelB = {
    ...settings.connections[0].models[0],
    model_id: "model-b",
    display_name: "Model B",
  };
  const routeB = { connection_id: "company", model_id: "model-b" };
  const settingsWithTwoModels: ModelSettingsPayload = {
    ...settings,
    connections: [{
      ...settings.connections[0],
      models: [...settings.connections[0].models, modelB],
    }],
  };
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: true,
    json: async () => ({ route: routeB }),
  }) as Response));
  render(<ModelSettingsPage
    settings={settingsWithTwoModels}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => ({ ...settingsWithTwoModels, default_route: routeB }))}
    onDefaultRoute={vi.fn()}
  />);

  const modelARow = (await screen.findByRole("button", { name: /Model Amodel-a/ })).closest<HTMLElement>(".model-profile-row")!;
  const modelBRow = screen.getByRole("button", { name: /Model Bmodel-b/ }).closest<HTMLElement>(".model-profile-row")!;
  expect(modelARow).toHaveClass("selected");
  fireEvent.click(within(modelBRow).getByRole("button", { name: "设为默认" }));
  await waitFor(() => expect(modelBRow).toHaveClass("selected"));

  fireEvent.click(within(modelARow).getByRole("button", { name: /Model Amodel-a/ }));
  expect(modelARow).toHaveClass("selected");
  expect(modelBRow).not.toHaveClass("selected");
});

it("模型行启停开关立即持久化并在刷新后保留", async () => {
  let savedBody: Record<string, unknown> | undefined;
  const disabledModel = { ...settings.connections[0].models[0], enabled: false };
  const disabledSettings: ModelSettingsPayload = {
    ...settings,
    connections: [{ ...settings.connections[0], models: [disabledModel] }],
  };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input).endsWith("/models/model-a") && init?.method === "PATCH") {
      savedBody = JSON.parse(String(init.body));
      return { ok: true, json: async () => disabledModel } as Response;
    }
    return { ok: true, json: async () => ({}) } as Response;
  }));
  const view = render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => disabledSettings)}
    onDefaultRoute={vi.fn()}
  />);

  const row = (await screen.findByRole("button", { name: /Model Amodel-a/ })).closest<HTMLElement>(".model-profile-row")!;
  const toggle = within(row).getByRole("switch", { name: "停用模型 Model A" });
  expect(toggle).toBeChecked();
  fireEvent.click(toggle);

  await waitFor(() => expect(savedBody).toEqual({ enabled: false }));
  view.rerender(<ModelSettingsPage
    settings={disabledSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => disabledSettings)}
    onDefaultRoute={vi.fn()}
  />);
  const refreshedRow = screen.getByRole("button", { name: /Model Amodel-a/ }).closest<HTMLElement>(".model-profile-row")!;
  expect(within(refreshedRow).getByRole("switch", { name: "启用模型 Model A" })).not.toBeChecked();
  expect(within(refreshedRow).getByText("已停用")).toBeVisible();

  view.rerender(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);
  expect(screen.getByRole("switch", { name: "停用模型 Model A" })).toBeChecked();
});

it("模型启停已保存但刷新失败时保留服务端结果", async () => {
  const disabledModel = { ...settings.connections[0].models[0], enabled: false };
  const disabledSettings: ModelSettingsPayload = {
    ...settings,
    connections: [{ ...settings.connections[0], models: [disabledModel] }],
  };
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: true,
    json: async () => disabledModel,
  }) as Response));
  const view = render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => { throw new Error("刷新失败"); })}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("switch", { name: "停用模型 Model A" }));

  await waitFor(() => expect(screen.getByRole("switch", { name: "启用模型 Model A" })).not.toBeChecked());
  expect(await screen.findByText("刷新失败")).toBeVisible();

  // 模型从服务端列表消失时也必须清理旧覆盖；再次出现后应读取新服务端状态。
  const removedModelSettings: ModelSettingsPayload = {
    ...settings,
    connections: [{ ...settings.connections[0], models: [] }],
  };
  view.rerender(<ModelSettingsPage
    settings={removedModelSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => removedModelSettings)}
    onDefaultRoute={vi.fn()}
  />);
  view.rerender(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);
  expect(screen.getByRole("switch", { name: "停用模型 Model A" })).toBeChecked();
});

it("模型启停持久化失败时回滚开关", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: false,
    status: 500,
    json: async () => ({ detail: "模型保存失败" }),
  }) as Response));
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("switch", { name: "停用模型 Model A" }));

  await waitFor(() => expect(screen.getByRole("switch", { name: "停用模型 Model A" })).toBeChecked());
  expect(await screen.findByText("模型保存失败")).toBeVisible();
});

it("停用连接说明原因并禁止设为默认", async () => {
  const disabledSettings: ModelSettingsPayload = {
    ...settings,
    connections: settings.connections.map((connection) => ({
      ...connection,
      enabled: false,
    })),
  };
  render(<ModelSettingsPage
    settings={disabledSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => disabledSettings)}
    onDefaultRoute={vi.fn()}
  />);

  expect(await screen.findByText(/连接已停用.*启用并保存后/)).toBeVisible();
  expect(screen.getByRole("button", { name: "默认" })).toBeDisabled();
});

it("模型列表保留不可用模型并阻止设为默认", () => {
  const unavailableSettings: ModelSettingsPayload = {
    ...settings,
    connections: [{
      ...settings.connections[0],
      models: [
        settings.connections[0].models[0],
        {
          ...settings.connections[0].models[0],
          model_id: "model-retired",
          display_name: "Retired Model",
          available: false,
        },
      ],
    }],
  };
  render(<ModelSettingsPage
    settings={unavailableSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => unavailableSettings)}
    onDefaultRoute={vi.fn()}
  />);

  const retiredRow = screen.getByRole("button", { name: /Retired Modelmodel-retired/ }).closest(".model-profile-row");
  expect(retiredRow).not.toBeNull();
  expect(within(retiredRow as HTMLElement).getByText("不可用")).toBeVisible();
  expect(within(retiredRow as HTMLElement).getByRole("button", { name: "设为默认" })).toBeDisabled();
  expect(screen.getByText("2/2")).toBeVisible();
  expect(screen.getByRole("button", { name: /公司 API当前主模型路由 · 1 可用 · 2 已配置/ })).toBeVisible();
});

it("允许手动覆盖推理能力并保存统一选项", async () => {
  let savedRequest: RequestInit | undefined;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input).endsWith("/models/model-a")) savedRequest = init;
    return { ok: true, json: async () => ({}) } as Response;
  });
  vi.stubGlobal("fetch", fetchMock);

  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("button", { name: /Model Amodel-a/ }));
  expect(screen.getByRole("dialog", { name: "Model A 模型能力" })).toBeVisible();
  fireEvent.click(screen.getByRole("checkbox", { name: "支持推理" }));
  expect(screen.getByRole("checkbox", { name: "none" })).toBeChecked();
  expect(screen.getByRole("checkbox", { name: "enabled" })).toBeChecked();
  fireEvent.click(screen.getByRole("checkbox", { name: "high" }));
  expect(screen.getByRole("checkbox", { name: "enabled" })).not.toBeChecked();
  fireEvent.click(screen.getByRole("button", { name: "保存能力" }));

  await waitFor(() => {
    expect(savedRequest).toBeDefined();
    expect(JSON.parse(String(savedRequest?.body))).toMatchObject({
      supports_reasoning: true,
      reasoning_options: ["none", "high"],
    });
  });
});
it("模型测试使用统一的推理档位来源", async () => {
  let requestBody: Record<string, unknown> | undefined;
  const reasoningSettings: ModelSettingsPayload = {
    ...settings,
    connections: [{
      ...settings.connections[0],
      models: [{
        ...settings.connections[0].models[0],
        supports_reasoning: true,
        reasoning_options: ["none", "high"],
        capabilities_json: { reasoning: { native: ["stale"] } },
      }],
    }],
  };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input).endsWith("/models/model-a/test")) {
      requestBody = JSON.parse(String(init?.body));
      return {
        ok: true,
        json: async () => ({
          ok: true,
          connection_id: "company",
          connection_name: "公司 API",
          model_id: "model-a",
          model_display_name: "Model A",
          adapter: "generic_openai",
          duration_ms: 20,
        }),
      } as Response;
    }
    return { ok: true, json: async () => ({}) } as Response;
  }));
  render(<ModelSettingsPage
    settings={reasoningSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => reasoningSettings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(await screen.findByRole("button", { name: "测试所选模型" }));
  await waitFor(() => expect(requestBody?.reasoning_effort).toBe("high"));
});
it("配置连接级 Wire API 并在保存时提交", async () => {
  let savedBody: Record<string, unknown> | undefined;
  vi.stubGlobal("fetch", vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
    savedBody = JSON.parse(String(init?.body));
    return {
      ok: true,
      json: async () => ({ ...settings.connections[0], wire_api: "responses" }),
    } as Response;
  }));
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(await screen.findByRole("button", { name: "默认 Wire API：Chat Completions" }));
  fireEvent.click(screen.getByRole("option", { name: "Responses (/responses)" }));
  fireEvent.click(screen.getByRole("button", { name: "保存连接" }));
  await waitFor(() => expect(savedBody?.wire_api).toBe("responses"));
});


it("模型搜索区域包含图标、输入框和结果计数", async () => {
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  const search = await screen.findByRole("searchbox", { name: "搜索当前连接的模型" });
  const row = search.closest(".model-search-row");
  expect(row).not.toBeNull();
  expect(row?.querySelector("svg")).not.toBeNull();
  expect(within(row as HTMLElement).getByText("1/1")).toBeVisible();
});

it("模型能力编辑器保存完整能力配置", async () => {
  let savedBody: Record<string, unknown> | undefined;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input).endsWith("/models/model-a")) {
      savedBody = JSON.parse(String(init?.body));
    }
    return { ok: true, json: async () => ({}) } as Response;
  }));
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("button", { name: /Model Amodel-a/ }));
  fireEvent.change(screen.getByRole("textbox", { name: "显示名称" }), {
    target: { value: "Model A Pro" },
  });
  fireEvent.change(screen.getByRole("spinbutton", { name: "上下文窗口" }), {
    target: { value: "64000" },
  });
  fireEvent.change(screen.getByRole("spinbutton", { name: "最大输出 token" }), {
    target: { value: "8000" },
  });
  expect(screen.getByText("已声明不支持")).toBeVisible();
  fireEvent.click(screen.getByRole("checkbox", { name: /支持视觉/ }));
  fireEvent.click(screen.getByRole("checkbox", { name: "覆盖连接 Wire API" }));
  fireEvent.click(screen.getByRole("button", { name: "模型 Wire API：Chat Completions" }));
  fireEvent.click(screen.getByRole("option", { name: "Responses (/responses)" }));
  fireEvent.change(screen.getByRole("textbox", { name: "高级能力 JSON" }), {
    target: { value: JSON.stringify({ prompt_cache: { key_policy: "session" } }) },
  });
  fireEvent.click(screen.getByRole("button", { name: "保存能力" }));

  await waitFor(() => {
    expect(savedBody).toMatchObject({
      display_name: "Model A Pro",
      context_window: 64000,
      max_output_tokens: 8000,
      supports_tools: true,
      supports_vision: true,
      protocol: "responses",
      capabilities_json: { prompt_cache: { key_policy: "session" } },
    });
  });
});

it("模型能力编辑器拒绝无效高级能力结构", async () => {
  const fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("button", { name: /Model Amodel-a/ }));
  fireEvent.change(screen.getByRole("textbox", { name: "高级能力 JSON" }), {
    target: { value: JSON.stringify({ reasoning: "bad" }) },
  });
  fireEvent.click(screen.getByRole("button", { name: "保存能力" }));

  expect(await screen.findByRole("alert")).toBeVisible();
  expect(fetchMock).not.toHaveBeenCalled();
});

it("关闭模型协议覆盖时恢复连接默认协议", async () => {
  let savedBody: Record<string, unknown> | undefined;
  const overriddenSettings: ModelSettingsPayload = {
    ...settings,
    connections: [{
      ...settings.connections[0],
      models: [{
        ...settings.connections[0].models[0],
        protocol: "responses",
        user_overrides: { protocol: "responses" },
      }],
    }],
  };
  vi.stubGlobal("fetch", vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
    savedBody = JSON.parse(String(init?.body));
    return { ok: true, json: async () => ({}) } as Response;
  }));
  render(<ModelSettingsPage
    settings={overriddenSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => overriddenSettings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("button", { name: /Model Amodel-a/ }));
  fireEvent.click(screen.getByRole("checkbox", { name: "覆盖连接 Wire API" }));
  fireEvent.click(screen.getByRole("button", { name: "保存能力" }));

  await waitFor(() => expect(savedBody).toMatchObject({ inherit_protocol: true }));
  expect(savedBody).not.toHaveProperty("protocol");
});


it("模型能力保存失败时保留编辑草稿", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: false,
    status: 400,
    json: async () => ({ detail: "保存失败，请检查模型能力" }),
  }) as Response));
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("button", { name: /Model Amodel-a/ }));
  fireEvent.change(screen.getByRole("textbox", { name: "显示名称" }), {
    target: { value: "未保存的草稿" },
  });
  fireEvent.click(screen.getByRole("button", { name: "保存能力" }));

  expect(await screen.findByRole("alert")).toHaveTextContent("保存失败，请检查模型能力");
  expect(screen.getByRole("textbox", { name: "显示名称" })).toHaveValue("未保存的草稿");
  expect(screen.getByRole("dialog", { name: "Model A 模型能力" })).toBeVisible();
});

it("模型能力编辑器拒绝无效缓存协议结构", async () => {
  const fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("button", { name: /Model Amodel-a/ }));
  fireEvent.change(screen.getByRole("textbox", { name: "高级能力 JSON" }), {
    target: { value: JSON.stringify({ prompt_cache: { protocols: "bad" } }) },
  });
  fireEvent.click(screen.getByRole("button", { name: "保存能力" }));

  expect(await screen.findByRole("alert")).toHaveTextContent("prompt_cache.protocols");
  expect(fetchMock).not.toHaveBeenCalled();
});

it("模型能力编辑器可保存显式启停覆盖", async () => {
  let savedBody: Record<string, unknown> | undefined;
  vi.stubGlobal("fetch", vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
    savedBody = JSON.parse(String(init?.body));
    return { ok: true, json: async () => ({}) } as Response;
  }));
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(await screen.findByRole("button", { name: /Model Amodel-a/ }));
  const enabled = screen.getByRole("checkbox", { name: "在模型选择器中启用" });
  expect(enabled).toBeChecked();
  fireEvent.click(enabled);
  fireEvent.click(screen.getByRole("button", { name: "保存能力" }));

  await waitFor(() => expect(savedBody).toMatchObject({ enabled: false }));
});

it("模型列表为空时仍可手动添加完整模型", async () => {
  let savedBody: Record<string, unknown> | undefined;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input).endsWith("/connections/company/models")) {
      savedBody = JSON.parse(String(init?.body));
    }
    return { ok: true, json: async () => ({}) } as Response;
  }));
  const emptyModelsSettings: ModelSettingsPayload = {
    ...settings,
    connections: [{ ...settings.connections[0], models: [] }],
  };
  render(<ModelSettingsPage
    settings={emptyModelsSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => emptyModelsSettings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(await screen.findByRole("button", { name: "手动添加" }));
  expect(screen.getByRole("dialog", { name: "添加模型" })).toBeVisible();
  fireEvent.change(screen.getByRole("textbox", { name: "模型 ID" }), {
    target: { value: "private-model" },
  });
  fireEvent.change(screen.getByRole("textbox", { name: "显示名称" }), {
    target: { value: "Private Model" },
  });
  fireEvent.change(screen.getByRole("spinbutton", { name: "上下文窗口" }), {
    target: { value: "32768" },
  });
  fireEvent.click(screen.getByRole("button", { name: "保存能力" }));

  await waitFor(() => expect(savedBody).toMatchObject({
    model_id: "private-model",
    display_name: "Private Model",
    context_window: 32768,
  }));
});

it("从内置模板新增连接并预填接入配置", async () => {
  let savedBody: Record<string, unknown> | undefined;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/settings/connections") {
      savedBody = JSON.parse(String(init?.body));
      return { ok: true, json: async () => ({ ...settings.connections[0], id: "deepseek" }) } as Response;
    }
    return { ok: true, json: async () => ({}) } as Response;
  }));
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(await screen.findByRole("button", { name: "新增连接" }));
  expect(screen.getByRole("dialog", { name: "添加模型连接" })).toBeVisible();
  expect(screen.getByRole("button", { name: /Qwen \/ DashScope/ })).toBeVisible();
  expect(screen.getByRole("button", { name: /OpenAI Responses/ })).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: /DeepSeek/ }));

  expect(screen.getByPlaceholderText("例如：DeepSeek 官方")).toHaveValue("DeepSeek");
  expect(screen.getByPlaceholderText("https://api.example.com/v1")).toHaveValue("https://api.deepseek.com/v1");
  expect(screen.getByRole("button", { name: "默认 Wire API：Chat Completions" })).toBeVisible();
  expect(screen.getByText("将预置 2 个内置模型")).toBeVisible();

  fireEvent.change(screen.getByPlaceholderText("输入 API Key"), { target: { value: "secret" } });
  fireEvent.click(screen.getByRole("button", { name: "保存连接" }));
  await waitFor(() => expect(savedBody).toMatchObject({
    name: "DeepSeek",
    base_url: "https://api.deepseek.com/v1",
    wire_api: "chat_completions",
    template_id: "deepseek",
  }));
  expect(savedBody).not.toHaveProperty("default_adapter");
  expect(savedBody).not.toHaveProperty("builtin_model_ids");
});

it("设为默认时会话路由保存失败不显示成功提示", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: true,
    json: async () => ({ route: settings.default_route }),
  }) as Response));
  render(<ModelSettingsPage
    settings={{ ...settings, default_route: null }}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => ({ ...settings, default_route: settings.default_route }))}
    onDefaultRoute={vi.fn(async () => {
      throw new Error("会话路由保存失败");
    })}
  />);

  fireEvent.click(await screen.findByRole("button", { name: "设为默认" }));
  expect(await screen.findByText("会话路由保存失败")).toBeVisible();
  expect(screen.queryByText(/已设为默认并切换当前会话/)).not.toBeInTheDocument();
});

it("OpenRouter 模板使用可发现模型的 API 根路径", async () => {
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(await screen.findByRole("button", { name: "新增连接" }));
  fireEvent.click(screen.getByRole("button", { name: /OpenRouter/ }));

  expect(screen.getByPlaceholderText("https://api.example.com/v1")).toHaveValue("https://openrouter.ai/api");
});

it("修改模板供应商后清除内置模型预览", async () => {
  let savedBody: Record<string, unknown> | undefined;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/settings/connections") {
      savedBody = JSON.parse(String(init?.body));
      return { ok: true, json: async () => ({ ...settings.connections[0], id: "custom" }) } as Response;
    }
    return { ok: true, json: async () => ({}) } as Response;
  }));
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(await screen.findByRole("button", { name: "新增连接" }));
  fireEvent.click(screen.getByRole("button", { name: /DeepSeek/ }));
  expect(screen.getByText("将预置 2 个内置模型")).toBeVisible();
  fireEvent.change(screen.getByPlaceholderText("如 deepseek、qwen、openai，可留空"), {
    target: { value: "private" },
  });
  expect(screen.queryByText("将预置 4 个常用模型")).not.toBeInTheDocument();
  fireEvent.change(screen.getByPlaceholderText("输入 API Key"), { target: { value: "secret" } });
  fireEvent.click(screen.getByRole("button", { name: "保存连接" }));

  await waitFor(() => expect(savedBody).not.toHaveProperty("builtin_model_ids"));
});

it("从 Anthropic Messages 模板创建连接", async () => {
  let savedBody: Record<string, unknown> | undefined;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input) === "/api/settings/connections") {
      savedBody = JSON.parse(String(init?.body));
      return { ok: true, json: async () => ({ ...settings.connections[0], id: "anthropic" }) } as Response;
    }
    return { ok: true, json: async () => ({}) } as Response;
  }));
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(await screen.findByRole("button", { name: "新增连接" }));
  fireEvent.click(screen.getByRole("button", { name: /Anthropic Messages/ }));
  expect(screen.getByPlaceholderText("https://api.example.com/v1")).toHaveValue("https://api.anthropic.com");
  expect(screen.getByRole("button", { name: "默认 Wire API：Anthropic Messages" })).toBeVisible();
  fireEvent.change(screen.getByPlaceholderText("输入 API Key"), { target: { value: "anthropic-secret" } });
  fireEvent.click(screen.getByRole("button", { name: "保存连接" }));

  await waitFor(() => expect(savedBody).toMatchObject({
    name: "Anthropic Messages",
    base_url: "https://api.anthropic.com",
    wire_api: "anthropic_messages",
    template_id: "anthropic",
  }));
});

it("供应商工作区按内置和自定义供应商分组", async () => {
  const groupedSettings: ModelSettingsPayload = {
    ...settings,
    connections: [
      {
        ...settings.connections[0],
        id: "deepseek",
        name: "DeepSeek",
        provider: "private",
        template_id: "deepseek",
      },
      {
        ...settings.connections[0],
        id: "private",
        name: "私有网关",
        provider: "deepseek",
        template_id: undefined,
        models: [],
      },
    ],
  };
  render(<ModelSettingsPage
    settings={groupedSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => groupedSettings)}
    onDefaultRoute={vi.fn()}
  />);

  const builtinGroup = (await screen.findByRole("heading", { name: "内置供应商" })).closest("section");
  const customGroup = screen.getByRole("heading", { name: "自定义供应商" }).closest("section");
  expect(builtinGroup).not.toBeNull();
  expect(customGroup).not.toBeNull();
  expect(within(builtinGroup as HTMLElement).getByRole("button", { name: /DeepSeek/ })).toBeVisible();
  expect(within(builtinGroup as HTMLElement).queryByRole("button", { name: /私有网关/ })).not.toBeInTheDocument();
  expect(within(customGroup as HTMLElement).getByRole("button", { name: /私有网关无可用模型/ })).toBeVisible();
  expect(within(customGroup as HTMLElement).queryByRole("button", { name: /DeepSeek/ })).not.toBeInTheDocument();
});

it("模型级 Anthropic Messages 覆盖不会被重置为 Chat Completions", async () => {
  let savedBody: Record<string, unknown> | undefined;
  const anthropicSettings: ModelSettingsPayload = {
    ...settings,
    connections: [{
      ...settings.connections[0],
      models: [{
        ...settings.connections[0].models[0],
        protocol: "anthropic_messages",
        user_overrides: { protocol: "anthropic_messages" },
      }],
    }],
  };
  vi.stubGlobal("fetch", vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
    savedBody = JSON.parse(String(init?.body));
    return { ok: true, json: async () => ({}) } as Response;
  }));
  render(<ModelSettingsPage
    settings={anthropicSettings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => anthropicSettings)}
    onDefaultRoute={vi.fn()}
  />);

  fireEvent.click(screen.getByRole("button", { name: /Model Amodel-a/ }));
  expect(screen.getByRole("button", { name: "模型 Wire API：Anthropic Messages" })).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "保存能力" }));
  await waitFor(() => expect(savedBody).toMatchObject({ protocol: "anthropic_messages" }));
});

it("设置页不再暴露独立视觉能力路由入口", () => {
  render(<ModelSettingsPage
    settings={settings}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  expect(screen.queryByRole("button", { name: /视觉模型/ })).not.toBeInTheDocument();
});

it("显示供应商配置刷新错误而不破坏设置页", async () => {
  render(<ModelSettingsPage
    settings={{
      ...settings,
      provider_config_sync: {
        revision: 7,
        source: "remote",
        active_path: "",
        remote_url: "https://example.com/providers.json",
        checked_at: null,
        error: "远端配置校验失败",
        etag: null,
        last_modified: null,
      },
    }}
    onBack={vi.fn()}
    onRefresh={vi.fn(async () => settings)}
    onDefaultRoute={vi.fn()}
  />);

  expect(await screen.findByRole("alert")).toHaveTextContent("远端配置校验失败");
  expect(screen.getByRole("heading", { name: "模型设置" })).toBeVisible();
});
