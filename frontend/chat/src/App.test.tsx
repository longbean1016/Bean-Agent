import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { App } from "./App";

let systemDark = false;
let colorSchemeListener: ((event: MediaQueryListEvent) => void) | null = null;

class FakeWebSocket {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSED = 3;
  static instances: FakeWebSocket[] = [];
  readyState = FakeWebSocket.CONNECTING;
  sent: Array<Record<string, unknown>> = [];
  onopen: (() => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;

  constructor(_url: string) {
    FakeWebSocket.instances.push(this);
    queueMicrotask(() => { this.readyState = FakeWebSocket.OPEN; this.onopen?.(); });
  }

  send(raw: string) {
    const frame = JSON.parse(raw) as Record<string, unknown>;
    this.sent.push(frame);
    if (frame.type === "session.create") {
      queueMicrotask(() => this.onmessage?.({ data: JSON.stringify({ type: "session.created", request_id: frame.request_id, session_id: "web:component" }) } as MessageEvent));
    }
    if (frame.type === "message.send" && !frame.session_id) {
      queueMicrotask(() => this.onmessage?.({ data: JSON.stringify({ type: "session.created", request_id: frame.request_id, session_id: "web:component" }) } as MessageEvent));
    }
  }

  close() { this.readyState = FakeWebSocket.CLOSED; this.onclose?.(); }
}

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
  window.history.replaceState({}, "", "/");
  document.documentElement.removeAttribute("data-theme");
  systemDark = false;
  colorSchemeListener = null;
  FakeWebSocket.instances = [];
  vi.stubGlobal("WebSocket", FakeWebSocket);
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
  vi.stubGlobal("IntersectionObserver", class {
    constructor(private readonly callback: IntersectionObserverCallback) {}
    observe(target: Element) {
      this.callback([{ isIntersecting: true, target } as IntersectionObserverEntry], this as unknown as IntersectionObserver);
    }
    unobserve() {}
    disconnect() {}
    takeRecords() { return []; }
    root = null;
    rootMargin = "0px";
    thresholds = [0];
  });
  Object.defineProperty(SVGElement.prototype, "getBBox", {
    configurable: true,
    value: () => ({ x: 0, y: 0, width: 120, height: 24 }),
  });
  Object.defineProperty(HTMLElement.prototype, "scrollTo", {
    configurable: true,
    value: vi.fn(),
  });
  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    value: { writeText: vi.fn().mockResolvedValue(undefined) },
  });
  vi.spyOn(window, "open").mockImplementation(() => null);
  vi.stubGlobal("matchMedia", vi.fn(() => ({
    matches: systemDark,
    media: "(prefers-color-scheme: dark)",
    onchange: null,
    addEventListener: (_type: string, listener: (event: MediaQueryListEvent) => void) => { colorSchemeListener = listener; },
    removeEventListener: (_type: string, listener: (event: MediaQueryListEvent) => void) => {
      if (colorSchemeListener === listener) colorSchemeListener = null;
    },
    addListener: vi.fn(),
    removeListener: vi.fn(),
    dispatchEvent: vi.fn(),
  })));
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const payload = url.includes("/messages") ? { items: [], total: 0 } : { items: [], total: 0 };
    return { ok: true, json: async () => payload } as Response;
  }));
  Object.defineProperty(URL, "createObjectURL", {
    configurable: true,
    value: vi.fn(() => "blob:preview"),
  });
  Object.defineProperty(URL, "revokeObjectURL", {
    configurable: true,
    value: vi.fn(),
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("按连接选择同名模型并把路由加入发送帧", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/settings") return { ok: true, json: async () => ({
      routing_required: true,
      default_route: { connection_id: "first", model_id: "same" },
      catalog: {},
      connections: [
        { id: "first", name: "连接一", provider: "", base_url: "https://one.example/v1", has_api_key: true, enabled: true, default_adapter: "generic_openai", revision: 1, created_at: "", updated_at: "", models: [
          { connection_id: "first", model_id: "same", display_name: "同名模型", context_window: 32000, max_output_tokens: 4000, supports_tools: true, supports_vision: false, supports_reasoning: false, reasoning_options: [], adapter: "generic_openai", metadata_source: "unknown", metadata_updated_at: null, user_overrides: {}, available: true, revision: 1, discovered_at: "" },
        ] },
        { id: "second", name: "连接二", provider: "", base_url: "https://two.example/v1", has_api_key: true, enabled: true, default_adapter: "generic_openai", revision: 1, created_at: "", updated_at: "", models: [
          { connection_id: "second", model_id: "same", display_name: "同名模型", context_window: 128000, max_output_tokens: 8000, supports_tools: true, supports_vision: false, supports_reasoning: true, reasoning_options: ["none", "low", "high", "max"], adapter: "deepseek", metadata_source: "models.dev:deepseek", metadata_updated_at: null, user_overrides: {}, available: true, revision: 1, discovered_at: "" },
          { connection_id: "second", model_id: "limited", display_name: "限制模型", context_window: 64000, max_output_tokens: 4000, supports_tools: true, supports_vision: false, supports_reasoning: true, reasoning_options: ["none", "low"], adapter: "deepseek", metadata_source: "models.dev:deepseek", metadata_updated_at: null, user_overrides: {}, available: true, revision: 1, discovered_at: "" },
        ] },
      ],
    }) } as Response;
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));
  render(<App />);

  await screen.findByRole("button", { name: "上下文容量 32K" });
  fireEvent.click(screen.getByRole("button", { name: "模型与推理：同名模型" }));
  expect(screen.getByPlaceholderText("搜索模型")).toBeVisible();
  expect(screen.queryByRole("button", { name: /选择推理等级/ })).not.toBeInTheDocument();
  fireEvent.change(screen.getByPlaceholderText("搜索模型"), { target: { value: "连接二" } });
  expect(screen.queryByRole("button", { name: "连接一 / 同名模型 · 32K" })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "连接二 / 同名模型 · 128K" }));
  expect(await screen.findByRole("button", { name: "上下文容量 128K" })).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "模型与推理：同名模型 模型默认" }));
  fireEvent.click(screen.getByRole("button", { name: "选择推理等级，当前 模型默认" }));
  expect(screen.getByRole("button", { name: "模型默认" })).toBeVisible();
  expect(screen.getByRole("button", { name: "最高" })).toBeVisible();
  expect(screen.queryByRole("button", { name: "默认" })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "高" }));
  expect(screen.getByRole("button", { name: "模型与推理：同名模型 高" })).toBeVisible();
fireEvent.click(screen.getByRole("button", { name: "模型与推理：同名模型 高" }));
  fireEvent.click(screen.getByRole("button", { name: "选择推理等级，当前 高" }));
  fireEvent.click(screen.getByRole("button", { name: "模型默认" }));
  expect(screen.getByRole("button", { name: "模型与推理：同名模型 模型默认" })).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "模型与推理：同名模型 模型默认" }));
  fireEvent.click(screen.getByRole("button", { name: "选择推理等级，当前 模型默认" }));
  fireEvent.click(screen.getByRole("button", { name: "高" }));
  fireEvent.click(screen.getByRole("button", { name: "模型与推理：同名模型 高" }));
  fireEvent.click(screen.getByRole("button", { name: "连接二 / 限制模型 · 64K" }));
  expect(screen.getByRole("button", { name: "模型与推理：限制模型 模型默认" })).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "模型与推理：限制模型 模型默认" }));
  fireEvent.click(screen.getByRole("button", { name: "连接二 / 同名模型 · 128K" }));
  fireEvent.click(screen.getByRole("button", { name: "模型与推理：同名模型 模型默认" }));
  fireEvent.click(screen.getByRole("button", { name: "选择推理等级，当前 模型默认" }));
  fireEvent.click(screen.getByRole("button", { name: "高" }));
  fireEvent.change(screen.getByPlaceholderText("输入消息，或附加文本与图片"), { target: { value: "route test" } });
  fireEvent.click(screen.getByRole("button", { name: "发送" }));

  await waitFor(() => {
    const frame = FakeWebSocket.instances[0].sent.find((item) => item.type === "message.send");
    expect(frame?.model_route).toEqual({ connection_id: "second", model_id: "same", reasoning_effort: "high" });
  });
  expect(screen.getByRole("button", { name: "设置" })).toBeVisible();
});

it("开关型思考模型会直接提供开启入口", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/settings") return { ok: true, json: async () => ({
      routing_required: true,
      default_route: { connection_id: "toggle-connection", model_id: "toggle-model" },
      catalog: {},
      connections: [{
        id: "toggle-connection",
        name: "DeepSeek",
        provider: "deepseek",
        base_url: "https://api.deepseek.com/v1",
        has_api_key: true,
        enabled: true,
        default_adapter: "deepseek",
        revision: 1,
        created_at: "",
        updated_at: "",
        models: [{
          connection_id: "toggle-connection",
          model_id: "toggle-model",
          display_name: "DeepSeek V4.1 Flash",
          context_window: 1_000_000,
          max_output_tokens: 384_000,
          supports_tools: true,
          supports_vision: true,
          supports_reasoning: true,
          reasoning_options: ["none", "enabled"],
          adapter: "deepseek",
          metadata_source: "models.dev:deepseek",
          metadata_updated_at: null,
          user_overrides: {},
          available: true,
          revision: 1,
          discovered_at: "",
          capabilities_json: { reasoning: { mode: "toggle", native: ["none", "enabled"] } },
        }],
      }],
    }) } as Response;
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));
  render(<App />);

  await screen.findByRole("button", { name: "上下文容量 1M" });
  fireEvent.click(screen.getByRole("button", { name: "模型与推理：DeepSeek V4.1 Flash 模型默认" }));
  expect(screen.getByPlaceholderText("搜索模型")).toBeVisible();
  expect(within(screen.getByRole("button", { name: /DeepSeek \/ DeepSeek V4.1 Flash/ })).getByText("视觉")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "选择推理等级，当前 模型默认" }));
  expect(screen.getByText(/该模型只提供思考开关/)).toBeVisible();
  expect(screen.getByRole("button", { name: "关闭" })).toBeVisible();
  expect(screen.getByRole("button", { name: "开启" })).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "开启" }));
  expect(screen.getByRole("button", { name: "模型与推理：DeepSeek V4.1 Flash 开启" })).toBeVisible();
});

it("从设置页设为默认时同步切换当前会话模型", async () => {
  window.history.replaceState({}, "", "/chat/current-model");
  const routeA = { connection_id: "company", model_id: "model-a" };
  const routeB = { connection_id: "company", model_id: "model-b" };
  const modelSettings = {
    routing_required: true,
    default_route: routeA,
    catalog: {},
    connections: [{
      id: "company", name: "公司 API", provider: "", base_url: "https://example.com/v1",
      has_api_key: true, enabled: true, default_adapter: "generic_openai", revision: 1,
      created_at: "", updated_at: "", models: [
        { connection_id: "company", model_id: "model-a", display_name: "Model A", context_window: 32000, max_output_tokens: 4000, supports_tools: true, supports_vision: false, supports_reasoning: false, reasoning_options: [], adapter: "generic_openai", metadata_source: "unknown", metadata_updated_at: null, user_overrides: {}, available: true, revision: 1, discovered_at: "" },
        { connection_id: "company", model_id: "model-b", display_name: "Model B", context_window: 128000, max_output_tokens: 8000, supports_tools: true, supports_vision: false, supports_reasoning: false, reasoning_options: [], adapter: "generic_openai", metadata_source: "unknown", metadata_updated_at: null, user_overrides: {}, available: true, revision: 1, discovered_at: "" },
      ],
    }],
  };
  const sessionRouteWrites: Array<Record<string, unknown>> = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/settings") return { ok: true, json: async () => modelSettings } as Response;
    if (url === "/api/settings/routes/default" && init?.method === "PUT") {
      return { ok: true, json: async () => ({ route: JSON.parse(String(init.body)) }) } as Response;
    }
    if (url.includes("/api/settings/routes/session/")) {
      if (init?.method === "PUT") {
        const route = JSON.parse(String(init.body)) as Record<string, unknown>;
        sessionRouteWrites.push(route);
        return { ok: true, json: async () => ({ route }) } as Response;
      }
      return { ok: true, json: async () => ({ route: routeA }) } as Response;
    }
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));
  render(<App />);

  expect(await screen.findByRole("button", { name: "上下文容量 32K" })).toBeVisible();
  fireEvent.change(screen.getByPlaceholderText("输入消息，或附加文本与图片"), { target: { value: "保留的会话草稿" } });
  fireEvent.click(screen.getByRole("button", { name: "设置" }));
  expect(window.location.pathname).toBe("/settings/models");
  expect(screen.queryByRole("button", { name: "设置" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "新建会话" })).not.toBeInTheDocument();
  expect(screen.queryByRole("navigation", { name: "会话列表" })).not.toBeInTheDocument();
  fireEvent.click(await screen.findByRole("button", { name: "设为默认" }));

  await waitFor(() => expect(sessionRouteWrites).toContainEqual(routeB));
  fireEvent.click(screen.getByRole("button", { name: "返回会话" }));
  expect(window.location.pathname).toBe("/chat/current-model");
  expect(screen.getByRole("button", { name: "模型与推理：Model B" })).toBeVisible();
  expect(screen.getByRole("button", { name: "上下文容量 128K" })).toBeVisible();
  expect(screen.getByPlaceholderText("输入消息，或附加文本与图片")).toHaveValue("保留的会话草稿");
});

it("直接打开设置路由时保留已存会话且不会改写 URL", async () => {
  localStorage.setItem("beanagent.session_id", "web:remembered");
  window.history.replaceState({}, "", "/settings/models");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/settings") return { ok: true, json: async () => ({
      routing_required: true,
      default_route: null,
      catalog: {},
      connections: [],
    }) } as Response;
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));

  render(<App />);

  expect(await screen.findByRole("heading", { name: "模型设置" })).toBeVisible();
  expect(window.location.pathname).toBe("/settings/models");
  expect(document.querySelector(".settings-app-shell")).toBeInTheDocument();
  expect(document.querySelector(".app-shell")).not.toBeInTheDocument();
  expect(document.querySelector(".chat-workspace")).not.toBeInTheDocument();
  expect(document.querySelector(".composer")).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "设置" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "打开会话列表" })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "返回会话" }));
  expect(window.location.pathname).toBe("/chat/remembered");
  expect(await screen.findByRole("log")).toBeVisible();
});

it("响应浏览器历史事件在会话和独立设置页之间切换", async () => {
  window.history.replaceState({}, "", "/chat/history-route");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/settings") return { ok: true, json: async () => ({
      routing_required: true,
      default_route: null,
      catalog: {},
      connections: [],
    }) } as Response;
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));
  render(<App />);

  fireEvent.click(await screen.findByRole("button", { name: "设置" }));
  expect(await screen.findByRole("heading", { name: "模型设置" })).toBeVisible();

  act(() => {
    window.history.replaceState({}, "", "/chat/history-route");
    window.dispatchEvent(new PopStateEvent("popstate"));
  });
  expect(await screen.findByRole("log")).toBeVisible();

  act(() => {
    window.history.replaceState({}, "", "/settings/models");
    window.dispatchEvent(new PopStateEvent("popstate"));
  });
  expect(await screen.findByRole("heading", { name: "模型设置" })).toBeVisible();
  expect(screen.queryByRole("button", { name: "设置" })).not.toBeInTheDocument();
  expect(screen.queryByRole("navigation", { name: "会话列表" })).not.toBeInTheDocument();
});

it("失效会话链接会回到新对话并展示准确提示", async () => {
  localStorage.setItem("beanagent.session_id", "web:missing");
  window.history.replaceState({}, "", "/chat/missing");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/api/chat/sessions/web%3Amissing/notifications")) {
      return {
        ok: false,
        status: 404,
        json: async () => ({ detail: "会话不存在" }),
      } as Response;
    }
    return { ok: true, status: 200, json: async () => ({ items: [], total: 0 }) } as Response;
  }));

  render(<App />);

  expect(await screen.findByText("该会话不存在或已被删除")).toBeVisible();
  expect(window.location.pathname).toBe("/");
  expect(localStorage.getItem("beanagent.session_id")).toBeNull();
  expect(screen.getByRole("heading", { name: "今天想让 BeanAgent 帮你做什么？" })).toBeVisible();
  expect(screen.queryByText("无法加载提醒通知")).not.toBeInTheDocument();
});

it("提醒通知加载失败时仍正常恢复会话历史", async () => {
  window.history.replaceState({}, "", "/chat/available");
  const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/api/chat/sessions/web%3Aavailable/messages")) {
      return { ok: true, status: 200, json: async () => ({
        items: [{ id: "web:available:0", role: "user", content: "历史消息正常", tool_chain: [] }],
        total: 1,
      }) } as Response;
    }
    if (url.endsWith("/api/chat/sessions/web%3Aavailable/notifications")) {
      return {
        ok: false,
        status: 500,
        json: async () => ({ detail: "通知服务暂时不可用" }),
      } as Response;
    }
    return { ok: true, status: 200, json: async () => ({ items: [], total: 0 }) } as Response;
  }));

  render(<App />);

  expect(await screen.findByText("历史消息正常", { selector: ".user-text" })).toBeVisible();
  expect(window.location.pathname).toBe("/chat/available");
  expect(screen.queryByText("通知服务暂时不可用")).not.toBeInTheDocument();
  expect(warn).toHaveBeenCalledWith("提醒通知加载失败，已继续加载会话", expect.any(Error));
});

it("首条消息发送后创建 Session 并保留用户消息", async () => {
  render(<App />);

  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  expect(socket.sent.some((frame) => frame.type === "session.create")).toBe(false);

  const input = screen.getByPlaceholderText("输入消息，或附加文本与图片");
  fireEvent.change(input, { target: { value: "组件测试消息" } });
  fireEvent.click(screen.getByRole("button", { name: "发送" }));

  await waitFor(() => expect(socket.sent.some((frame) => frame.type === "message.send" && frame.text === "组件测试消息")).toBe(true));
  const sent = socket.sent.find((frame) => frame.type === "message.send");
  expect(sent).not.toHaveProperty("session_id");
  await waitFor(() => expect(localStorage.getItem("beanagent.session_id")).toBe("web:component"));
  expect(window.location.pathname).toBe("/chat/component");
  expect(screen.getByText("组件测试消息", { selector: ".user-text" })).toBeVisible();
  expect(screen.getByRole("button", { name: "新对话" })).toBeVisible();
});

it("新会话首条消息携带工作目录和工作区可写权限", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/api/chat/workspaces")) {
      return { ok: true, json: async () => ({ items: [{
        id: "workspace-1", canonical_path: "D:/code/bean", title: "Bean 项目",
        created_at: "2026-09-03T10:00:00+08:00", updated_at: "2026-09-03T10:00:00+08:00", valid: true,
      }] }) } as Response;
    }
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));
  render(<App />);
  await screen.findByText("已连接");

  fireEvent.click(screen.getByRole("button", { name: "工作目录：无工作目录" }));
  fireEvent.click(screen.getByRole("menuitemradio", { name: /Bean 项目/ }));
  fireEvent.click(screen.getByRole("button", { name: "权限：只读" }));
  fireEvent.click(screen.getByRole("menuitemradio", { name: /工作区可写/ }));
  fireEvent.change(screen.getByPlaceholderText("输入消息，或附加文本与图片"), { target: { value: "检查工作区" } });
  fireEvent.click(screen.getByRole("button", { name: "发送" }));

  const socket = FakeWebSocket.instances[0];
  await waitFor(() => expect(socket.sent.some((frame) => frame.type === "message.send")).toBe(true));
  const frame = socket.sent.find((item) => item.type === "message.send");
  expect(frame).toMatchObject({
    workspace_id: "workspace-1",
    sandbox_mode: "workspace-write",
    text: "检查工作区",
  });
  expect(frame).not.toHaveProperty("risk_confirmed");
});

it("完全访问必须完成独立风险确认", async () => {
  render(<App />);
  await screen.findByText("已连接");

  fireEvent.click(screen.getByRole("button", { name: "权限：只读" }));
  fireEvent.click(screen.getByRole("menuitemradio", { name: /完全访问/ }));
  const dialog = screen.getByRole("dialog", { name: "启用完全访问？" });
  const confirm = within(dialog).getByRole("button", { name: "启用完全访问" });
  expect(confirm).toBeDisabled();
  fireEvent.click(within(dialog).getByRole("checkbox"));
  expect(confirm).toBeEnabled();
  fireEvent.click(confirm);

  expect(screen.queryByRole("dialog", { name: "启用完全访问？" })).not.toBeInTheDocument();
  expect(screen.getByRole("button", { name: "权限：完全访问" })).toBeVisible();
});

it("已有会话等待服务端快照后再更新权限", async () => {
  window.history.replaceState({}, "", "/chat/sandbox");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/api/chat/workspaces")) {
      return { ok: true, json: async () => ({ items: [{
        id: "workspace-1", canonical_path: "D:/code/bean", title: "Bean 项目",
        created_at: "2026-09-03T10:00:00+08:00", updated_at: "2026-09-03T10:00:00+08:00", valid: true,
      }] }) } as Response;
    }
    if (url.includes("/api/chat/sessions?page=")) {
      return { ok: true, json: async () => ({ items: [{
        key: "web:sandbox", title: "沙箱会话", first_message_content: "", message_count: 0,
        created_at: "2026-09-03T10:00:00+08:00", updated_at: "2026-09-03T10:00:00+08:00",
        workspace_id: "workspace-1", workspace_title: "Bean 项目", workspace_path: "D:/code/bean",
        workspace_valid: true, sandbox_mode: "read-only",
      }] }) } as Response;
    }
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));
  render(<App />);
  await screen.findByRole("button", { name: "权限：只读" });
  const socket = FakeWebSocket.instances[0];

  fireEvent.click(screen.getByRole("button", { name: "权限：只读" }));
  fireEvent.click(screen.getByRole("menuitemradio", { name: /工作区可写/ }));
  const request = socket.sent.find((frame) => frame.type === "sandbox.mode.set");
  expect(request).toMatchObject({ session_id: "web:sandbox", sandbox_mode: "workspace-write" });
  expect(screen.getByRole("button", { name: "权限：只读" })).toBeDisabled();

  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "sandbox.updated",
    request_id: request?.request_id,
    sandbox: {
      session_id: "web:sandbox", workspace_id: "workspace-1", cwd_snapshot: "D:/code/bean",
      workspace_title: "Bean 项目", workspace_path: "D:/code/bean", workspace_valid: true,
      sandbox_mode: "workspace-write", backend: "windows-acl", capability: "partial",
    },
  }) } as MessageEvent));
  expect(screen.getByRole("button", { name: "权限：工作区可写" })).toBeEnabled();
});

it("审批面板锁定单次决定并等待服务端终态", async () => {
  window.history.replaceState({}, "", "/chat/approval");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const approval = {
    id: "approval-1", session_id: "web:approval", turn_id: "turn-1", call_id: "call-1",
    tool_name: "shell", operation: "执行完整 Shell 命令",
    arguments: { command: "Set-Content D:\\outside.txt 'value'", cwd: "D:/code/bean" },
    reason: "命令需要写入工作目录之外的位置", requested_mode: "danger-full-access",
    fingerprint: "fingerprint", state: "pending", created_at: "2026-09-03T10:00:00+08:00",
  };
  act(() => {
    socket.onmessage?.({ data: JSON.stringify({ type: "session.subscribed", request_id: "sub", session_id: "web:approval" }) } as MessageEvent);
    socket.onmessage?.({ data: JSON.stringify({ type: "approval.requested", session_id: "web:approval", approval }) } as MessageEvent);
  });

  expect(screen.getByLabelText("待处理权限审批")).toBeVisible();
  expect(screen.getByText("Set-Content D:\\outside.txt 'value'")).toBeVisible();
  // 审批卡是工具活动的局部确认，不应替换 Composer；用户仍可准备下一条消息。
  expect(screen.getByPlaceholderText("输入消息，或附加文本与图片")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "仅允许本次" }));
  expect(screen.getByRole("button", { name: "提交中…" })).toBeDisabled();
  const decision = socket.sent.find((frame) => frame.type === "approval.decide");
  expect(decision).toMatchObject({ approval_id: "approval-1", decision: "allowed-once" });

  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.resolved", request_id: decision?.request_id, session_id: "web:approval",
    approval_id: "approval-1", decision: "allowed-once",
  }) } as MessageEvent));
  expect(screen.getByPlaceholderText("输入消息，或附加文本与图片")).toBeVisible();
});

it("审批 resolved 先到且 replay requested 时不重新显示旧队列", async () => {
  window.history.replaceState({}, "", "/chat/approval-replay");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const approval = {
    id: "approval-replay", session_id: "web:approval-replay", turn_id: "turn-replay", call_id: "call-replay",
    tool_name: "write_file", operation: "写入文件", arguments: { path: "D:\\outside.txt" },
    reason: "超出范围", requested_mode: "read-only", fingerprint: "fp-replay", state: "pending",
    created_at: "2026-09-20T08:00:00.000Z",
  } as const;
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.resolved", request_id: "resolve-replay", session_id: approval.session_id,
    approval_id: approval.id, decision: "rejected", turn_id: approval.turn_id, call_id: approval.call_id,
    decided_at: "2026-09-20T08:00:00.500Z",
  }) } as MessageEvent));
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.requested", session_id: approval.session_id, approval,
  }) } as MessageEvent));

  expect(screen.queryByLabelText("待处理权限审批")).not.toBeInTheDocument();
  expect(screen.getByPlaceholderText("输入消息，或附加文本与图片")).toBeVisible();
});

it("工具已进入终态后迟到的 approval.requested 不重新显示审批卡", async () => {
  window.history.replaceState({}, "", "/chat/approval-late-request");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const approval = {
    id: "approval-late-request", session_id: "web:approval-late-request", turn_id: "turn-late-request", call_id: "call-late-request",
    tool_name: "write_file", operation: "写入文件", arguments: { path: "D:\\outside.txt" },
    reason: "超出范围", requested_mode: "read-only", fingerprint: "fp-late-request", state: "pending",
    created_at: "2026-09-20T08:00:00.000Z",
  } as const;
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "turn.started", request_id: "req-late-request", session_id: approval.session_id, turn_id: approval.turn_id,
  }) } as MessageEvent));
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "react.tool.started", session_id: approval.session_id, turn_id: approval.turn_id, call_id: approval.call_id,
    tool_name: approval.tool_name, arguments: approval.arguments, started_at: "2026-09-20T08:00:00.000Z",
  }) } as MessageEvent));
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "react.tool.completed", session_id: approval.session_id, turn_id: approval.turn_id, call_id: approval.call_id,
    tool_name: approval.tool_name, status: "ok", result_preview: "done", ended_at: "2026-09-20T08:00:00.200Z", duration_ms: 200,
  }) } as MessageEvent));
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.requested", session_id: approval.session_id, approval,
  }) } as MessageEvent));

  expect(screen.queryByLabelText("待处理权限审批")).not.toBeInTheDocument();
  expect(screen.getByPlaceholderText("输入消息，或附加文本与图片")).toBeVisible();
});

it("相同 approval id 的提交锁按会话隔离", async () => {
  window.history.replaceState({}, "", "/chat/approval-lock-a");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const makeApproval = (sessionId: string, turnId: string, callId: string) => ({
    id: "approval-shared-lock", session_id: sessionId, turn_id: turnId, call_id: callId,
    tool_name: "write_file", operation: "写入文件", arguments: { path: `${sessionId}.txt` },
    reason: "超出范围", requested_mode: "read-only", fingerprint: "fp-lock", state: "pending",
    created_at: "2026-09-20T08:00:00.000Z",
  });
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.requested", session_id: "web:approval-lock-a",
    approval: makeApproval("web:approval-lock-a", "turn-a", "call-a"),
  }) } as MessageEvent));
  fireEvent.click(screen.getByRole("button", { name: "仅允许本次" }));
  expect(screen.getByRole("button", { name: "提交中…" })).toBeDisabled();

  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.requested", session_id: "web:approval-lock-b",
    approval: makeApproval("web:approval-lock-b", "turn-b", "call-b"),
  }) } as MessageEvent));
  window.history.pushState({}, "", "/chat/approval-lock-b");
  act(() => window.dispatchEvent(new PopStateEvent("popstate")));

  await waitFor(() => expect(screen.getByLabelText("待处理权限审批")).toBeVisible());
  expect(screen.getByRole("button", { name: "仅允许本次" })).toBeEnabled();
});

it("重连 replay requested 时保留正在提交的审批锁", async () => {
  window.history.replaceState({}, "", "/chat/approval-reconnect");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const approval = {
    id: "approval-reconnect", session_id: "web:approval-reconnect", turn_id: "turn-reconnect", call_id: "call-reconnect",
    tool_name: "write_file", operation: "写入文件", arguments: { path: "outside.txt" }, reason: "超出范围",
    requested_mode: "read-only", fingerprint: "fp-reconnect", state: "pending",
    created_at: "2026-09-20T08:00:00.000Z",
  };
  const requested = () => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.requested", session_id: approval.session_id, approval,
  }) } as MessageEvent);
  act(requested);
  fireEvent.click(screen.getByRole("button", { name: "仅允许本次" }));
  const firstDecisionCount = socket.sent.filter((frame) => frame.type === "approval.decide").length;
  expect(firstDecisionCount).toBe(1);

  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "session.subscribed", request_id: "sub-reconnect", session_id: approval.session_id,
  }) } as MessageEvent));
  act(requested);

  expect(screen.getByRole("button", { name: "提交中…" })).toBeDisabled();
  expect(socket.sent.filter((frame) => frame.type === "approval.decide")).toHaveLength(1);
});

it("审批提交超时后释放本地锁并允许重试", async () => {
  window.history.replaceState({}, "", "/chat/approval-timeout");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const approval = {
    id: "approval-timeout", session_id: "web:approval-timeout", turn_id: "turn-timeout", call_id: "call-timeout",
    tool_name: "write_file", operation: "写入文件", arguments: { path: "outside.txt" }, reason: "超出范围",
    requested_mode: "read-only", fingerprint: "fp-timeout", state: "pending",
    created_at: "2026-09-20T08:00:00.000Z",
  };
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.requested", session_id: approval.session_id, approval,
  }) } as MessageEvent));

  vi.useFakeTimers();
  try {
    fireEvent.click(screen.getByRole("button", { name: "仅允许本次" }));
    expect(screen.getByRole("button", { name: "提交中…" })).toBeDisabled();
    expect(socket.sent.filter((frame) => frame.type === "approval.decide")).toHaveLength(1);

    act(() => vi.advanceTimersByTime(7_999));
    expect(screen.getByRole("button", { name: "提交中…" })).toBeDisabled();
    act(() => vi.advanceTimersByTime(1));
    expect(screen.getByRole("button", { name: "仅允许本次" })).toBeEnabled();

    fireEvent.click(screen.getByRole("button", { name: "仅允许本次" }));
    expect(socket.sent.filter((frame) => frame.type === "approval.decide")).toHaveLength(2);
    expect(screen.getByRole("button", { name: "提交中…" })).toBeDisabled();
  } finally {
    vi.useRealTimers();
  }
});

it("审批服务错误释放提交锁并保留待处理卡片", async () => {
  window.history.replaceState({}, "", "/chat/approval-error");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const approval = {
    id: "approval-error", session_id: "web:approval-error", turn_id: "turn-error", call_id: "call-error",
    tool_name: "write_file", operation: "写入文件", arguments: { path: "outside.txt" }, reason: "超出范围",
    requested_mode: "read-only", fingerprint: "fp-error", state: "pending",
    created_at: "2026-09-20T08:00:00.000Z",
  };
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.requested", session_id: approval.session_id, approval,
  }) } as MessageEvent));
  fireEvent.click(screen.getByRole("button", { name: "仅允许本次" }));
  const firstDecision = socket.sent.find((frame) => frame.type === "approval.decide");
  expect(screen.getByRole("button", { name: "提交中…" })).toBeDisabled();

  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "error", request_id: firstDecision?.request_id, session_id: approval.session_id,
    code: "approval_unavailable", message: "审批服务不可用",
  }) } as MessageEvent));
  expect(screen.getByRole("button", { name: "仅允许本次" })).toBeEnabled();
  expect(screen.getByLabelText("待处理权限审批")).toBeVisible();

  fireEvent.click(screen.getByRole("button", { name: "仅允许本次" }));
  expect(socket.sent.filter((frame) => frame.type === "approval.decide")).toHaveLength(2);
});

it("工具行审批链按 call 关联且允许本次后保留输入区", async () => {
  window.history.replaceState({}, "", "/chat/inline-approval");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "turn.started", request_id: "req-inline", session_id: "web:inline-approval", turn_id: "turn-inline",
  }) } as MessageEvent));
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "react.tool.started", session_id: "web:inline-approval", turn_id: "turn-inline", call_id: "call-inline",
    tool_name: "write_file", arguments: { path: "D:/outside.txt" }, started_at: "2026-09-20T08:00:00.000Z",
  }) } as MessageEvent));
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.requested", session_id: "web:inline-approval", approval: {
      id: "approval-inline", session_id: "web:inline-approval", turn_id: "turn-inline", call_id: "call-inline",
      tool_name: "write_file", operation: "写入文件", arguments: { path: "D:/outside.txt" }, reason: "超出范围",
      requested_mode: "read-only", fingerprint: "fp-inline", summary: "需要确认文件写入", state: "pending", created_at: "2026-09-20T08:00:00.100Z",
    },
  }) } as MessageEvent));

  fireEvent.click(screen.getByRole("button", { name: /工作中/ }));
  expect(screen.getByRole("button", { name: /write_file.*等待授权/ })).toBeVisible();
  expect(screen.getByText("原因：超出范围")).toBeVisible();
  expect(screen.getAllByLabelText("待处理权限审批")).toHaveLength(1);
  expect(screen.getByPlaceholderText("输入消息，或附加文本与图片")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "仅允许本次" }));
  expect(screen.getByRole("button", { name: "提交中…" })).toBeDisabled();
  const decision = socket.sent.find((frame) => frame.type === "approval.decide");
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.resolved", request_id: decision?.request_id, session_id: "web:inline-approval",
    approval_id: "approval-inline", decision: "allowed-once", turn_id: "turn-inline", call_id: "call-inline",
    decided_at: "2026-09-20T08:00:00.400Z",
  }) } as MessageEvent));
  expect(screen.queryByText("等待授权")).not.toBeInTheDocument();
});

it("未知工具状态不会隐藏对应的审批入口", async () => {
  window.history.replaceState({}, "", "/chat/unknown-tool-approval");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const sessionId = "web:unknown-tool-approval";
  const turnId = "turn-unknown-tool";
  const callId = "call-unknown-tool";
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "turn.started", request_id: "req-unknown-tool", session_id: sessionId, turn_id: turnId,
  }) } as MessageEvent));
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "react.tool.completed", session_id: sessionId, turn_id: turnId, call_id: callId,
    tool_name: "write_file", status: "future_state", result_preview: "",
  }) } as MessageEvent));
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.requested", session_id: sessionId, approval: {
      id: "approval-unknown-tool", session_id: sessionId, turn_id: turnId, call_id: callId,
      tool_name: "write_file", operation: "写入文件", arguments: { path: "D:/outside.txt" }, reason: "超出范围",
      requested_mode: "read-only", state: "pending", created_at: "2026-09-20T08:00:00.100Z",
    },
  }) } as MessageEvent));

  expect(screen.getByLabelText("待处理权限审批")).toBeVisible();
  expect(screen.getByRole("button", { name: "仅允许本次" })).toBeEnabled();
});

it("工具完成后显示完成勾并保留语义动作文案", async () => {
  window.history.replaceState({}, "", "/chat/tool-activity-copy");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const sessionId = "web:component";
  const turnId = "turn-tool-activity-copy";
  const startedAt = "2026-09-20T08:00:00.000Z";

  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "session.created", request_id: "req-tool-activity-copy", session_id: sessionId,
  }) } as MessageEvent));
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "turn.started", request_id: "req-tool-activity-copy", session_id: sessionId, turn_id: turnId,
  }) } as MessageEvent));
  const calls = [
    { call_id: "call-shell-copy", tool_name: "shell", arguments: { command: "echo done" }, action: "运行了命令" },
    { call_id: "call-browser-copy", tool_name: "web_search", arguments: { query: "Bean Agent" }, action: "已使用浏览器运行了命令" },
    { call_id: "call-message-copy", tool_name: "send_message", arguments: { recipient: "Backend tool timing" }, action: "已向 Backend tool timing 发送消息" },
    { call_id: "call-unknown-copy", tool_name: "mystery_tool", arguments: {}, action: "运行了工具" },
  ];
  act(() => {
    for (const call of calls) {
      socket.onmessage?.({ data: JSON.stringify({
        type: "react.tool.started", session_id: sessionId, turn_id: turnId, call_id: call.call_id,
        tool_name: call.tool_name, arguments: call.arguments, started_at: startedAt,
      }) } as MessageEvent);
      socket.onmessage?.({ data: JSON.stringify({
        type: "react.tool.completed", session_id: sessionId, turn_id: turnId, call_id: call.call_id,
        tool_name: call.tool_name, status: "completed", result_preview: "done", started_at: startedAt,
        ended_at: "2026-09-20T08:00:00.200Z", duration_ms: 200,
      }) } as MessageEvent);
    }
    socket.onmessage?.({ data: JSON.stringify({
      type: "message.final", session_id: sessionId, turn_id: turnId, content: "完成", thinking: "", media: [],
    }) } as MessageEvent);
  });

  const group = screen.getByRole("button", { name: /已工作/ });
  expect(group).toHaveAttribute("aria-expanded", "false");
  expect(group.querySelector("svg.lucide-activity")).not.toBeInTheDocument();
  fireEvent.click(group);
  expect(screen.getByText("运行了命令")).toBeVisible();
  expect(screen.getByText("已使用浏览器运行了命令")).toBeVisible();
  expect(screen.getByText("已向 Backend tool timing 发送消息")).toBeVisible();
  expect(screen.getByText("运行了工具")).toBeVisible();
  expect(screen.getByRole("button", { name: /shell.*运行了命令.*完成/ })).toBeVisible();
  expect(screen.getByRole("button", { name: /web_search.*已使用浏览器运行了命令.*完成/ })).toBeVisible();
  expect(screen.getByRole("button", { name: /send_message.*已向 Backend tool timing 发送消息.*完成/ })).toBeVisible();
  expect(screen.getByRole("button", { name: /mystery_tool.*运行了工具.*完成/ })).toBeVisible();
  expect(document.querySelectorAll(".tool-icon svg")).toHaveLength(4);
  expect(document.querySelectorAll(".tool-icon svg.lucide-check")).toHaveLength(0);
  expect(document.querySelectorAll(".tool-trigger .tool-status-label svg.lucide-check")).toHaveLength(4);
});

it("收起工具组和工具行后审批保持可操作但不强制展开", async () => {
  window.history.replaceState({}, "", "/chat/approval-expand-pending");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const sessionId = "web:approval-expand-pending";
  const turnId = "turn-expand-pending";
  const callId = "call-expand-pending";

  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "turn.started", request_id: "req-expand-pending", session_id: sessionId, turn_id: turnId,
  }) } as MessageEvent));
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "react.tool.started", session_id: sessionId, turn_id: turnId, call_id: callId,
    tool_name: "write_file", arguments: { path: "D:/outside.txt" }, started_at: "2026-09-20T08:00:00.000Z",
  }) } as MessageEvent));

  const groupTrigger = screen.getByRole("button", { name: /工作中/ });
  expect(groupTrigger).toHaveAttribute("aria-expanded", "false");
  fireEvent.click(groupTrigger);
  const toolTrigger = screen.getByRole("button", { name: /write_file.*执行中/ });
  expect(groupTrigger).toHaveAttribute("aria-expanded", "true");
  expect(toolTrigger).toHaveAttribute("aria-expanded", "false");
  fireEvent.click(toolTrigger);
  expect(toolTrigger).toHaveAttribute("aria-expanded", "true");
  fireEvent.click(toolTrigger);
  expect(toolTrigger).toHaveAttribute("aria-expanded", "false");
  fireEvent.click(groupTrigger);
  expect(groupTrigger).toHaveAttribute("aria-expanded", "false");

  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.requested", session_id: sessionId, approval: {
      id: "approval-expand-pending", session_id: sessionId, turn_id: turnId, call_id: callId,
      tool_name: "write_file", operation: "写入文件", arguments: { path: "D:/outside.txt" },
      reason: "超出范围", requested_mode: "read-only", state: "pending", created_at: "2026-09-20T08:00:00.100Z",
    },
  }) } as MessageEvent));

  await waitFor(() => {
    expect(screen.getByRole("button", { name: /工作中/ })).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("button", { name: /write_file.*等待授权/ })).not.toBeInTheDocument();
  });
  expect(screen.getByRole("button", { name: "仅允许本次" })).toBeVisible();
  expect(screen.getByRole("button", { name: "拒绝" })).toBeVisible();
});

it("虚拟列表外的待审批工具仍在输入区保留可操作兜底", async () => {
  const sessionId = "web:virtual-approval";
  const rows = Array.from({ length: 20 }, (_, index) => {
    const turnId = `turn-virtual-${index}`;
    const timestamp = `2026-09-20T08:${String(index).padStart(2, "0")}:00.000Z`;
    return [
      { id: `user-${index}`, role: "user", content: `问题 ${index}`, turn_id: turnId, tool_chain: [], timestamp },
      {
        id: `assistant-${index}`,
        role: "assistant",
        content: `回答 ${index}`,
        turn_id: turnId,
        tool_chain: [{ calls: [{
          call_id: `call-virtual-${index}`, name: "write_file", status: "running", arguments: { path: `D:/outside-${index}.txt` }, result_preview: "",
        }] }],
        timestamp,
      },
    ];
  }).flat();
  localStorage.setItem("beanagent.session_id", sessionId);
  window.history.replaceState({}, "", "/chat/virtual-approval");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/messages")) return { ok: true, json: async () => ({ items: rows, total: rows.length, has_more: false }) } as Response;
    if (url.includes("/sessions?page=")) return { ok: true, json: async () => ({ items: [{
      key: sessionId, title: "虚拟审批", first_message_content: "问题 0", message_count: rows.length,
      created_at: "2026-09-20T08:00:00.000Z", updated_at: "2026-09-20T08:19:00.000Z",
    }], total: 1 }) } as Response;
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));

  render(<App />);
  await waitFor(() => expect(document.querySelectorAll(".virtual-turn-section").length).toBeGreaterThan(0));
  const visibleIndexes = new Set([...document.querySelectorAll<HTMLElement>(".virtual-turn-section")]
    .map((section) => Number(section.dataset.index)));
  const targetIndex = [...Array(20).keys()].find((index) => !visibleIndexes.has(index));
  expect(targetIndex).toBeDefined();
  const targetTurnId = `turn-virtual-${targetIndex}`;
  const targetCallId = `call-virtual-${targetIndex}`;
  const socket = FakeWebSocket.instances[0];
  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "approval.requested", session_id: sessionId, approval: {
      id: "approval-offscreen", session_id: sessionId, turn_id: targetTurnId, call_id: targetCallId,
      tool_name: "write_file", operation: "写入文件", arguments: { path: `D:/outside-${targetIndex}.txt` }, reason: "超出当前权限范围",
      requested_mode: "read-only", state: "pending", created_at: "2026-09-20T08:00:01.000Z",
    },
  }) } as MessageEvent));

  expect(screen.getByLabelText("待处理权限审批")).toBeVisible();
  expect(screen.getByRole("button", { name: "仅允许本次" })).toBeEnabled();
});

it("Turn 最终消息会清理未单独回执的审批", async () => {
  window.history.replaceState({}, "", "/chat/approval-final");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  act(() => {
    socket.onmessage?.({ data: JSON.stringify({
      type: "approval.requested",
      session_id: "web:approval-final",
      approval: {
        id: "approval-final", session_id: "web:approval-final", turn_id: "turn-final", call_id: "call-final",
        tool_name: "shell", operation: "执行完整 Shell 命令", arguments: { command: "echo done" },
        reason: "命令需要临时授权", requested_mode: "danger-full-access",
        fingerprint: "fingerprint-final", state: "pending", created_at: "2026-09-03T10:00:00+08:00",
      },
    }) } as MessageEvent);
  });
  expect(screen.getByLabelText("待处理权限审批")).toBeVisible();

  act(() => socket.onmessage?.({ data: JSON.stringify({
    type: "message.final", session_id: "web:approval-final", turn_id: "turn-final", content: "已结束",
  }) } as MessageEvent));

  expect(screen.queryByLabelText("待处理权限审批")).not.toBeInTheDocument();
  expect(screen.getByPlaceholderText("输入消息，或附加文本与图片")).toBeVisible();
});

it("浏览器历史切换会话时拒绝旧会话待审批", async () => {
  window.history.replaceState({}, "", "/chat/history-approval");
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  act(() => {
    socket.onmessage?.({ data: JSON.stringify({
      type: "approval.requested",
      session_id: "web:history-approval",
      approval: {
        id: "approval-history", session_id: "web:history-approval", turn_id: "turn-history", call_id: "call-history",
        tool_name: "filesystem", operation: "删除文件", arguments: { path: "D:\\outside.txt" },
        reason: "删除操作需要临时授权", requested_mode: "danger-full-access",
        fingerprint: "fingerprint-history", state: "pending", created_at: "2026-09-03T10:00:00+08:00",
      },
    }) } as MessageEvent);
  });
  expect(screen.getByLabelText("待处理权限审批")).toBeVisible();

  window.history.pushState({}, "", "/chat/history-target");
  act(() => window.dispatchEvent(new PopStateEvent("popstate")));

  await waitFor(() => expect(socket.sent.some((frame) => (
    frame.type === "approval.decide"
    && frame.session_id === "web:history-approval"
    && frame.approval_id === "approval-history"
    && frame.decision === "rejected"
  ))).toBe(true));
});

it("工作区列表加载不到关联目录时仍显示原有会话", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/api/chat/sessions?page=")) {
      return { ok: true, json: async () => ({ items: [{
        key: "web:orphaned-workspace", title: "保留的会话", first_message_content: "", message_count: 1,
        created_at: "2026-09-03T10:00:00+08:00", updated_at: "2026-09-03T10:00:00+08:00",
        workspace_id: "missing-workspace", workspace_title: "已丢失工程", workspace_path: "D:/missing/project",
        workspace_valid: false, sandbox_mode: "read-only",
      }], total: 1 }) } as Response;
    }
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));

  render(<App />);

  expect(await screen.findByText("已丢失工程")).toBeVisible();
  expect(screen.getByRole("button", { name: "保留的会话" })).toBeVisible();
});

it("工作目录通过原生选择器注册且移除时明确保留磁盘文件", async () => {
  let finishPicking: ((response: Response) => void) | undefined;
  const picking = new Promise<Response>((resolve) => { finishPicking = resolve; });
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/api/chat/workspaces/pick") && init?.method === "POST") {
      return picking;
    }
    if (url.endsWith("/api/chat/workspaces") && init?.method === "POST") {
      const body = JSON.parse(String(init.body)) as { path: string; title: string };
      return { ok: true, json: async () => ({
        id: "workspace-added", canonical_path: body.path, title: body.title,
        created_at: "2026-09-03T10:00:00+08:00", updated_at: "2026-09-03T10:00:00+08:00", valid: true,
      }) } as Response;
    }
    if (url.includes("/api/chat/workspaces/workspace-added") && init?.method === "DELETE") {
      return { ok: true } as Response;
    }
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));
  render(<App />);
  await screen.findByText("已连接");

  fireEvent.click(screen.getByRole("button", { name: "添加工作目录" }));
  fireEvent.click(screen.getByRole("button", { name: /选择 Bean 可读取和编辑的文件夹/ }));
  expect(screen.getByRole("button", { name: /选择 Bean 可读取和编辑的文件夹/ })).toBeDisabled();
  expect(screen.queryByText(/正在打开文件夹选择器/)).not.toBeInTheDocument();
  await act(async () => {
    finishPicking?.({ ok: true, json: async () => ({ path: "D:\\code\\bean" }) } as Response);
    await picking;
  });
  await screen.findByText("D:\\code\\bean");
  fireEvent.change(screen.getByLabelText(/显示名称/), { target: { value: "Bean 工程" } });
  fireEvent.click(screen.getByRole("button", { name: "添加" }));
  expect(await screen.findByText("Bean 工程")).toBeVisible();

  fireEvent.click(screen.getByRole("button", { name: "打开工作目录“Bean 工程”的菜单" }));
  fireEvent.click(screen.getByRole("menuitem", { name: "移除工作目录" }));
  expect(screen.getByText(/磁盘上的目录和文件不会被删除/)).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "确认移除" }));
  await waitFor(() => expect(screen.queryByText("Bean 工程")).not.toBeInTheDocument());
});

it("中断消息只显示状态标签，不渲染持久化占位正文", async () => {
  window.history.replaceState({}, "", "/chat/interrupted");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/messages")) {
      return { ok: true, json: async () => ({ items: [
        {
          id: "web:interrupted:0",
          seq: 0,
          role: "user",
          content: "hello",
          status: "interrupted",
          turn_id: "turn-interrupted",
          timestamp: "2026-08-01T16:10:00+08:00",
        },
        {
          id: "web:interrupted:1",
          seq: 1,
          role: "assistant",
          content: "[用户已停止生成]",
          interrupted_display_content: "partial reply",
          interrupted_display_reasoning: "partial thinking",
          interrupted_thinking_status: "interrupted",
          tool_chain: [{ calls: [{
            call_id: "call-running", name: "shell", status: "interrupted", result: "",
          }] }],
          status: "interrupted",
          turn_id: "turn-interrupted",
          timestamp: "2026-08-01T16:10:01+08:00",
        },
      ] }) } as Response;
    }
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));

  render(<App />);

  expect(await screen.findByText("hello", { selector: ".user-text" })).toBeVisible();
  expect(screen.getByText("partial reply")).toBeVisible();
  const stoppedLabels = screen.getAllByText("已停止");
  expect(stoppedLabels).toHaveLength(2);
  fireEvent.click(stoppedLabels.find((label) => label.closest("button"))!.closest("button")!);
  fireEvent.click(screen.getByRole("button", { name: /思考已停止/ }));
  expect(screen.getByText("partial thinking")).toBeVisible();
  expect(screen.queryByText("[用户已停止生成]")).not.toBeInTheDocument();
});

it("消息悬浮展示时间和操作，完整回答固定显示复制按钮", async () => {
  window.history.replaceState({}, "", "/chat/message-chrome");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    if (String(input).includes("/messages")) {
      return { ok: true, json: async () => ({ items: [
        {
          id: "web:chrome:0",
          seq: 0,
          role: "user",
          content: "检查消息操作区",
          turn_id: "turn-chrome",
          timestamp: "2026-08-18T16:31:00+08:00",
        },
        {
          id: "web:chrome:1",
          seq: 1,
          role: "assistant",
          content: "这是完整回答",
          turn_id: "turn-chrome",
          timestamp: "2026-08-18T16:31:19+08:00",
          metadata: { duration_ms: 19000 },
        },
      ], total: 2 }) } as Response;
    }
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));

  render(<App />);

  const userArticle = (await screen.findByText("检查消息操作区", { selector: ".user-text" })).closest("article");
  const assistantArticle = screen.getByText("这是完整回答").closest("article");
  expect(userArticle).toHaveClass("user-message");
  expect(assistantArticle).toHaveClass("assistant-message");
  expect(assistantArticle).not.toBeNull();
  expect(within(assistantArticle!).getByRole("button", { name: "复制回答" })).toBeVisible();

  fireEvent.mouseEnter(userArticle!);
  expect(within(userArticle!).getByRole("button", { name: "复制问题" })).toBeVisible();
  expect(within(userArticle!).getByRole("time")).toBeInTheDocument();
  fireEvent.mouseEnter(assistantArticle!);
  expect(within(assistantArticle!).getByText(/用时19秒/)).toBeInTheDocument();

  fireEvent.click(within(assistantArticle!).getByRole("button", { name: "复制回答" }));
  await waitFor(() => expect(navigator.clipboard.writeText).toHaveBeenCalledWith("这是完整回答"));
});

it("运行中新会话收到标题更新后替换侧栏占位", async () => {
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const input = screen.getByPlaceholderText("输入消息，或附加文本与图片");
  fireEvent.change(input, { target: { value: "标题问题" } });
  fireEvent.click(screen.getByRole("button", { name: "发送" }));
  await waitFor(() => expect(socket.sent.some((frame) => frame.type === "message.send")).toBe(true));
  await waitFor(() => expect(localStorage.getItem("beanagent.session_id")).toBe("web:component"));

  socket.onmessage?.({ data: JSON.stringify({
    type: "session.updated",
    session: {
      key: "web:component",
      title: "标题问题",
      first_message_content: "",
      message_count: 0,
      created_at: "2026-07-30T12:00:00+08:00",
      updated_at: "2026-07-30T12:00:00+08:00",
    },
  }) } as MessageEvent);

  await waitFor(() => expect(screen.getAllByRole("button", { name: "标题问题" }).length).toBeGreaterThanOrEqual(1));
});

it("刷新已有会话时显示骨架并通过消息接口恢复运行中 turn", async () => {
  localStorage.setItem("beanagent.session_id", "web:component");
  sessionStorage.setItem("beanagent.running_draft:web:component", JSON.stringify({
    version: 1,
    sessionId: "web:component",
    activeTurnId: "stale-turn",
    turnState: { status: "running", queuePosition: null, turnId: "stale-turn", requestId: "stale" },
    messages: [{ id: "stale-turn", role: "assistant", content: "stale cache", thinking: "", media: [], tools: [], turnId: "stale-turn", streaming: true }],
    savedAt: Date.now(),
  }));
  let resolveMessages: (response: Response) => void = () => {};
  const delayedMessages = new Promise<Response>((resolve) => { resolveMessages = resolve; });
  vi.mocked(fetch).mockImplementation(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/messages")) return delayedMessages;
    if (url.includes("/api/chat/sessions?page=")) {
      return { ok: true, json: async () => ({ items: [{
        key: "web:component",
        title: "restored title",
        first_message_content: "",
        message_count: 0,
        created_at: "2026-07-30T12:00:00+08:00",
        updated_at: "2026-07-30T12:00:00+08:00",
      }], total: 1 }) } as Response;
    }
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  });

  const { container } = render(<App />);

  expect(container.querySelector(".conversation-skeleton")).not.toBeNull();
  expect(screen.queryByText("stale cache")).not.toBeInTheDocument();
  expect(screen.queryByText("正在恢复会话")).not.toBeInTheDocument();
  expect(window.location.pathname).toBe("/chat/component");

  resolveMessages({ ok: true, json: async () => ({
    items: [
      { id: "running:user:turn-restored", role: "user", content: "fresh question", turn_id: "turn-restored", tool_chain: [], timestamp: "2026-07-30T12:00:00+08:00", metadata: { running: true } },
      { id: "running:assistant:turn-restored", role: "assistant", content: "fresh partial", reasoning_content: "fresh thinking", turn_id: "turn-restored", tool_chain: [{ calls: [{ call_id: "call-1", name: "read_file", status: "running", arguments: {}, result: "" }] }], timestamp: "2026-07-30T12:00:01+08:00", metadata: { running: true } },
    ],
    total: 0,
    has_more: false,
    next_before_seq: null,
  }) } as Response);

  expect(await screen.findByText("fresh question", { selector: ".user-text" })).toBeVisible();
  expect(screen.getByText("fresh partial")).toBeVisible();
  expect(screen.queryByText("fresh thinking")).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: /^思考$/ }));
  expect(screen.getByText("fresh thinking")).toBeVisible();
  expect(screen.getByText("read_file")).toBeVisible();
  expect(container.querySelector(".conversation-skeleton")).toBeNull();
  await waitFor(() => expect(FakeWebSocket.instances[0].sent.some((frame) => (
    frame.type === "session.subscribe" && frame.session_id === "web:component"
  ))).toBe(true));
  expect(vi.mocked(fetch).mock.calls.some(([input]) => String(input).endsWith("/api/chat/sessions/web%3Acomponent/messages"))).toBe(true);
});

it("点击未加载的全局轮次导航时按 seq 加载正文窗口", async () => {
  localStorage.setItem("beanagent.session_id", "web:component");
  let latestMessageRequests = 0;
  let resolveLatestMessageRequest!: (response: Response) => void;
  const latestMessageRequest = new Promise<Response>((resolve) => {
    resolveLatestMessageRequest = resolve;
  });
  vi.mocked(fetch).mockImplementation(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/api/chat/sessions?page=")) {
      return { ok: true, json: async () => ({ items: [{
        key: "web:component",
        title: "global turns",
        first_message_content: "",
        message_count: 122,
        created_at: "2026-07-30T12:00:00+08:00",
        updated_at: "2026-07-30T12:00:00+08:00",
      }], total: 1 }) } as Response;
    }
    if (url.endsWith("/api/chat/sessions/web%3Acomponent/turns")) {
      return { ok: true, json: async () => ({ items: [
        { id: "turn-old", seq: 40, turn_index: 21, question: "old question", preview: "old question", timestamp: "2026-07-30T10:00:00+08:00" },
        { id: "turn-new", seq: 120, turn_index: 61, question: "new question", preview: "new question", timestamp: "2026-07-30T12:00:00+08:00" },
      ] }) } as Response;
    }
    if (url.endsWith("/api/chat/sessions/web%3Acomponent/messages")) {
      latestMessageRequests += 1;
      if (latestMessageRequests === 3) {
        return latestMessageRequest;
      }
      return { ok: true, json: async () => ({
        items: [
          { id: "web:component:120", seq: 120, role: "user", content: "new question", turn_id: "turn-new", timestamp: "2026-07-30T12:00:00+08:00" },
          { id: "web:component:121", seq: 121, role: "assistant", content: "new answer", turn_id: "turn-new", timestamp: "2026-07-30T12:00:01+08:00" },
        ],
        has_more: true,
        next_before_seq: 120,
      }) } as Response;
    }
    if (url.includes("/api/chat/sessions/web%3Acomponent/messages/around")) {
      if (url.includes("anchor_seq=42")) {
        return { ok: true, json: async () => ({
          items: [
            { id: "web:component:42", seq: 42, role: "user", content: "next question", turn_id: "turn-next", timestamp: "2026-07-30T10:01:00+08:00" },
            { id: "web:component:43", seq: 43, role: "assistant", content: "next answer", turn_id: "turn-next", timestamp: "2026-07-30T10:01:01+08:00" },
          ],
          has_before: true,
          has_after: true,
          next_before_seq: 42,
        }) } as Response;
      }
      return { ok: true, json: async () => ({
        items: [
          { id: "web:component:40", seq: 40, role: "user", content: "old question", turn_id: "turn-old", timestamp: "2026-07-30T10:00:00+08:00" },
          { id: "web:component:41", seq: 41, role: "assistant", content: "old answer", turn_id: "turn-old", timestamp: "2026-07-30T10:00:01+08:00" },
        ],
        has_before: false,
        has_after: true,
        next_before_seq: null,
      }) } as Response;
    }
    if (url.includes("/notifications")) return { ok: true, json: async () => ({ items: [{
      id: "reminder-outside-window",
      content: "window outside reminder",
      source: "scheduled_reminder",
      source_id: "reminder-1",
      scheduled_at: "2026-07-30T09:00:00+08:00",
      generated_at: "2026-07-30T09:00:00+08:00",
      status: "delivered",
      recurring: false,
    }] }) } as Response;
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  });

  render(<App />);

  expect(await screen.findByText("new question", { selector: ".user-text" })).toBeVisible();
  expect(screen.getByTitle("old question")).toHaveTextContent("21");
  expect(screen.getByTitle("new question")).toHaveTextContent("61");

  fireEvent.click(screen.getByTitle("old question"));

  expect(await screen.findByRole("button", { name: "回到最新消息" })).toBeVisible();
  expect(await screen.findByText("old question", { selector: ".user-text" })).toBeVisible();
  expect(screen.getByText("old answer")).toBeVisible();
  expect(screen.queryByText("new question", { selector: ".user-text" })).not.toBeInTheDocument();
  await waitFor(() => expect(
    document.querySelector<HTMLElement>(".conversation-scroll")?.scrollTo,
  ).toHaveBeenCalled());
  expect(vi.mocked(fetch).mock.calls.some(([input]) => (
    String(input).endsWith("/api/chat/sessions/web%3Acomponent/messages/around?anchor_seq=20&limit=60")
  ))).toBe(true);

  fireEvent.click(screen.getByRole("button", { name: "回到最新消息" }));

  expect(await screen.findByText("new question", { selector: ".user-text" })).toBeVisible();
  expect(screen.queryByText("old question", { selector: ".user-text" })).not.toBeInTheDocument();
  expect(vi.mocked(fetch).mock.calls.filter(([input]) => (
    String(input).endsWith("/api/chat/sessions/web%3Acomponent/messages")
  ))).toHaveLength(2);

  fireEvent.click(screen.getByTitle("old question"));
  expect(await screen.findByText("old question", { selector: ".user-text" })).toBeVisible();

  const scroller = document.querySelector<HTMLElement>(".conversation-scroll")!;
  Object.defineProperties(scroller, {
    clientHeight: { configurable: true, value: 600 },
    scrollHeight: { configurable: true, value: 1200 },
    scrollTop: { configurable: true, writable: true, value: 600 },
  });
  fireEvent.scroll(scroller);

  expect(await screen.findByText("next question", { selector: ".user-text" })).toBeVisible();
  expect(screen.getByRole("button", { name: "回到最新消息" })).toBeVisible();
  expect(vi.mocked(fetch).mock.calls.some(([input]) => (
    String(input).endsWith("/api/chat/sessions/web%3Acomponent/messages/around?anchor_seq=42&limit=60")
  ))).toBe(true);

  const input = screen.getByPlaceholderText("输入消息，或附加文本与图片");
  fireEvent.change(input, { target: { value: "send from history window" } });
  fireEvent.click(screen.getByRole("button", { name: "发送" }));

  await waitFor(() => expect(FakeWebSocket.instances[0].sent.some((frame) => (
    frame.type === "message.send" && frame.text === "send from history window"
  ))).toBe(true));
  const sent = FakeWebSocket.instances[0].sent.find((frame) => (
    frame.type === "message.send" && frame.text === "send from history window"
  ));
  await act(async () => {
    FakeWebSocket.instances[0].onmessage?.({ data: JSON.stringify({
      type: "turn.started",
      request_id: sent?.request_id,
      session_id: "web:component",
      turn_id: "turn-sent",
    }) } as MessageEvent);
    resolveLatestMessageRequest({ ok: true, json: async () => ({
      items: [
        { id: "web:component:120", seq: 120, role: "user", content: "new question", turn_id: "turn-new", timestamp: "2026-07-30T12:00:00+08:00" },
        { id: "web:component:121", seq: 121, role: "assistant", content: "new answer", turn_id: "turn-new", timestamp: "2026-07-30T12:00:01+08:00" },
      ],
      has_more: true,
      next_before_seq: 120,
    }) } as Response);
    await latestMessageRequest;
  });
  expect(await screen.findByText("send from history window", { selector: ".user-text" })).toBeVisible();
  expect(screen.getAllByText("send from history window", { selector: ".user-text" })).toHaveLength(1);
  expect(screen.queryByText("old question", { selector: ".user-text" })).not.toBeInTheDocument();
  expect(vi.mocked(fetch).mock.calls.filter(([request]) => (
    String(request).endsWith("/api/chat/sessions/web%3Acomponent/messages")
  ))).toHaveLength(3);
});

it("滚动到正文窗口顶部时继续加载更早消息", async () => {
  localStorage.setItem("beanagent.session_id", "web:component");
  vi.mocked(fetch).mockImplementation(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/api/chat/sessions?page=")) {
      return { ok: true, json: async () => ({ items: [{
        key: "web:component",
        title: "paged turns",
        first_message_content: "",
        message_count: 64,
        created_at: "2026-07-30T12:00:00+08:00",
        updated_at: "2026-07-30T12:00:00+08:00",
      }], total: 1 }) } as Response;
    }
    if (url.endsWith("/api/chat/sessions/web%3Acomponent/turns")) {
      return { ok: true, json: async () => ({ items: [
        { id: "turn-old", seq: 58, turn_index: 30, question: "older question", preview: "older question", timestamp: "2026-07-30T10:00:00+08:00" },
        { id: "turn-current", seq: 60, turn_index: 31, question: "current question", preview: "current question", timestamp: "2026-07-30T12:00:00+08:00" },
      ] }) } as Response;
    }
    if (url.endsWith("/api/chat/sessions/web%3Acomponent/messages")) {
      return { ok: true, json: async () => ({
        items: [
          { id: "web:component:60", seq: 60, role: "user", content: "current question", turn_id: "turn-current", timestamp: "2026-07-30T12:00:00+08:00" },
        ],
        has_more: true,
        next_before_seq: 60,
      }) } as Response;
    }
    if (url.includes("/api/chat/sessions/web%3Acomponent/messages/older")) {
      if (url.includes("before_seq=58")) {
        return { ok: true, json: async () => ({
          items: [
            { id: "web:component:56", seq: 56, role: "user", content: "oldest question", turn_id: "turn-oldest", timestamp: "2026-07-30T09:00:00+08:00" },
            { id: "web:component:57", seq: 57, role: "assistant", content: "oldest answer", turn_id: "turn-oldest", timestamp: "2026-07-30T09:00:01+08:00" },
          ],
          has_more: false,
          next_before_seq: null,
        }) } as Response;
      }
      return { ok: true, json: async () => ({
        items: [
          { id: "web:component:58", seq: 58, role: "user", content: "older question", turn_id: "turn-old", timestamp: "2026-07-30T10:00:00+08:00" },
          { id: "web:component:59", seq: 59, role: "assistant", content: "older answer", turn_id: "turn-old", timestamp: "2026-07-30T10:00:01+08:00" },
        ],
        has_more: true,
        next_before_seq: 58,
      }) } as Response;
    }
    if (url.includes("/notifications")) return { ok: true, json: async () => ({ items: [{
      id: "reminder-outside-window",
      content: "window outside reminder",
      source: "scheduled_reminder",
      source_id: "reminder-1",
      scheduled_at: "2026-07-30T09:00:00+08:00",
      generated_at: "2026-07-30T09:00:00+08:00",
      status: "delivered",
      recurring: false,
    }] }) } as Response;
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  });

  render(<App />);

  expect(await screen.findByText("current question", { selector: ".user-text" })).toBeVisible();
  expect(screen.queryByText("window outside reminder")).not.toBeInTheDocument();
  const scroller = document.querySelector<HTMLElement>(".conversation-scroll")!;
  Object.defineProperties(scroller, {
    clientHeight: { configurable: true, value: 600 },
    scrollHeight: {
      configurable: true,
      get: () => screen.queryByText("older question", { selector: ".user-text" }) ? 2400 : 1200,
    },
    scrollTop: { configurable: true, writable: true, value: 0 },
  });
  vi.mocked(scroller.scrollTo).mockClear();
  fireEvent.scroll(scroller);

  expect(await screen.findByText("older question", { selector: ".user-text" })).toBeVisible();
  expect(screen.getByText("older answer")).toBeVisible();
  await act(async () => {
    await new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
  });
  expect(vi.mocked(scroller.scrollTo).mock.calls.some(([options]) => (
    typeof options === "object" && options !== null && Number((options as ScrollToOptions).top) > 0
  ))).toBe(true);

  await act(async () => { await new Promise<void>((resolve) => setTimeout(resolve, 0)); });
  scroller.scrollTop = 0;
  vi.mocked(scroller.scrollTo).mockClear();
  fireEvent.scroll(scroller);

  expect(await screen.findByText("oldest question", { selector: ".user-text" })).toBeVisible();
  expect(vi.mocked(scroller.scrollTo).mock.calls.some(([options]) => (
    typeof options === "object" && options !== null && Number((options as ScrollToOptions).top) > 0
  ))).toBe(true);
  expect(screen.getByText("window outside reminder")).toBeVisible();
  expect(vi.mocked(fetch).mock.calls.some(([input]) => (
    String(input).endsWith("/api/chat/sessions/web%3Acomponent/messages/older?before_seq=60&limit=60")
  ))).toBe(true);
});

it("将晚于最新正文窗口的提醒插入末尾", async () => {
  localStorage.setItem("beanagent.session_id", "web:component");
  vi.mocked(fetch).mockImplementation(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/api/chat/sessions?page=")) {
      return { ok: true, json: async () => ({ items: [{
        key: "web:component",
        title: "notification after window",
        first_message_content: "",
        message_count: 2,
        created_at: "2026-07-30T23:00:00+08:00",
        updated_at: "2026-07-30T23:56:00+08:00",
      }], total: 1 }) } as Response;
    }
    if (url.endsWith("/api/chat/sessions/web%3Acomponent/turns")) {
      return { ok: true, json: async () => ({ items: [] }) } as Response;
    }
    if (url.endsWith("/api/chat/sessions/web%3Acomponent/messages")) {
      return { ok: true, json: async () => ({
        items: [
          { id: "web:component:291", seq: 291, role: "user", content: "晚安", turn_id: "turn-last", timestamp: "2026-07-30T23:56:00+08:00" },
          { id: "web:component:292", seq: 292, role: "assistant", content: "明天见", turn_id: "turn-last", timestamp: "2026-07-30T23:56:01+08:00" },
        ],
        has_more: false,
        next_before_seq: null,
      }) } as Response;
    }
    if (url.includes("/notifications")) return { ok: true, json: async () => ({ items: [{
      id: "morning-news",
      content: "今日 AI 圈早报",
      source: "scheduled_soft",
      source_id: "job-news",
      scheduled_at: "2026-07-31T10:00:00+08:00",
      generated_at: "2026-07-31T10:03:41+08:00",
      status: "delivered",
      recurring: true,
    }] }) } as Response;
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  });

  render(<App />);

  expect(await screen.findByText("晚安", { selector: ".user-text" })).toBeVisible();
  expect(screen.getByText("明天见")).toBeVisible();
  expect(screen.getByText("今日 AI 圈早报")).toBeVisible();
});

it("非连续正文窗口只插入已加载区间内的提醒", async () => {
  localStorage.setItem("beanagent.session_id", "web:component");
  vi.mocked(fetch).mockImplementation(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/api/chat/sessions?page=")) {
      return { ok: true, json: async () => ({ items: [{
        key: "web:component",
        title: "split windows",
        first_message_content: "",
        message_count: 122,
        created_at: "2026-07-30T08:00:00+08:00",
        updated_at: "2026-07-30T12:00:00+08:00",
      }], total: 1 }) } as Response;
    }
    if (url.endsWith("/api/chat/sessions/web%3Acomponent/turns")) {
      return { ok: true, json: async () => ({ items: [
        { id: "turn-old", seq: 0, turn_index: 1, question: "old anchor", preview: "old anchor", timestamp: "2026-07-30T08:00:00+08:00" },
        { id: "turn-new", seq: 120, turn_index: 61, question: "new anchor", preview: "new anchor", timestamp: "2026-07-30T12:00:00+08:00" },
      ] }) } as Response;
    }
    if (url.endsWith("/api/chat/sessions/web%3Acomponent/messages")) {
      return { ok: true, json: async () => ({
        items: [
          { id: "web:component:120", seq: 120, role: "user", content: "new anchor", turn_id: "turn-new", timestamp: "2026-07-30T12:00:00+08:00" },
          { id: "web:component:121", seq: 121, role: "assistant", content: "new answer", turn_id: "turn-new", timestamp: "2026-07-30T12:00:01+08:00" },
        ],
        has_more: true,
        next_before_seq: 120,
      }) } as Response;
    }
    if (url.includes("/api/chat/sessions/web%3Acomponent/messages/around")) {
      return { ok: true, json: async () => ({
        items: [
          { id: "web:component:0", seq: 0, role: "user", content: "old anchor", turn_id: "turn-old", timestamp: "2026-07-30T08:00:00+08:00" },
          { id: "web:component:1", seq: 1, role: "assistant", content: "old answer", turn_id: "turn-old", timestamp: "2026-07-30T08:00:01+08:00" },
        ],
        has_before: false,
        has_after: true,
        next_before_seq: null,
      }) } as Response;
    }
    if (url.includes("/notifications")) return { ok: true, json: async () => ({ items: [
      {
        id: "old-window-notice",
        content: "旧窗口提醒",
        source: "scheduled_reminder",
        source_id: "job-old",
        scheduled_at: "2026-07-30T08:00:00+08:00",
        generated_at: "2026-07-30T08:00:00+08:00",
        status: "delivered",
        recurring: false,
      },
      {
        id: "gap-notice",
        content: "中间未加载提醒",
        source: "scheduled_reminder",
        source_id: "job-gap",
        scheduled_at: "2026-07-30T10:00:00+08:00",
        generated_at: "2026-07-30T10:00:00+08:00",
        status: "delivered",
        recurring: false,
      },
      {
        id: "tail-notice",
        content: "尾部之后提醒",
        source: "scheduled_soft",
        source_id: "job-tail",
        scheduled_at: "2026-07-30T12:30:00+08:00",
        generated_at: "2026-07-30T12:30:00+08:00",
        status: "delivered",
        recurring: true,
      },
    ] }) } as Response;
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  });

  render(<App />);

  expect(await screen.findByText("new anchor", { selector: ".user-text" })).toBeVisible();
  expect(screen.getByText("尾部之后提醒")).toBeVisible();
  expect(screen.queryByText("中间未加载提醒")).not.toBeInTheDocument();

  fireEvent.click(screen.getByTitle("old anchor"));

  expect(await screen.findByText("old anchor", { selector: ".user-text" })).toBeVisible();
  expect(screen.getByText("旧窗口提醒")).toBeVisible();
  expect(screen.queryByText("尾部之后提醒")).not.toBeInTheDocument();
  expect(screen.queryByText("中间未加载提醒")).not.toBeInTheDocument();
});

it("新对话会清空其他会话中尚未发送的输入", async () => {
  render(<App />);
  await screen.findByText("已连接");
  const input = screen.getByPlaceholderText("输入消息，或附加文本与图片");
  fireEvent.change(input, { target: { value: "不应带到新会话" } });
  const attachment = new File(["draft"], "draft.txt", { type: "text/plain" });
  const fileInput = document.querySelector<HTMLInputElement>('input[type="file"]')!;
  fireEvent.change(fileInput, { target: { files: [attachment] } });
  expect(await screen.findByText("draft.txt")).toBeVisible();

  fireEvent.click(screen.getByRole("button", { name: "新对话" }));

  expect(input).toHaveValue("");
  expect(screen.queryByText("draft.txt")).not.toBeInTheDocument();
  expect(window.location.pathname).toBe("/");
});

it("延迟返回的旧会话列表不会移除正在排队的新会话", async () => {
  let resolveSessions!: (response: Response) => void;
  const delayedSessions = new Promise<Response>((resolve) => { resolveSessions = resolve; });
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    if (String(input).includes("/api/chat/sessions?page=")) return delayedSessions;
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));
  render(<App />);

  await screen.findByText("已连接");
  const input = screen.getByPlaceholderText("输入消息，或附加文本与图片");
  fireEvent.change(input, { target: { value: "等待队列的消息" } });
  fireEvent.click(screen.getByRole("button", { name: "发送" }));
  expect(await screen.findByRole("button", { name: "新对话" })).toBeVisible();

  await act(async () => {
    resolveSessions({ ok: true, json: async () => ({ items: [], total: 0 }) } as Response);
    await delayedSessions;
  });
  expect(screen.getByRole("button", { name: "新对话" })).toBeVisible();
});

it("排队时展示动态位置并允许停止取消", async () => {
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const input = screen.getByPlaceholderText("输入消息，或附加文本与图片");
  fireEvent.change(input, { target: { value: "需要排队的问题" } });
  fireEvent.click(screen.getByRole("button", { name: "发送" }));
  await waitFor(() => expect(socket.sent.some((frame) => frame.type === "message.send")).toBe(true));
  const sent = socket.sent.find((frame) => frame.type === "message.send");

  socket.onmessage?.({ data: JSON.stringify({
    type: "turn.queued",
    request_id: sent?.request_id,
    session_id: "web:component",
    position: 1,
  }) } as MessageEvent);
  expect(await screen.findByText("排队中 · 即将开始")).toBeVisible();
  expect(screen.getByRole("button", { name: "停止" })).toBeVisible();

  socket.onmessage?.({ data: JSON.stringify({
    type: "turn.queued",
    request_id: sent?.request_id,
    session_id: "web:component",
    position: 2,
  }) } as MessageEvent);
  expect(await screen.findByText("排队中 · 前面还有 1 个会话")).toBeVisible();

  fireEvent.click(screen.getByRole("button", { name: "停止" }));
  expect(socket.sent.at(-1)).toMatchObject({ type: "turn.stop", session_id: "web:component" });
});

it("切回后台运行会话时恢复用户问题流式内容和工具状态", async () => {
  let resolveComponentHistory!: (response: Response) => void;
  const delayedComponentHistory = new Promise<Response>((resolve) => { resolveComponentHistory = resolve; });
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("web%3Acomponent/messages")) return delayedComponentHistory;
    const payload = url.includes("/messages") || url.includes("/notifications")
      ? { items: [], total: 0 }
      : {
          items: [{
            key: "web:other", title: "其他会话", first_message_content: "其他会话",
            created_at: new Date().toISOString(), updated_at: new Date().toISOString(), message_count: 2,
          }],
          total: 1,
        };
    return { ok: true, json: async () => payload } as Response;
  }));
  render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  const input = screen.getByPlaceholderText("输入消息，或附加文本与图片");
  fireEvent.change(input, { target: { value: "分析当前项目" } });
  fireEvent.click(screen.getByRole("button", { name: "发送" }));
  await waitFor(() => expect(socket.sent.some((frame) => frame.type === "message.send")).toBe(true));
  const sent = socket.sent.find((frame) => frame.type === "message.send");
  await act(async () => {
    resolveComponentHistory({ ok: true, json: async () => ({ items: [], total: 0 }) } as Response);
    await delayedComponentHistory;
  });
  socket.onmessage?.({ data: JSON.stringify({
    type: "turn.queued", request_id: sent?.request_id, session_id: "web:component", position: 1,
  }) } as MessageEvent);
  fireEvent.click(await screen.findByRole("button", { name: "其他会话" }));
  await waitFor(() => expect(localStorage.getItem("beanagent.session_id")).toBe("web:other"));

  socket.onmessage?.({ data: JSON.stringify({
    type: "turn.started", request_id: sent?.request_id, session_id: "web:component", turn_id: "turn-background",
  }) } as MessageEvent);
  socket.onmessage?.({ data: JSON.stringify({
    type: "answer.delta", session_id: "web:component", turn_id: "turn-background", delta: "阶段结果",
  }) } as MessageEvent);
  socket.onmessage?.({ data: JSON.stringify({
    type: "react.tool.started", session_id: "web:component", turn_id: "turn-background",
    call_id: "call-1", tool_name: "list_dir", arguments: { path: "." },
  }) } as MessageEvent);
  socket.onmessage?.({ data: JSON.stringify({
    type: "react.tool.completed", session_id: "web:component", turn_id: "turn-background",
    call_id: "call-1", tool_name: "list_dir", status: "ok", result_preview: "agent, tests",
  }) } as MessageEvent);

  fireEvent.click(screen.getByRole("button", { name: "打开会话“新对话”" }));
  expect(await screen.findByText("分析当前项目", { selector: ".user-text" })).toBeVisible();
  expect(screen.getByText("阶段结果")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: /工作中/ }));
  const completedTools = screen.getByRole("button", { name: /list_dir.*完成/ });
  expect(completedTools).toHaveAttribute("aria-expanded", "false");
  fireEvent.click(completedTools);
  expect(screen.getByText("list_dir")).toBeVisible();
  expect(screen.queryByText("排队中 · 即将开始")).not.toBeInTheDocument();
});

it("最近会话按对话活动时间倒序且不再创建时间小组", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const payload = String(input).includes("/messages")
      ? { items: [], total: 0 }
      : {
          items: [
            { key: "web:older", first_message_content: "较早活动", created_at: "2026-06-01T10:00:00+08:00", updated_at: "2026-07-01T10:00:00+08:00", last_activity_at: "2026-06-10T10:00:00+08:00" },
            { key: "web:newer", first_message_content: "较晚活动", created_at: "2026-01-02T10:00:00+08:00", updated_at: "2026-01-02T10:00:00+08:00", last_activity_at: "2026-07-10T10:00:00+08:00" },
          ],
          total: 2,
        };
    return { ok: true, json: async () => payload } as Response;
  }));

  const { container } = render(<App />);

  const newer = await screen.findByRole("button", { name: "较晚活动" });
  const older = screen.getByRole("button", { name: "较早活动" });
  expect(newer.compareDocumentPosition(older) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(container.querySelector(".session-group-title")).toBeNull();
  expect(container.querySelector(".session-row time")).toBeNull();
});

it("最近分区保持在项目之后且会话按活动时间倒序", async () => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date("2026-07-19T18:00:00+08:00"));
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const payload = String(input).includes("/messages") ? { items: [], total: 0 } : {
      items: [
        { key: "web:today", first_message_content: "今天会话", created_at: "2026-07-19T10:00:00+08:00", updated_at: "2026-07-19T10:00:00+08:00" },
        { key: "web:yesterday", first_message_content: "昨天会话", created_at: "2026-07-18T10:00:00+08:00", updated_at: "2026-07-18T10:00:00+08:00" },
      ],
      total: 2,
    };
    return { ok: true, json: async () => payload } as Response;
  }));

  render(<App />);

  const today = await screen.findByRole("button", { name: "今天会话" });
  const yesterday = screen.getByRole("button", { name: "昨天会话" });
  expect(today.compareDocumentPosition(yesterday) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(screen.getByRole("heading", { name: "最近" })).toBeVisible();
  vi.useRealTimers();
});

it("侧栏按置顶项目、普通项目和最近的固定规则排序", async () => {
  const session = (
    key: string,
    title: string,
    workspaceId: string | null,
    activity: string,
    pinnedAt: string | null = null,
  ) => ({
    key,
    title,
    created_at: activity,
    updated_at: activity,
    last_activity_at: activity,
    pinned_at: pinnedAt,
    message_count: 1,
    first_message_content: title,
    workspace_id: workspaceId,
  });
  const workspace = (
    id: string,
    title: string,
    createdAt: string,
    pinnedAt: string | null = null,
  ) => ({
    id,
    title,
    canonical_path: `D:/projects/${id}`,
    created_at: createdAt,
    updated_at: createdAt,
    pinned_at: pinnedAt,
    valid: true,
  });
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/api/chat/workspaces")) {
      return { ok: true, json: async () => ({ items: [
        workspace("project-old", "旧项目", "2026-01-01T10:00:00+08:00"),
        workspace("pinned-later", "后置顶", "2026-04-01T10:00:00+08:00", "2026-07-02T10:00:00+08:00"),
        workspace("project-new", "新项目", "2026-06-01T10:00:00+08:00"),
        workspace("pinned-first", "先置顶", "2026-03-01T10:00:00+08:00", "2026-07-01T10:00:00+08:00"),
      ] }) } as Response;
    }
    if (url.includes("/api/chat/sessions")) {
      return { ok: true, json: async () => ({ items: [
        session("web:normal-old", "普通较早", "pinned-first", "2026-05-01T10:00:00+08:00"),
        session("web:pinned-later", "后置顶会话", "pinned-first", "2026-08-01T10:00:00+08:00", "2026-07-04T10:00:00+08:00"),
        session("web:recent", "最近会话", null, "2026-08-03T10:00:00+08:00"),
        session("web:normal-new", "普通较新", "pinned-first", "2026-06-01T10:00:00+08:00"),
        session("web:pinned-first", "先置顶会话", "pinned-first", "2026-04-01T10:00:00+08:00", "2026-07-03T10:00:00+08:00"),
      ], total: 5 }) } as Response;
    }
    return { ok: true, json: async () => ({ items: [] }) } as Response;
  }));

  const { container } = render(<App />);
  await screen.findByText("最近会话");

  expect([...container.querySelectorAll(".sidebar-section-label")].map((node) => node.textContent)).toEqual([
    "置顶", "项目", "最近",
  ]);
  expect([...container.querySelectorAll("[data-workspace-id]")].map((node) => node.getAttribute("data-workspace-id"))).toEqual([
    "pinned-first", "pinned-later", "project-new", "project-old", "none",
  ]);
  const pinnedProject = container.querySelector('[data-workspace-id="pinned-first"]');
  expect(pinnedProject).not.toBeNull();
  expect([...pinnedProject!.querySelectorAll(".session-row-select")].map((node) => node.textContent)).toEqual([
    "先置顶会话", "后置顶会话", "普通较新", "普通较早",
  ]);
});

it("通过会话菜单重命名且不触发会话切换", async () => {
  window.history.replaceState({}, "", "/chat/rename");
  let renamed = false;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (init?.method === "PATCH") {
      renamed = true;
      return { ok: true, json: async () => ({ key: "web:rename", title: "新标题" }) } as Response;
    }
    const payload = url.includes("/messages") ? { items: [], total: 0 } : {
      items: [{ key: "web:rename", first_message_content: "原始标题", title: renamed ? "新标题" : "", created_at: new Date().toISOString(), updated_at: new Date().toISOString() }],
      total: 1,
    };
    return { ok: true, json: async () => payload } as Response;
  }));

  render(<App />);
  // 等待侧栏会话标题出现（顶栏可能也显示同名标题）
  const sidebarTitle = await screen.findByText("原始标题", { selector: ".session-row-select span" });
  expect(sidebarTitle).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: /打开会话.*原始标题.*的菜单/ }));
  fireEvent.click(screen.getByRole("menuitem", { name: "重命名" }));
  const input = screen.getByRole("textbox", { name: "会话标题" });
  fireEvent.change(input, { target: { value: "新标题" } });
  fireEvent.keyDown(input, { key: "Enter" });

  // 重命名后侧栏和顶栏都会显示新标题
  const newTitleElements = await screen.findAllByText("新标题");
  expect(newTitleElements.length).toBeGreaterThanOrEqual(1);
  expect(fetch).toHaveBeenCalledWith(
    "/api/chat/sessions/web%3Arename",
    expect.objectContaining({ method: "PATCH" }),
  );
});

it("点击会话菜单外部会关闭菜单", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: true,
    json: async () => ({
      items: [{ key: "web:menu", first_message_content: "菜单会话", created_at: new Date().toISOString(), updated_at: new Date().toISOString() }],
    }),
  }) as Response));

  render(<App />);
  await screen.findByText("菜单会话");
  fireEvent.click(screen.getByRole("button", { name: "打开会话“菜单会话”的菜单" }));
  expect(screen.getByRole("menu")).toBeVisible();
  fireEvent.pointerDown(screen.getByRole("main"));
  expect(screen.queryByRole("menu")).not.toBeInTheDocument();
});

it("重命名失焦后保存并收起输入框", async () => {
  let renamed = false;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (init?.method === "PATCH") {
      renamed = true;
      return { ok: true, json: async () => ({ key: "web:blur", title: "失焦标题" }) } as Response;
    }
    const payload = String(input).includes("/messages") ? { items: [] } : {
      items: [{ key: "web:blur", first_message_content: "原始会话", title: renamed ? "失焦标题" : "", created_at: new Date().toISOString(), updated_at: new Date().toISOString() }],
    };
    return { ok: true, json: async () => payload } as Response;
  }));

  render(<App />);
  await screen.findByText("原始会话");
  fireEvent.click(screen.getByRole("button", { name: "打开会话“原始会话”的菜单" }));
  fireEvent.click(screen.getByRole("menuitem", { name: "重命名" }));
  fireEvent.change(screen.getByRole("textbox", { name: "会话标题" }), { target: { value: "失焦标题" } });
  fireEvent.blur(screen.getByRole("textbox", { name: "会话标题" }));

  expect(await screen.findByText("失焦标题")).toBeVisible();
  expect(screen.queryByRole("textbox", { name: "会话标题" })).not.toBeInTheDocument();
});

it("会话列表不重复展示日期且聊天输入框始终存在", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: true,
    json: async () => ({
      items: [{ key: "web:no-date", first_message_content: "无日期会话", created_at: new Date().toISOString(), updated_at: new Date().toISOString() }],
    }),
  }) as Response));

  const { container } = render(<App />);
  await screen.findByText("无日期会话");
  expect(container.querySelector(".session-row time")).toBeNull();
  expect(screen.getByPlaceholderText("输入消息，或附加文本与图片")).toBeVisible();
});

it("点击删除确认框外部会关闭确认框", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: true,
    json: async () => ({
      items: [{ key: "web:dialog", first_message_content: "删除弹窗", created_at: new Date().toISOString(), updated_at: new Date().toISOString() }],
    }),
  }) as Response));

  const { container } = render(<App />);
  await screen.findByText("删除弹窗");
  fireEvent.click(screen.getByRole("button", { name: "打开会话“删除弹窗”的菜单" }));
  fireEvent.click(screen.getByRole("menuitem", { name: "删除" }));
  expect(screen.getByRole("dialog")).toBeVisible();
  const overlay = document.querySelector<HTMLElement>(".dialog-overlay");
  expect(overlay).not.toBeNull();
  fireEvent.pointerDown(overlay!);
  fireEvent.click(overlay!);
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  expect(container.querySelector(".composer textarea")).toBeVisible();
});

it("删除当前会话后复用新建流程并回到空白会话", async () => {
  window.history.replaceState({}, "", "/chat/delete");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (init?.method === "DELETE") return { ok: true, status: 204 } as Response;
    const payload = url.includes("web%3Adelete/messages") ? {
      items: [{ id: "web:delete:0", role: "user", content: "即将删除", tool_chain: [] }],
    } : url.includes("/messages") ? { items: [] } : {
      items: [{ key: "web:delete", first_message_content: "即将删除", created_at: new Date().toISOString(), updated_at: new Date().toISOString() }],
    };
    return { ok: true, json: async () => payload } as Response;
  }));

  render(<App />);
  await screen.findAllByText("即将删除");
  fireEvent.click(screen.getByRole("button", { name: "打开会话“即将删除”的菜单" }));
  fireEvent.click(screen.getByRole("menuitem", { name: "删除" }));
  expect(screen.getByRole("dialog")).toHaveTextContent("已沉淀的长期记忆不会随会话删除。");
  fireEvent.click(screen.getByRole("button", { name: "确认删除" }));

  await waitFor(() => expect(fetch).toHaveBeenCalledWith(
    "/api/chat/sessions/web%3Adelete",
    expect.objectContaining({ method: "DELETE" }),
  ));
  const socket = FakeWebSocket.instances[0];
  expect(socket.sent.filter((frame) => frame.type === "session.create")).toHaveLength(0);
  expect(localStorage.getItem("beanagent.session_id")).toBeNull();
  expect(window.location.pathname).toBe("/");
  expect(screen.queryAllByText("即将删除")).toHaveLength(0);
});

it("用户向上滚动后流式增量不抢回视口并可主动回到底部", async () => {
  window.history.replaceState({}, "", "/chat/scroll-lock");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const payload = String(input).includes("/messages") ? {
      items: [{
        id: "web:scroll-lock:0",
        role: "assistant",
        content: "已有的长回答",
        turn_id: "old-turn",
        tool_chain: [],
        timestamp: "2026-07-18T10:00:00+08:00",
      }],
      total: 1,
    } : { items: [], total: 0 };
    return { ok: true, json: async () => payload } as Response;
  }));

  const { container } = render(<App />);
  await screen.findByText("已有的长回答");
  const conversation = container.querySelector<HTMLElement>(".conversation-scroll");
  expect(conversation).not.toBeNull();
  Object.defineProperties(conversation!, {
    scrollHeight: { configurable: true, value: 1200 },
    clientHeight: { configurable: true, value: 400 },
    scrollTop: { configurable: true, writable: true, value: 300 },
  });
  conversation!.style.overflow = "auto";
  fireEvent.wheel(conversation!, { deltaY: -120 });
  const latestButton = await screen.findByRole("button", { name: "回到最新消息" });
  const socket = FakeWebSocket.instances[0];
  socket.onmessage?.({ data: JSON.stringify({
    type: "turn.started", request_id: "r-scroll", session_id: "web:scroll-lock",
    turn_id: "turn-scroll", content: "继续",
  }) } as MessageEvent);
  socket.onmessage?.({ data: JSON.stringify({
    type: "answer.delta", session_id: "web:scroll-lock", turn_id: "turn-scroll", delta: "新内容",
  }) } as MessageEvent);

  await screen.findByText("新内容");
  expect(conversation!.scrollTop).toBe(300);
  fireEvent.click(latestButton);
  await waitFor(() => expect(conversation!.scrollTop).toBeGreaterThan(798));
  expect(screen.queryByRole("button", { name: "回到最新消息" })).not.toBeInTheDocument();
});

it("上滑到图片区域发送消息时即使立即开始回复也定位到底部", async () => {
  window.history.replaceState({}, "", "/chat/image-scroll");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const payload = String(input).includes("/messages") ? {
      items: [{
        id: "web:image-scroll:0",
        seq: 0,
        role: "user",
        content: "查看这张图片",
        media: ["uploads/example.png"],
        turn_id: "old-turn",
        tool_chain: [],
        timestamp: "2026-08-01T10:00:00+08:00",
      }, {
        id: "web:image-scroll:1",
        seq: 1,
        role: "assistant",
        content: "图片回复",
        turn_id: "old-turn",
        tool_chain: [],
        timestamp: "2026-08-01T10:00:01+08:00",
      }],
      total: 2,
    } : { items: [], total: 0 };
    return { ok: true, json: async () => payload } as Response;
  }));

  const { container } = render(<App />);
  await screen.findByText("图片回复");
  const imagePreview = screen.getByRole("img", { name: "example.png" });
  expect(imagePreview.closest("button")).toHaveClass("image-attachment");
  const conversation = container.querySelector<HTMLElement>(".conversation-scroll")!;
  Object.defineProperties(conversation, {
    scrollHeight: { configurable: true, value: 1200 },
    clientHeight: { configurable: true, value: 400 },
    scrollTop: { configurable: true, writable: true, value: 240 },
  });
  conversation.style.overflow = "auto";
  fireEvent.wheel(conversation, { deltaY: -120 });

  const socket = FakeWebSocket.instances[0];
  const send = socket.send.bind(socket);
  socket.send = (raw: string) => {
    send(raw);
    const frame = JSON.parse(raw) as Record<string, unknown>;
    if (frame.type !== "message.send") return;
    socket.onmessage?.({ data: JSON.stringify({
      type: "turn.started",
      request_id: frame.request_id,
      session_id: "web:image-scroll",
      turn_id: "new-turn",
    }) } as MessageEvent);
  };

  fireEvent.change(screen.getByPlaceholderText("输入消息，或附加文本与图片"), {
    target: { value: "继续提问" },
  });
  fireEvent.click(screen.getByRole("button", { name: "发送" }));

  expect(await screen.findByText("继续提问", { selector: ".user-text" })).toBeVisible();
  await waitFor(() => expect(conversation.scrollTop).toBeGreaterThan(798));
});

it("点击历史会话后在目标消息渲染完成时强制回到底部", async () => {
  window.history.replaceState({}, "", "/chat/first");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const payload = url.includes("/messages") ? {
      items: [{
        id: url.includes("web%3Asecond") ? "web:second:0" : "web:first:0",
        role: "assistant",
        content: url.includes("web%3Asecond") ? "第二个会话的末尾" : "第一个会话的末尾",
        turn_id: url.includes("web%3Asecond") ? "turn-second" : "turn-first",
        tool_chain: [],
        timestamp: "2026-07-18T10:00:00+08:00",
      }],
      total: 1,
    } : {
      items: [
        { key: "web:first", first_message_content: "第一个会话", updated_at: "2026-07-18T10:00:00+08:00" },
        { key: "web:second", first_message_content: "第二个会话", updated_at: "2026-07-18T11:00:00+08:00" },
      ],
      total: 2,
    };
    return { ok: true, json: async () => payload } as Response;
  }));

  const { container } = render(<App />);
  await screen.findByText("第一个会话的末尾");
  expect(screen.getByRole("log")).toHaveClass("conversation");
  const conversation = container.querySelector<HTMLElement>(".conversation-scroll");
  expect(conversation).not.toBeNull();
  Object.defineProperties(conversation, {
    scrollHeight: { configurable: true, value: 1600 },
    clientHeight: { configurable: true, value: 400 },
    scrollTop: { configurable: true, writable: true, value: 250 },
  });
  const firstVirtualConversation = container.querySelector(".virtual-conversation");
  fireEvent.click(screen.getByRole("button", { name: "第二个会话" }));

  await screen.findByText("第二个会话的末尾");
  expect(container.querySelector(".virtual-conversation")).not.toBe(firstVirtualConversation);
  await waitFor(() => expect(conversation!.scrollTop).toBeGreaterThanOrEqual(1197));
  expect(container.querySelector(".conversation-content")).not.toBeNull();
});

it("主题支持浅色、跟随系统和深色并持久化选择", async () => {
  render(<App />);
  await screen.findByText("已连接");

  const system = screen.getByRole("button", { name: "跟随系统" });
  const dark = screen.getByRole("button", { name: "深色" });
  const light = screen.getByRole("button", { name: "浅色" });
  expect(system).toHaveAttribute("aria-pressed", "true");
  expect(document.documentElement).toHaveAttribute("data-theme", "light");

  fireEvent.click(dark);
  expect(document.documentElement).toHaveAttribute("data-theme", "dark");
  expect(localStorage.getItem("beanagent.theme")).toBe("dark");
  expect(dark).toHaveAttribute("aria-pressed", "true");

  fireEvent.click(light);
  expect(document.documentElement).toHaveAttribute("data-theme", "light");
  expect(localStorage.getItem("beanagent.theme")).toBe("light");

  fireEvent.click(system);
  systemDark = true;
  colorSchemeListener?.({ matches: true } as MediaQueryListEvent);
  await waitFor(() => expect(document.documentElement).toHaveAttribute("data-theme", "dark"));
  expect(localStorage.getItem("beanagent.theme")).toBe("system");
});

it("粗体包裹的裸链接不显示星号并可直接跳转", async () => {
  window.history.replaceState({}, "", "/chat/links");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const payload = url.includes("/messages") ? {
      items: [{
        id: "web:links:0",
        role: "assistant",
        content: "记下了，你的 GitHub 地址是 **https://github.com/longbean1016/**。",
        turn_id: "turn-links",
        tool_chain: [],
        timestamp: "2026-07-16T20:00:00+08:00",
      }],
      total: 1,
    } : { items: [], total: 0 };
    return { ok: true, json: async () => payload } as Response;
  }));

  render(<App />);

  const link = await screen.findByRole("link", { name: "https://github.com/longbean1016/" });
  expect(link).toHaveTextContent("https://github.com/longbean1016/");
  expect(screen.queryByText(/longbean1016\/\*\*/)).not.toBeInTheDocument();
  expect(link).toHaveAttribute("href", "https://github.com/longbean1016/");
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
});

it("将记忆引用渲染为编号并支持展开和复制ID", async () => {
  window.history.replaceState({}, "", "/chat/citations");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const payload = String(input).includes("/messages") ? {
      items: [{
        id: "web:citations:0",
        role: "assistant",
        content: "记得你的电脑型号。§cited:[memory_1,memory-2]§",
        turn_id: "turn-citations",
        tool_chain: [],
        timestamp: "2026-07-19T18:00:00+08:00",
      }],
      total: 1,
    } : { items: [], total: 0 };
    return { ok: true, json: async () => payload } as Response;
  }));

  const { container } = render(<App />);

  await screen.findByText("记得你的电脑型号。", { exact: false });
  expect(screen.queryByRole("link", { name: "[1]" })).not.toBeInTheDocument();
  expect(screen.getAllByText("[1]").length).toBeGreaterThan(0);
  expect(container.querySelector(".memory-citation-inline")).toHaveTextContent("[1]");
  expect(screen.queryByText(/§cited/)).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "查看引用 1" }));
  expect(screen.getAllByText("记忆 ID：")).toHaveLength(2);
  expect(screen.getByText("memory_1")).toBeVisible();
  expect(screen.getByText("memory-2")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "复制记忆ID memory_1" }));
  expect(navigator.clipboard.writeText).toHaveBeenCalledWith("memory_1");
});

it("代码复制保留原始格式并将按钮图标切换为勾选", async () => {
  window.history.replaceState({}, "", "/chat/code-copy");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const payload = String(input).includes("/messages") ? {
      items: [{
        id: "web:code-copy:0",
        role: "assistant",
        content: "```ts\nfunction demo() {\n  const ready = true;\n\n  return ready;\n}\n```",
        turn_id: "turn-code",
        tool_chain: [],
        timestamp: "2026-07-16T20:00:00+08:00",
      }],
      total: 1,
    } : { items: [], total: 0 };
    return { ok: true, json: async () => payload } as Response;
  }));

  render(<App />);

  const copy = await screen.findByRole("button", { name: "复制代码" });
  const copyIcon = copy.innerHTML;
  fireEvent.click(copy);
  await waitFor(() => expect(copy.innerHTML).not.toBe(copyIcon));
  expect(navigator.clipboard.writeText).toHaveBeenCalledWith(
    "function demo() {\n  const ready = true;\n\n  return ready;\n}\n",
  );
});

it("Mermaid fenced block 生成受限图表而不是普通代码块", async () => {
  window.history.replaceState({}, "", "/chat/mermaid-source");
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const payload = String(input).includes("/messages") ? {
      items: [{
        id: "web:mermaid-source:0",
        role: "assistant",
        content: "```mermaid\nflowchart TD\n  A[开始] --> B[完成]\n```",
        turn_id: "turn-mermaid",
        tool_chain: [],
        timestamp: "2026-07-18T10:00:00+08:00",
      }],
      total: 1,
    } : { items: [], total: 0 };
    return { ok: true, json: async () => payload } as Response;
  }));

  const { container } = render(<App />);

  await waitFor(() => expect(container.querySelector('[data-streamdown="mermaid"]')).not.toBeNull());
  expect(container.querySelector('[data-streamdown="code-block"]')).toBeNull();
  const diagramTab = screen.getByRole("button", { name: "图表" });
  const codeTab = screen.getByRole("button", { name: "代码" });
  const fullscreen = screen.getByTitle("全屏查看") as HTMLButtonElement;
  expect(diagramTab).toHaveAttribute("aria-pressed", "true");
  await waitFor(() => expect(!fullscreen.disabled || screen.queryByRole("alert") !== null).toBe(true));
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  await waitFor(() => expect(fullscreen).not.toBeDisabled());

  fireEvent.click(codeTab);
  expect(codeTab).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByText(/flowchart TD/)).toBeVisible();
  expect(fullscreen).toBeDisabled();
  fireEvent.click(screen.getByTitle("复制 Mermaid 源码"));
  expect(navigator.clipboard.writeText).toHaveBeenCalledWith("flowchart TD\n  A[开始] --> B[完成]\n");

  fireEvent.click(diagramTab);
  fireEvent.click(fullscreen);
  expect(screen.getByTitle("关闭大图")).toBeVisible();
  expect(document.body.style.overflow).toBe("hidden");
  fireEvent.click(screen.getByTitle("关闭大图"));
  expect(screen.queryByTitle("关闭大图")).not.toBeInTheDocument();
});

it("流式消息中的 Mermaid fence 闭合后允许立即查看大图", async () => {
  window.history.replaceState({}, "", "/chat/stream-mermaid");
  const { container } = render(<App />);
  await screen.findByText("已连接");
  const socket = FakeWebSocket.instances[0];
  socket.onmessage?.({ data: JSON.stringify({
    type: "turn.started", request_id: "r-mermaid", session_id: "web:stream-mermaid",
    turn_id: "turn-stream-mermaid", content: "生成流程图",
  }) } as MessageEvent);
  socket.onmessage?.({ data: JSON.stringify({
    type: "answer.delta", session_id: "web:stream-mermaid", turn_id: "turn-stream-mermaid",
    delta: "```mermaid\nflowchart TD\n  A --> B\n```",
  }) } as MessageEvent);

  await waitFor(() => expect(container.querySelector('[data-streamdown="mermaid"]')).not.toBeNull());
  await waitFor(() => expect(screen.getByTitle("全屏查看")).not.toBeDisabled());
});

it("空会话不再提供 Mermaid 流程图示例", async () => {
  render(<App />);

  await screen.findByRole("heading", { name: "今天想让 BeanAgent 帮你做什么？" });
  expect(screen.queryByText("从一个具体问题开始对话")).not.toBeInTheDocument();
  expect(screen.queryByText("画一张 Mermaid 流程图说明当前链路")).not.toBeInTheDocument();
});

it("附件选择器包含新增的代码、文档和配置格式", async () => {
  const { container } = render(<App />);
  await screen.findByText("已连接");

  const input = container.querySelector<HTMLInputElement>('input[type="file"]');
  expect(input?.accept).toContain(".java");
  expect(input?.accept).toContain(".cpp");
  expect(input?.accept).toContain(".vue");
  expect(input?.accept).toContain(".rst");
  expect(input?.accept).toContain(".graphql");
  expect(input?.accept).not.toContain(".env");
});

it("拖拽文件和粘贴图片进入统一附件队列并显示文件大小", async () => {
  const { container } = render(<App />);
  await screen.findByText("已连接");
  const composer = container.querySelector<HTMLElement>(".composer");
  const source = new File(["x".repeat(1536)], "Main.java", { type: "text/plain" });
  const image = new File(["png"], "paste.png", { type: "image/png" });

  fireEvent.dragOver(composer!, { dataTransfer: { types: ["Files"], files: [source] } });
  expect(screen.getByText("松开以添加图片或文件")).toBeVisible();
  fireEvent.drop(composer!, { dataTransfer: { types: ["Files"], files: [source] } });
  expect(screen.getByText("Main.java")).toBeVisible();
  expect(screen.getByText("1.5 KB")).toBeVisible();

  fireEvent.paste(composer!, { clipboardData: { files: [image] } });
  expect(screen.getByText("paste.png")).toBeVisible();
  expect(screen.getByText("3 B")).toBeVisible();
});

it("剪贴板只通过 DataTransferItem 暴露图片时仍可粘贴", async () => {
  const { container } = render(<App />);
  await screen.findByText("已连接");
  const composer = container.querySelector<HTMLElement>(".composer");
  const image = new File(["image"], "clipboard.png", { type: "image/png" });

  fireEvent.paste(composer!, {
    clipboardData: {
      files: [],
      items: [{ kind: "file", getAsFile: () => image }],
    },
  });

  expect(screen.getByText("clipboard.png")).toBeVisible();
});

it("文件拖到聊天页面而非精确落在输入框时仍可加入附件", async () => {
  render(<App />);
  await screen.findByText("已连接");
  const source = new File(["class Main {}"], "Main.java", { type: "text/plain" });

  fireEvent.drop(document, { dataTransfer: { types: ["Files"], files: [source] } });

  expect(screen.getByText("Main.java")).toBeVisible();
});

it("附件数量、格式和大小不符合要求时显示错误且不静默截断", async () => {
  const { container } = render(<App />);
  await screen.findByText("已连接");
  const composer = container.querySelector<HTMLElement>(".composer");
  const unsupported = new File(["PK"], "archive.zip", { type: "application/zip" });
  fireEvent.drop(composer!, { dataTransfer: { files: [unsupported] } });
  expect(screen.getByRole("alert")).toHaveTextContent("不支持的附件格式");

  const tooLarge = new File([new Uint8Array(2 * 1024 * 1024 + 1)], "large.java", { type: "text/plain" });
  fireEvent.drop(composer!, { dataTransfer: { files: [tooLarge] } });
  expect(screen.getByRole("alert")).toHaveTextContent("不能超过 2 MB");

  const files = Array.from({ length: 9 }, (_, index) => new File(["x"], `${index}.txt`, { type: "text/plain" }));
  fireEvent.drop(composer!, { dataTransfer: { files } });
  expect(screen.getByRole("alert")).toHaveTextContent("最多添加 8 个附件");
  expect(screen.queryByText("8.txt")).not.toBeInTheDocument();
});

it("ignores a stale session history response after navigating elsewhere", async () => {
  let resolveFirstHistory!: (response: Response) => void;
  const firstHistory = new Promise<Response>((resolve) => { resolveFirstHistory = resolve; });
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/api/chat/sessions?page=")) {
      return { ok: true, json: async () => ({ items: [{
        key: "web:first", title: "First session", first_message_content: "",
        created_at: "2026-08-01T09:00:00+08:00", updated_at: "2026-08-01T09:00:00+08:00", message_count: 1,
      }, {
        key: "web:second", title: "Second session", first_message_content: "",
        created_at: "2026-08-01T10:00:00+08:00", updated_at: "2026-08-01T10:00:00+08:00", message_count: 1,
      }], total: 2 }) } as Response;
    }
    if (url.endsWith("/api/chat/sessions/web%3Afirst/messages")) return firstHistory;
    if (url.endsWith("/api/chat/sessions/web%3Asecond/messages")) {
      return { ok: true, json: async () => ({ items: [{
        id: "web:second:0", seq: 0, role: "user", content: "second history", turn_id: "turn-second",
        timestamp: "2026-08-01T10:00:00+08:00",
      }], has_more: false }) } as Response;
    }
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));

  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "First session" }));
  fireEvent.click(screen.getByRole("button", { name: "Second session" }));
  expect(await screen.findByText("second history", { selector: ".user-text" })).toBeVisible();

  await act(async () => {
    resolveFirstHistory({ ok: true, json: async () => ({ items: [{
      id: "web:first:0", seq: 0, role: "user", content: "stale first history", turn_id: "turn-first",
      timestamp: "2026-08-01T09:00:00+08:00",
    }], has_more: false }) } as Response);
    await firstHistory;
  });

  expect(window.location.pathname).toBe("/chat/second");
  expect(screen.getByText("second history", { selector: ".user-text" })).toBeVisible();
  expect(screen.queryByText("stale first history", { selector: ".user-text" })).not.toBeInTheDocument();
});

it("会话模型选择器不显示停用连接和停用模型", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    if (String(input) === "/api/settings") return { ok: true, json: async () => ({
      routing_required: true,
      default_route: { connection_id: "enabled", model_id: "visible" },
      catalog: {},
      connections: [
        { id: "disabled", name: "停用连接", provider: "", base_url: "https://disabled.example/v1", has_api_key: true, enabled: false, default_adapter: "generic_openai", revision: 1, created_at: "", updated_at: "", models: [
          { connection_id: "disabled", model_id: "hidden-connection", display_name: "隐藏供应商模型", context_window: 32000, max_output_tokens: 4000, supports_tools: true, supports_vision: true, supports_reasoning: false, reasoning_options: [], adapter: "generic_openai", metadata_source: "unknown", metadata_updated_at: null, user_overrides: {}, available: true, enabled: true, revision: 1, discovered_at: "" },
        ] },
        { id: "enabled", name: "启用连接", provider: "", base_url: "https://enabled.example/v1", has_api_key: true, enabled: true, default_adapter: "generic_openai", revision: 1, created_at: "", updated_at: "", models: [
          { connection_id: "enabled", model_id: "visible", display_name: "可见模型", context_window: 128000, max_output_tokens: 8000, supports_tools: true, supports_vision: true, supports_reasoning: false, reasoning_options: [], adapter: "generic_openai", metadata_source: "unknown", metadata_updated_at: null, user_overrides: {}, available: true, enabled: true, revision: 1, discovered_at: "" },
          { connection_id: "enabled", model_id: "hidden-model", display_name: "停用模型", context_window: 64000, max_output_tokens: 4000, supports_tools: true, supports_vision: false, supports_reasoning: false, reasoning_options: [], adapter: "generic_openai", metadata_source: "unknown", metadata_updated_at: null, user_overrides: {}, available: true, enabled: false, revision: 1, discovered_at: "" },
        ] },
      ],
    }) } as Response;
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));
  render(<App />);

  await screen.findByRole("button", { name: "模型与推理：可见模型" });
  fireEvent.click(screen.getByRole("button", { name: "模型与推理：可见模型" }));
  expect(screen.getByRole("button", { name: "启用连接 / 可见模型 · 128K" })).toBeVisible();
  expect(screen.queryByText("隐藏供应商模型")).not.toBeInTheDocument();
  expect(screen.queryByText("停用模型")).not.toBeInTheDocument();
  expect(screen.queryByText("停用连接")).not.toBeInTheDocument();
});

it("失效默认路由会阻止发送", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    if (String(input) === "/api/settings") return {
      ok: true,
      json: async () => ({
        routing_required: true,
        default_route: { connection_id: "disabled", model_id: "model-a" },
        catalog: {},
        connections: [{
          id: "disabled", name: "停用连接", provider: "", base_url: "https://example.com/v1",
          has_api_key: true, enabled: false, default_adapter: "generic_openai", revision: 1,
          created_at: "", updated_at: "", models: [{
            connection_id: "disabled", model_id: "model-a", display_name: "Model A",
            context_window: 32000, max_output_tokens: 4000, supports_tools: true,
            supports_vision: false, supports_reasoning: false, reasoning_options: [],
            adapter: "generic_openai", metadata_source: "unknown", metadata_updated_at: null,
            user_overrides: {}, available: true, revision: 1, discovered_at: "",
          }],
        }],
      }),
    } as Response;
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));
  render(<App />);

  fireEvent.change(await screen.findByPlaceholderText("请先在设置中配置模型"), {
    target: { value: "这条消息不应发送" },
  });
  await waitFor(() => expect(screen.getByRole("button", { name: "发送" })).toBeDisabled());
});
it("附件上传失败时保留附件并提示重试", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    if (String(input).includes("/api/chat/uploads")) {
      return { ok: false, status: 500, json: async () => ({ detail: "上传失败" }) } as Response;
    }
    return { ok: true, json: async () => ({ items: [], total: 0 }) } as Response;
  }));
  render(<App />);
  await screen.findByText("已连接");
  const attachment = new File(["draft"], "retry.png", { type: "image/png" });
  const fileInput = document.querySelector<HTMLInputElement>('input[type="file"]')!;
  fireEvent.change(fileInput, { target: { files: [attachment] } });
  fireEvent.click(screen.getByRole("button", { name: "发送" }));

  expect(await screen.findByText("附件上传失败，请重试")).toBeVisible();
  expect(screen.getByText("retry.png")).toBeVisible();
});
