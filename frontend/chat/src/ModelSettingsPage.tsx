import * as Dialog from "@radix-ui/react-dialog";
import { ArrowLeft, Bot, BrainCircuit, Check, CircleCheck, Eye, EyeOff, Image, KeyRound, Play, Plus, RefreshCw, Search, Settings, Trash2, TriangleAlert } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import {
  createManualModel,
  createModelConnection,
  deleteModelConnection,
  fetchModelConnectionApiKey,
  refreshConnectionModels,
  saveCapabilityRoute,
  saveDefaultModelRoute,
  testCapability,
  testConnectionModel,
  updateModelConnection,
  updateModelProfile,
} from "./api";
import { ConnectionTemplatePickerDialog } from "./ConnectionTemplatePickerDialog";
import { isSelectableModel } from "./modelAvailability";
import { ModelProfileEditorDialog } from "./ModelProfileEditorDialog";
import { WireApiSelect, wireApiLabel } from "./WireApiSelect";
import type { CapabilityRouteMode, ModelCapability, ModelConnection, ModelProfile, ModelRoute, ModelSettingsPayload, ModelWireApi, ProviderTemplate } from "./types";
import { normalizeReasoningEffortForModel, reasoningOptionsForModel, reasoningStatusForModel } from "./reasoning";
import { VisionCapabilityBadge } from "./ModelCapabilityBadge";
import { providerMark } from "./providerPresentation";

type ConnectionDraft = {
  name: string; provider: string; base_url: string; api_key: string;
  enabled: boolean; wire_api: ModelWireApi;
  template_id: string;
};

type SettingsToast = {
  kind: "success" | "error";
  message: string;
};

const EMPTY_DRAFT: ConnectionDraft = {
  name: "", provider: "", base_url: "", api_key: "", enabled: true,
  wire_api: "chat_completions", template_id: "",
};

type ConfigurableCapability = Exclude<ModelCapability, "primary">;

const CAPABILITY_TABS: Array<{ id: ModelCapability; label: string; description: string }> = [
  { id: "primary", label: "主模型", description: "对话、推理与工具调用" },
  { id: "embedding", label: "Embedding 模型", description: "记忆检索与向量化" },
];

function capabilityMode(state: { mode?: CapabilityRouteMode | string | null; follows_primary?: boolean } | null | undefined): "follow" | "independent" {
  if (state?.follows_primary === false || state?.mode === "independent") return "independent";
  return "follow";
}

function routeForCapabilityMode(
  state: { mode?: CapabilityRouteMode | string | null; follows_primary?: boolean; route?: ModelRoute | null; override_route?: ModelRoute | null } | null | undefined,
  mode: "follow" | "independent",
  defaultRoute: ModelRoute | null,
): ModelRoute | null {
  if (mode === "follow") return defaultRoute;
  // UI 草稿切到独立模式时，持久化跟随态里的 route 仍是主模型；不能拿它冒充独立路由。
  return capabilityMode(state) === "independent"
    ? (state?.route ?? state?.override_route ?? null)
    : null;
}

function capabilityIcon(capability: ModelCapability) {
  if (capability === "embedding") return <BrainCircuit size={16} aria-hidden="true" />;
  if (capability === "vision") return <Image size={16} aria-hidden="true" />;
  return <Bot size={16} aria-hidden="true" />;
}

function maskedApiKeyPreview(value: string | null | undefined): string {
  const normalized = String(value || "").trim();
  if (!normalized) return "已配置（仅显示掩码）";
  // 只接受固定的首尾掩码格式；意外返回的完整值即使包含省略号也要重新截断。
  if (/^[^.…*]{1,4}(?:\.{3}|…|•+|\*+)[^.…*]{1,4}$/.test(normalized)) return normalized;
  if (normalized.length <= 7) return "••••••••";
  return `${normalized.slice(0, 3)}…${normalized.slice(-4)}`;
}

export function ModelSettingsPage(props: {
  settings: ModelSettingsPayload;
  onBack: () => void;
  onRefresh: () => Promise<ModelSettingsPayload>;
  onDefaultRoute: (route: ModelRoute) => void | Promise<void>;
}) {
  const [activeCapability, setActiveCapability] = useState<ModelCapability>("primary");
  const [capabilityModeOverrides, setCapabilityModeOverrides] = useState<Partial<Record<ConfigurableCapability, "follow" | "independent">>>({});
  const [selectedId, setSelectedId] = useState("");
  const [creating, setCreating] = useState(false);
  const [draft, setDraft] = useState<ConnectionDraft>(EMPTY_DRAFT);
  const [modelQuery, setModelQuery] = useState("");
  const [modelEnabledOverrides, setModelEnabledOverrides] = useState<Record<string, boolean>>({});
  const [editingModel, setEditingModel] = useState<ModelProfile | null>(null);
  const [addingModel, setAddingModel] = useState(false);
  const [templatePickerOpen, setTemplatePickerOpen] = useState(false);
  const [testModelId, setTestModelId] = useState("");
  const [busy, setBusy] = useState("");

  useEffect(() => {
    if (!Object.keys(modelEnabledOverrides).length) return;
    // 模型被删除、连接被更新或服务端状态已追上时，都需要丢弃临时覆盖；
    // 只有服务端当前状态与覆盖仍不一致时才保留它，避免形成第二事实源。
    const serverStates = new Map<string, boolean>();
    for (const connection of props.settings.connections) {
      for (const model of connection.models) {
        serverStates.set(`${connection.id}:${model.model_id}`, model.enabled !== false);
      }
    }
    setModelEnabledOverrides((current) => {
      let changed = false;
      const next = { ...current };
      for (const [key, value] of Object.entries(current)) {
        const serverValue = serverStates.get(key);
        if (serverValue === undefined || serverValue === value) {
          delete next[key];
          changed = true;
        }
      }
      return changed ? next : current;
    });
  }, [modelEnabledOverrides, props.settings.connections]);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [toast, setToast] = useState<SettingsToast | null>(null);
  const [revealedApiKey, setRevealedApiKey] = useState<{ connectionId: string; value: string } | null>(null);
  const [deleteConfirmationOpen, setDeleteConfirmationOpen] = useState(false);
  const selectionInitialized = useRef(false);
  const selected = props.settings.connections.find((item) => item.id === selectedId) ?? null;

  const capabilityState = (capability: ConfigurableCapability) => (
    props.settings.capability_routes?.[capability]
    ?? props.settings.capabilities?.[capability]
    ?? null
  );
  const activeCapabilityState = activeCapability === "primary" ? null : capabilityState(activeCapability);
  const activeMode: "follow" | "independent" = activeCapability === "primary"
    ? "independent"
    : (capabilityModeOverrides[activeCapability] ?? capabilityMode(activeCapabilityState));
  const effectiveCapabilityRoute = activeCapability === "primary"
    ? props.settings.default_route
    : routeForCapabilityMode(activeCapabilityState, activeMode, props.settings.default_route);
  const activeCapabilityConnection = effectiveCapabilityRoute
    ? props.settings.connections.find((item) => item.id === effectiveCapabilityRoute.connection_id) ?? null
    : null;
  const connectionEditable = activeCapability === "primary" || activeMode === "independent";
  const configuredIndependentRoute = activeCapabilityState?.route ?? activeCapabilityState?.override_route ?? null;
  const independentRoute = activeCapability === "primary" || activeMode !== "independent" || activeCapabilityState?.mode !== "independent"
    || configuredIndependentRoute?.connection_id === props.settings.default_route?.connection_id
    ? null
    : configuredIndependentRoute;
  const capabilityStateSignature = useMemo(
    () => JSON.stringify(props.settings.capability_routes ?? props.settings.capabilities ?? {}),
    [props.settings.capability_routes, props.settings.capabilities],
  );

  useEffect(() => {
    // 初次设置数据可能异步到达；空列表阶段不要把页面锁在“新增连接”空态。
    if (!props.settings.connections.length) return;
    if (selectionInitialized.current && creating) return;
    if (selectedId && props.settings.connections.some((item) => item.id === selectedId)) return;
    const preferred = effectiveCapabilityRoute?.connection_id
      ? props.settings.connections.find((item) => item.id === effectiveCapabilityRoute?.connection_id)
      : null;
    selectConnection(preferred ?? props.settings.connections[0] ?? null, effectiveCapabilityRoute?.model_id);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [creating, props.settings.connections, selectedId]);

  // 服务端刷新后以持久化路由为准，避免切换会话或其他窗口修改设置后沿用旧草稿状态。
  useEffect(() => {
    setCapabilityModeOverrides({});
  }, [capabilityStateSignature]);

  // 提示只在设置页短暂显示；清理定时器避免切换页面后留下悬挂回调。
  useEffect(() => {
    if (!notice && !error) return;
    setToast({ kind: error ? "error" : "success", message: error || notice });
    const timer = window.setTimeout(() => setToast(null), 4200);
    return () => window.clearTimeout(timer);
  }, [notice, error]);

  const providerTemplates = props.settings.provider_config?.templates ?? [];
  const pendingTemplate = providerTemplates.find(
    (template) => template.template_id === draft.template_id,
  ) ?? null;
  const builtinTemplateIds = useMemo(
    () => new Set(providerTemplates.map((template) => template.template_id)),
    [providerTemplates],
  );
  const builtinConnections = useMemo(
    () => props.settings.connections.filter((connection) => Boolean(
      connection.template_id && builtinTemplateIds.has(connection.template_id),
    )),
    [builtinTemplateIds, props.settings.connections],
  );
  const customConnections = useMemo(
    () => props.settings.connections.filter((connection) => !connection.template_id
      || !builtinTemplateIds.has(connection.template_id)),
    [builtinTemplateIds, props.settings.connections],
  );
  const selectableModels = useMemo(() => selected?.models ?? [], [selected]);
  const availableModels = useMemo(
    () => selectableModels.filter(isSelectableModel),
    [selectableModels],
  );
  const visibleModels = useMemo(
    () => selectableModels.filter((model) => (
      model.source !== "builtin" || model.available
    )),
    [selectableModels],
  );
  const filteredModels = useMemo(() => {
    const query = modelQuery.trim().toLocaleLowerCase();
    if (!query) return visibleModels;
    return visibleModels.filter((model) => (
      model.display_name.toLocaleLowerCase().includes(query)
      || model.model_id.toLocaleLowerCase().includes(query)
    ));
  }, [modelQuery, visibleModels]);
  const orderedModels = useMemo(() => {
    const pinnedModelId = effectiveCapabilityRoute?.connection_id === selected?.id
      ? effectiveCapabilityRoute?.model_id ?? ""
      : "";
    if (!pinnedModelId) return filteredModels;
    return [...filteredModels].sort((left, right) => (
      Number(right.model_id === pinnedModelId) - Number(left.model_id === pinnedModelId)
    ));
  }, [effectiveCapabilityRoute?.connection_id, effectiveCapabilityRoute?.model_id, filteredModels, selected?.id]);
  const testModel = availableModels.find((model) => model.model_id === testModelId)
    ?? availableModels.find((model) => effectiveCapabilityRoute?.connection_id === selected?.id && effectiveCapabilityRoute?.model_id === model.model_id)
    ?? availableModels[0];
  const testEffort = testModel ? reasoningOptionsForModel(testModel).at(-1) ?? null : null;

  const renderConnectionItem = (connection: ModelConnection, custom = false) => {
    const configuredModelCount = connection.models.length;
    const availableModelCount = connection.models.filter(isSelectableModel).length;
    const modelSummary = configuredModelCount === availableModelCount
      ? `${configuredModelCount} 个模型`
      : `${availableModelCount} 可用 · ${configuredModelCount} 已配置`;
    // 导航在线点跟随当前能力标签的真实路由，而不是永远读取全局主模型。
    const activeRoute = effectiveCapabilityRoute;
    const isActiveRouteConnection = activeRoute?.connection_id === connection.id;
    const routedModel = isActiveRouteConnection
      ? connection.models.find((model) => model.model_id === activeRoute?.model_id)
      : null;
    const routeLabel = activeCapability === "primary"
      ? "当前主模型路由"
      : activeCapability === "embedding"
        ? "当前 Embedding 路由"
        : "当前视觉路由";
    const reasoningValid = !activeRoute?.reasoning_effort || !routedModel
      || normalizeReasoningEffortForModel(routedModel, activeRoute.reasoning_effort) === activeRoute.reasoning_effort;
    let status = `${modelSummary} · 可用`;
    if (!connection.enabled) {
      status = configuredModelCount ? `${modelSummary} · 已停用` : "已停用 · 无可用模型";
    } else if (!availableModelCount) {
      status = configuredModelCount ? `无可用模型 · ${configuredModelCount} 个已配置` : "无可用模型";
    } else if (isActiveRouteConnection && (!isSelectableModel(routedModel) || !reasoningValid)) {
      status = `${routeLabel}失效`;
    } else if (isActiveRouteConnection) {
      status = `${routeLabel} · ${modelSummary}`;
    }
    const routeOnline = !isActiveRouteConnection || Boolean(isSelectableModel(routedModel) && reasoningValid);
    return <button type="button" key={connection.id} className={`connection-item ${selectedId === connection.id ? "active" : ""}`} onClick={() => selectConnection(connection)}>
      <span className={`provider-avatar${custom ? " custom" : ""}`} data-provider={connection.provider}>{providerMark(connection.provider, connection.name)}</span>
      <span><strong>{connection.name}</strong><small>{status}</small></span>
      <span className={`connection-dot ${connection.enabled && availableModelCount > 0 && routeOnline ? "online" : ""}`} />
    </button>;
  };

  const currentModelLabel = (capability: ModelCapability, mode: "follow" | "independent"): string => {
    const state = capability === "primary" ? null : capabilityState(capability);
    const route = capability === "primary"
      ? props.settings.default_route
      : routeForCapabilityMode(state, mode, props.settings.default_route);
    if (!route) return "未选择模型";
    const connection = props.settings.connections.find((item) => item.id === route.connection_id);
    return connection?.models.find((model) => model.model_id === route.model_id)?.display_name
      ?? route.model_id
      ?? "未选择模型";
  };

  const selectConnection = (connection: ModelConnection | null, preferredModelId?: string) => {
    selectionInitialized.current = true;
    setCreating(connection === null);
    setSelectedId(connection?.id ?? "");
    setDraft(connection ? {
      name: connection.name,
      provider: connection.provider,
      base_url: connection.base_url,
      api_key: "",
      enabled: connection.enabled,
      wire_api: connection.wire_api ?? "chat_completions",
      template_id: connection.template_id ?? "",
    } : EMPTY_DRAFT);
    setEditingModel(null);
    setAddingModel(false);
    setTemplatePickerOpen(false);
    const defaultRoute = props.settings.default_route;
    const defaultModelId = preferredModelId
      ?? (defaultRoute && connection && defaultRoute.connection_id === connection.id ? defaultRoute.model_id : "");
    setTestModelId(connection?.models.find((model) => (
      isSelectableModel(model) && model.model_id === defaultModelId
    ))?.model_id ?? connection?.models.find(isSelectableModel)?.model_id ?? "");
    setModelQuery("");
    setModelEnabledOverrides({});
    setDeleteConfirmationOpen(false);
    setRevealedApiKey(null);
    setError("");
    setNotice("");
  };

  const selectCapability = (capability: ModelCapability) => {
    setActiveCapability(capability);
    if (capability === "primary") {
      const route = props.settings.default_route;
      const connection = route
        ? props.settings.connections.find((item) => item.id === route.connection_id)
        : props.settings.connections[0];
      if (connection) selectConnection(connection, route?.model_id);
      return;
    }
    const state = capabilityState(capability);
    const route = routeForCapabilityMode(
      state,
      capabilityMode(state),
      props.settings.default_route,
    );
    const connection = route
      ? props.settings.connections.find((item) => item.id === route.connection_id)
      : props.settings.connections[0];
    if (connection) selectConnection(connection, route?.model_id);
  };

  const run = async (key: string, operation: () => Promise<void>) => {
    setBusy(key); setError(""); setNotice("");
    try { await operation(); } catch (reason) {
      setError(reason instanceof Error ? reason.message : "操作失败");
    } finally { setBusy(""); }
  };

  const setCapabilityMode = (mode: "follow" | "independent") => {
    if (activeCapability === "primary") return;
    const capability = activeCapability;
    if (mode === "independent") {
      setCapabilityModeOverrides((current) => ({ ...current, [capability]: mode }));
      const primaryConnectionId = props.settings.default_route?.connection_id;
      const existingIndependent = activeCapabilityState?.mode === "independent"
        ? (activeCapabilityState.route ?? activeCapabilityState.override_route)
        : null;
      // 历史配置可能把独立路由指向主连接；此时必须新建草稿，不能再覆盖主连接。
      const reusable = existingIndependent && existingIndependent.connection_id !== primaryConnectionId
        ? props.settings.connections.find((item) => item.id === existingIndependent.connection_id)
        : null;
      if (reusable) selectConnection(reusable, existingIndependent?.model_id);
      setError("");
      setNotice(reusable ? "已切换到独立连接，可编辑后保存" : "已进入独立连接配置，保存时会新增连接，不会修改主模型连接");
      return;
    }
    void run(`capability-${capability}`, async () => {
      const saved = await saveCapabilityRoute(capability, { mode: "follow" });
      setCapabilityModeOverrides((current) => ({ ...current, [capability]: mode }));
      await props.onRefresh();
      const label = capability === "vision" ? "视觉" : "Embedding";
      setNotice(saved.requires_restart === false
        ? `${label} 已跟随主模型`
        : `${label} 已跟随主模型，重启后生效`);
    });
  };

  const saveCapabilityModel = (model: ModelProfile) => {
    if (activeCapability === "primary") {
      return run("default", async () => {
        const route = await saveDefaultModelRoute({ connection_id: selected?.id || model.connection_id, model_id: model.model_id });
        setTestModelId(model.model_id);
        await props.onDefaultRoute(route);
        await props.onRefresh();
        setNotice("已设为默认并切换当前会话");
      });
    }
    if (activeMode !== "independent" || !selected) return;
    const capability = activeCapability;
    return run("capability-route", async () => {
      const saved = await saveCapabilityRoute(capability, { mode: "independent", connection_id: selected.id, model_id: model.model_id });
      setTestModelId(model.model_id);
      await props.onRefresh();
      setNotice(`${capability === "vision" ? "视觉" : "Embedding"} 模型已更新，${saved.requires_restart === false ? "当前运行时已生效" : "重启后生效"}`);
    });
  };

  const toggleConnectionEnabled = (enabled: boolean) => {
    if (!selected || busy) return;
    const previous = draft.enabled;
    setDraft((current) => ({ ...current, enabled }));
    void run("toggle-connection", async () => {
      let saved;
      try {
        saved = await updateModelConnection(selected.id, { enabled });
      } catch (error) {
        // 只有持久化失败才回滚；刷新失败时服务端已经保存，不能把开关改回旧值。
        setDraft((current) => ({ ...current, enabled: previous }));
        throw error;
      }
      setDraft((current) => ({ ...current, enabled: saved.enabled }));
      const nextSettings = await props.onRefresh();
      const refreshed = nextSettings.connections.find((item) => item.id === selected.id);
      setDraft((current) => ({ ...current, enabled: refreshed?.enabled ?? saved.enabled }));
      setNotice(enabled ? "连接已启用" : "连接已停用");
    });
  };

  const toggleModelEnabled = (model: ModelProfile, enabled: boolean) => {
    if (!selected || busy) return;
    const key = `${model.connection_id}:${model.model_id}`;
    const previous = modelEnabledOverrides[key] ?? model.enabled !== false;
    setModelEnabledOverrides((current) => ({ ...current, [key]: enabled }));
    void run(`toggle-model-${model.model_id}`, async () => {
      let saved: ModelProfile;
      try {
        saved = await updateModelProfile(selected.id, model.model_id, { enabled });
      } catch (error) {
        setModelEnabledOverrides((current) => ({ ...current, [key]: previous }));
        throw error;
      }
      const savedEnabled = saved.enabled !== false;
      setModelEnabledOverrides((current) => ({ ...current, [key]: savedEnabled }));
      // 服务端已经保存后再刷新；刷新成功即交还服务端事实，刷新失败则保留
      // 本次已确认的本地覆盖，避免把开关错误地回滚到旧值。
      await props.onRefresh();
      setModelEnabledOverrides((current) => {
        const next = { ...current };
        delete next[key];
        return next;
      });
      setNotice(savedEnabled ? `已启用模型 ${model.display_name}` : `已停用模型 ${model.display_name}`);
    });
  };

  const saveConnection = () => run("save", async () => {
    if (activeCapability !== "primary" && activeMode === "follow") {
      throw new Error("当前能力跟随主模型，请切换为独立连接后再编辑连接信息");
    }
    const payload: Record<string, unknown> = { ...draft };
    if (selected && !draft.api_key) delete payload.api_key;
    const isIndependent = activeCapability !== "primary" && activeMode === "independent";
    const canUpdateSelected = Boolean(selected) && (!isIndependent || selected?.id === independentRoute?.connection_id);
    const creatingConnection = !canUpdateSelected;
    if (!creatingConnection) delete payload.template_id;
    // 独立能力只允许更新自己已绑定的连接；主连接或其他连接一律复制为新配置。
    const saved = canUpdateSelected
      ? await updateModelConnection(selected!.id, payload)
      : await createModelConnection(payload);
    const settings = await props.onRefresh();
    const seededCount = creatingConnection ? pendingTemplate?.models.length ?? 0 : 0;
    selectConnection(settings.connections.find((item) => item.id === saved.id) ?? null);
    setNotice(
      creatingConnection
        ? `新增连接成功${seededCount ? `，已预置 ${seededCount} 个常用模型` : ""}`
        : "连接保存成功",
    );
  });

  const toggleApiKeyVisibility = () => {
    if (!selected) return;
    if (revealedApiKey?.connectionId === selected.id) {
      setRevealedApiKey(null);
      return;
    }
    const connectionId = selected.id;
    void run("api-key", async () => {
      const value = await fetchModelConnectionApiKey(connectionId);
      setRevealedApiKey({ connectionId, value });
      setNotice("完整密钥已显示，切换连接后会自动隐藏");
    });
  };

  const runCapabilityTest = () => {
    if (activeCapability === "primary") return;
    const capability = activeCapability;
    const connectionId = activeMode === "follow"
      ? effectiveCapabilityRoute?.connection_id
      : selected?.id;
    const modelId = activeMode === "follow"
      ? effectiveCapabilityRoute?.model_id
      : testModel?.model_id;
    if (!connectionId || !modelId) {
      setError("请先获取并选择模型");
      return;
    }
    void run(`test-${capability}`, async () => {
      const result = await testCapability(capability, { connection_id: connectionId, model_id: modelId });
      if (capability === "embedding") {
        const dimension = result.dimensions ?? result.expected_dimension;
        setNotice(`Embedding 调用成功${dimension ? `，向量维度 ${dimension}` : ""}${result.duration_ms != null ? `，耗时 ${result.duration_ms} ms` : ""}`);
      } else {
        setNotice(`视觉模型调用成功${result.vision_received === false ? "，未检测到图片响应" : "，图片能力已验证"}${result.duration_ms != null ? `，耗时 ${result.duration_ms} ms` : ""}`);
      }
    });
  };

  return (
    <section className="model-settings-page" aria-labelledby="model-settings-title">
      <header className="model-settings-header">
        <button type="button" className="icon-button" aria-label="返回会话" title="返回会话" onClick={props.onBack}><ArrowLeft size={18} /></button>
        <div><h1 id="model-settings-title">模型设置</h1><p>管理供应商、Wire API、密钥和模型能力</p></div>
      </header>
      {props.settings.provider_config_sync?.error ? (
        <p className="settings-message error" role="alert">
          供应商配置刷新失败：{props.settings.provider_config_sync.error}
        </p>
      ) : null}
      <nav className="model-capability-tabs" aria-label="模型能力">
        {CAPABILITY_TABS.map((tab) => {
          const state = tab.id === "primary" ? null : capabilityState(tab.id);
          const mode = tab.id === "primary" ? "primary" : (capabilityModeOverrides[tab.id] ?? capabilityMode(state));
          const currentModel = currentModelLabel(tab.id, mode === "primary" ? "follow" : mode);
          return <button
            key={tab.id}
            type="button"
            className={`model-capability-tab${activeCapability === tab.id ? " active" : ""}`}
            aria-current={activeCapability === tab.id ? "page" : undefined}
            onClick={() => selectCapability(tab.id)}
          >
            <span className="model-capability-icon">{capabilityIcon(tab.id)}</span>
            <span><strong>{tab.label}</strong><small title={currentModel}>{tab.id === "primary" ? `当前：${currentModel}` : mode === "follow" ? `跟随主模型 · ${currentModel}` : `当前：${currentModel}`}</small></span>
            {tab.id !== "primary" ? <span className={`model-capability-state ${mode === "follow" ? "follow" : "independent"}`}>{mode === "follow" ? "跟随" : "独立"}</span> : null}
          </button>;
        })}
      </nav>
      <div className="model-settings-layout">
            <aside className="provider-navigation" aria-label="供应商导航">
              <div className="provider-navigation-head">
                <div><strong>供应商</strong><small>配置模型接入与能力</small></div>
                <button type="button" aria-label="新增连接" title="新增连接" onClick={() => {
                  if (activeCapability !== "primary") {
                    setCapabilityModeOverrides((current) => ({ ...current, [activeCapability]: "independent" }));
                  }
                  selectConnection(null);
                  setTemplatePickerOpen(true);
                }}><Plus size={16} /><span>添加供应商</span></button>
              </div>
              <div className="provider-navigation-scroll">
                {builtinConnections.length ? <section className="provider-navigation-group">
                  <h3>内置供应商</h3>
                  {builtinConnections.map((connection) => renderConnectionItem(connection))}
                </section> : null}
                {customConnections.length ? <section className="provider-navigation-group">
                  <h3>自定义供应商</h3>
                  {customConnections.map((connection) => renderConnectionItem(connection, true))}
                </section> : null}
              </div>
            </aside>
            <section className="connection-editor">
              <header className="connection-editor-header">
                <div className="connection-editor-identity">
                  <span className="connection-provider-avatar" data-provider={selected?.provider}>{selected ? providerMark(selected.provider, selected.name) : <Bot size={20} aria-hidden="true" />}</span>
                  <div>
                    <span className="connection-editor-title">
                      <strong>{selected?.name || "新增连接"}</strong>
                      {selected ? <small className={draft.enabled ? "enabled" : "disabled"}><i />{draft.enabled ? "连接已启用" : "连接已停用"}</small> : null}
                    </span>
                    <p>{selected ? `${selected.provider || "自定义供应商"} · ${wireApiLabel(selected.wire_api ?? "chat_completions")} · ${availableModels.length} 个可用模型` : "选择模板或配置自定义接入"}</p>
                  </div>
                </div>
                <div className="connection-editor-actions">
                  <label className="connection-enable-switch" title={draft.enabled ? "停用连接" : "启用连接"}>
                    <input
                      type="checkbox"
                      role="switch"
                      aria-label="启用连接"
                      disabled={!connectionEditable || Boolean(busy)}
                      checked={draft.enabled}
                      onChange={(event) => toggleConnectionEnabled(event.target.checked)}
                    />
                    <span className="connection-enable-track" aria-hidden="true"><i /></span>
                    <span>{draft.enabled ? "已启用" : "已停用"}</span>
                  </label>
                  {selected && connectionEditable ? <button type="button" className="danger-text" disabled={Boolean(busy)} onClick={() => setDeleteConfirmationOpen(true)}><Trash2 size={15} />删除</button> : null}
                  <button type="button" className="primary-action" disabled={Boolean(busy) || !connectionEditable} title={!connectionEditable ? "跟随主模型时请切换到独立连接" : ""} onClick={() => void saveConnection()}><Check size={15} />{busy === "save" ? "保存中" : "保存连接"}</button>
                </div>
              </header>
              {activeCapability !== "primary" ? <section className="capability-routing-panel" aria-label={`${activeCapability === "vision" ? "视觉" : "Embedding"} 模型连接方式`}>
                <div className="capability-routing-copy">
                  <strong>{activeCapability === "vision" ? "视觉模型" : "Embedding 模型"}连接方式</strong>
                  <span>{activeCapability === "vision" ? "主模型具备图片能力时可直接复用；需要单独服务时再切换。" : "默认复用主模型连接，也可以为记忆检索选择独立向量服务。"} {activeCapabilityState?.runtime_effective_at === "now" || activeCapabilityState?.requires_restart === false ? "保存后立即生效。" : "保存路由后重启服务生效。"}{activeCapability === "embedding" && activeCapabilityState?.expected_dimension ? ` 当前向量维度 ${activeCapabilityState.expected_dimension}。` : ""}</span>
                </div>
                <div className="capability-mode-toggle" role="radiogroup" aria-label="连接方式">
                  <button type="button" role="radio" aria-checked={activeMode === "follow"} className={activeMode === "follow" ? "active" : ""} disabled={Boolean(busy)} onClick={() => setCapabilityMode("follow")}>跟随主模型</button>
                  <button type="button" role="radio" aria-checked={activeMode === "independent"} className={activeMode === "independent" ? "active" : ""} disabled={Boolean(busy)} onClick={() => setCapabilityMode("independent")}>独立连接</button>
                </div>
                {activeMode === "follow" ? <p className="capability-follow-summary">
                  当前使用：<strong>{activeCapabilityConnection?.name || "主模型默认连接"}</strong>{effectiveCapabilityRoute?.model_id ? ` / ${effectiveCapabilityRoute.model_id}` : ""}。需要更换 URL、密钥或模型时，请切换到独立连接。
                </p> : <p className="capability-follow-summary">独立模式复用连接列表中的连接；需要不同 URL 或密钥时，请先在左侧新增连接。</p>}
              </section> : null}
              <section className="connection-form-section" aria-labelledby="connection-form-title">
                <div className="connection-section-heading">
                  <div><h2 id="connection-form-title">连接信息</h2><p>地址和凭据仅用于访问当前服务。</p></div>
                  {selected?.has_api_key ? <span><CircleCheck size={14} aria-hidden="true" />密钥已安全保存</span> : null}
                </div>
              <div className="connection-form-grid">
                <label><span>连接名称</span><input disabled={!connectionEditable} maxLength={80} value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.target.value })} placeholder="例如：DeepSeek 官方" /></label>
                <label><span>供应商 ID</span><input disabled={!connectionEditable} maxLength={80} value={draft.provider} onChange={(e) => setDraft({ ...draft, provider: e.target.value })} placeholder="如 deepseek、qwen、openai，可留空" /></label>
                <label className="wide"><span>Base URL</span><input disabled={!connectionEditable} value={draft.base_url} onChange={(e) => setDraft({ ...draft, base_url: e.target.value })} placeholder="https://api.example.com/v1" /></label>
                <div className="model-adapter-field"><span>Wire API</span><WireApiSelect value={draft.wire_api} disabled={!connectionEditable} ariaLabel="默认 Wire API" onChange={(wire_api) => setDraft({ ...draft, wire_api })} /></div>
                <label className="wide api-key-field"><span className="field-label"><span>API Key</span>{selected ? <span className={`api-key-state ${selected.has_api_key ? "configured" : "missing"}`}>{selected.has_api_key ? <CircleCheck size={13} /> : <KeyRound size={13} />}{selected.has_api_key ? "已配置" : "未配置"}</span> : null}</span>
                  {selected?.has_api_key ? <span className="stored-api-key">
                    <code aria-label={revealedApiKey?.connectionId === selected.id ? "API Key 完整值" : "API Key 掩码"}>{revealedApiKey?.connectionId === selected.id ? revealedApiKey.value : maskedApiKeyPreview(selected.api_key_preview)}</code>
                    <small>{revealedApiKey?.connectionId === selected.id ? "已显示完整值" : "仅显示掩码"}</small>
                    <button type="button" className="api-key-visibility" disabled={Boolean(busy)} onClick={toggleApiKeyVisibility} aria-label={revealedApiKey?.connectionId === selected.id ? "隐藏完整 API Key" : "显示完整 API Key"} title={revealedApiKey?.connectionId === selected.id ? "隐藏完整 API Key" : "显示完整 API Key"}>
                      {revealedApiKey?.connectionId === selected.id ? <EyeOff size={14} /> : <Eye size={14} />}
                      {revealedApiKey?.connectionId === selected.id ? "隐藏" : "显示"}
                    </button>
                  </span> : null}
                  <input disabled={!connectionEditable} type="password" autoComplete="new-password" value={draft.api_key} onChange={(e) => setDraft({ ...draft, api_key: e.target.value })} placeholder={selected?.has_api_key ? "输入新值可替换当前密钥" : "输入 API Key"} />
                </label>
                {activeCapability !== "primary" ? <div className="capability-auto-adapter wide"><span>调用方式</span><strong>直接调用对应接口</strong><small>{activeCapability === "embedding" ? "使用 /embeddings 验证向量维度" : "使用图片输入验证视觉响应"}，适配器由系统自动选择</small></div> : null}
              </div>
              {pendingTemplate ? <div className="builtin-model-preview">
                <div><strong>将预置 {pendingTemplate.models.length} 个内置模型</strong><span>配置 revision {props.settings.provider_config?.revision ?? 0}；后续模板更新会自动同步。</span></div>
                <div>{pendingTemplate.models.slice(0, 4).map((model) => <code key={model.model_id}>{model.model_id}</code>)}{pendingTemplate.models.length > 4 ? <code>+{pendingTemplate.models.length - 4}</code> : null}</div>
              </div> : null}
              </section>
              {selected ? <>
                {!selected.enabled ? <p className="connection-disabled-message">连接已停用。启用并保存后，才能设为默认或调用模型。</p> : null}
                <div className="model-list-heading">
                  <div><strong>可用模型</strong><span>{selected.base_url}</span></div>
                  <button disabled={Boolean(busy)} onClick={() => setAddingModel(true)}><Plus size={15} />手动添加</button>
                  <button disabled={Boolean(busy)} onClick={() => run("refresh", async () => {
                    const result = await refreshConnectionModels(selected.id); await props.onRefresh();
                    setNotice(`连接“${selected.name}”已获取 ${result.items.filter((item) => item.available).length} 个模型${result.catalog_warning ? "，公共资料库暂不可用" : ""}`);
                  })}><RefreshCw size={15} />{busy === "refresh" ? "获取中" : "获取模型"}</button>
                  {activeCapability === "primary" ? <button disabled={Boolean(busy) || !testModel} onClick={() => run("test-model", async () => {
                    if (!testModel) return;
                    const result = await testConnectionModel(selected.id, testModel.model_id, testEffort);
                    setNotice(`“${result.connection_name} / ${result.model_display_name}”调用成功${result.thinking_received ? `，思考模式 ${result.effective_effort || testEffort || "已验证"}` : ""}，耗时 ${result.duration_ms} ms`);
                  })}><Play size={15} />{busy === "test-model" ? "调用中" : "测试所选模型"}</button> : <button disabled={Boolean(busy) || !testModel || (activeMode === "follow" && !effectiveCapabilityRoute)} onClick={runCapabilityTest}><Play size={15} />{busy === `test-${activeCapability}` ? "验证中" : "测试所选模型"}</button>}
                </div>
                <div className="model-search-row">
                  <Search size={16} aria-hidden="true" />
                  <input type="search" aria-label="搜索当前连接的模型" value={modelQuery} onChange={(event) => setModelQuery(event.target.value)} placeholder="搜索模型名称或模型 ID" />
                  <span>{filteredModels.length}/{visibleModels.length}</span>
                </div>
                <div className="model-profile-list">
                  {orderedModels.length ? orderedModels.map((model) => {
                    const isDefault = effectiveCapabilityRoute?.connection_id === selected.id && effectiveCapabilityRoute?.model_id === model.model_id;
                    const overrideKey = `${model.connection_id}:${model.model_id}`;
                    const modelEnabled = modelEnabledOverrides[overrideKey] ?? model.enabled !== false;
                    const effectiveModel = { ...model, enabled: modelEnabled };
                    return <div className={`model-profile-row ${testModel?.model_id === model.model_id ? "selected" : ""} ${model.available ? "" : "unavailable"} ${modelEnabled ? "" : "disabled"}`} key={model.model_id}>
                      <button className="model-profile-main" onClick={() => {
                        setTestModelId(model.model_id);
                        if (activeCapability === "primary") {
                          setEditingModel(model);
                        } else {
                          setEditingModel(null);
                        }
                      }}>
                        <span className="model-profile-title"><strong>{model.display_name}</strong>{model.supports_vision === true ? <VisionCapabilityBadge /> : null}</span><small>{model.model_id}</small>
                      </button>
                      <span className="model-capacity">上下文 {formatCapacity(model.context_window)}</span>
                      <span className="model-source" title={!model.available
                        ? "模型当前不可用，可编辑能力或重新获取模型列表"
                        : !modelEnabled
                          ? "模型已由模板或用户停用"
                        : model.supports_reasoning == null || (model.supports_reasoning && model.capability_confidence !== "high")
                          ? "模型资料标记支持思考，但尚未通过实际调用验证"
                          : undefined}>{!model.available ? "不可用" : !modelEnabled ? "已停用" : model.supports_reasoning
                        ? reasoningStatusForModel(model)
                        : Object.prototype.hasOwnProperty.call(model.user_overrides, "context_window") ? "手动设置" : "思考关闭"}</span>
                      <label className="model-enable-switch" title={modelEnabled ? "停用模型" : "启用模型"}>
                        <input
                          type="checkbox"
                          role="switch"
                          aria-label={`${modelEnabled ? "停用" : "启用"}模型 ${model.display_name}`}
                          checked={modelEnabled}
                          disabled={Boolean(busy) || !selected.enabled}
                          onChange={(event) => toggleModelEnabled(model, event.target.checked)}
                        />
                        <span className="model-enable-track" aria-hidden="true"><i /></span>
                      </label>
                      <button className={isDefault ? "default-model active" : "default-model"} disabled={Boolean(busy) || !selected.enabled || !isSelectableModel(effectiveModel) || (activeCapability !== "primary" && activeMode !== "independent")} title={!selected.enabled ? "连接已停用，请先启用" : !model.available ? "模型当前不可用，不能设为路由" : !modelEnabled ? "模型已停用，不能设为路由" : activeCapability !== "primary" && activeMode !== "independent" ? "跟随主模型时不能单独选择" : ""} onClick={() => void saveCapabilityModel(model)}>{isDefault ? (activeCapability === "primary" ? "默认" : "当前") : activeCapability === "primary" ? "设为默认" : "设为当前"}</button>
                    </div>;
                  }) : <p className="model-list-empty">{visibleModels.length ? "没有匹配的模型。" : "请先获取模型。"}</p>}
                </div>
                {addingModel && activeCapability === "primary" && selected ? <ModelProfileEditorDialog
                  mode="add"
                  model={emptyModelDraft(selected)}
                  open
                  busy={false}
                  onClose={() => setAddingModel(false)}
                  onSave={async (values) => {
                    await createManualModel(selected.id, values);
                    await props.onRefresh();
                    setAddingModel(false);
                    setNotice("模型已添加");
                  }}
                /> : null}
                {editingModel && activeCapability === "primary" && selected ? <ModelProfileEditorDialog
                  model={editingModel}
                  open
                  busy={false}
                  onClose={() => setEditingModel(null)}
                  onSave={async (values) => {
                    await updateModelProfile(selected.id, editingModel.model_id, values);
                    await props.onRefresh();
                    setEditingModel(null);
                    setNotice("模型能力已保存");
                  }}
                /> : null}
              </> : <div className="new-connection-empty"><Settings size={28} /><strong>新增模型连接</strong><span>保存后即可测试地址并获取模型。</span></div>}
            </section>
      </div>
      {toast ? <div className={`settings-toast ${toast.kind}`} role={toast.kind === "error" ? "alert" : "status"} aria-live={toast.kind === "error" ? "assertive" : "polite"}>
        <span aria-hidden="true">{toast.kind === "error" ? "!" : "✓"}</span><p>{toast.message}</p>
        <button type="button" aria-label="关闭提示" onClick={() => setToast(null)}>×</button>
      </div> : null}
      <ConnectionTemplatePickerDialog
        open={templatePickerOpen}
        templates={providerTemplates}
        onClose={() => setTemplatePickerOpen(false)}
        onSelect={(template: ProviderTemplate | null) => {
          setDraft(template ? {
            name: template.name,
            provider: template.provider,
            base_url: template.base_url,
            api_key: "",
            enabled: true,
            wire_api: template.wire_api,
            template_id: template.template_id,
          } : EMPTY_DRAFT);
          setTemplatePickerOpen(false);
        }}
      />
      {selected ? <DeleteConnectionDialog
        open={deleteConfirmationOpen}
        connectionName={selected.name}
        busy={busy === "delete"}
        onOpenChange={setDeleteConfirmationOpen}
        onConfirm={() => {
          setDeleteConfirmationOpen(false);
          void run("delete", async () => {
            await deleteModelConnection(selected.id);
            const settings = await props.onRefresh();
            selectConnection(settings.connections[0] ?? null);
            setNotice("连接删除成功");
          });
        }}
      /> : null}
    </section>
  );
}

function emptyModelDraft(connection: ModelConnection): ModelProfile {
  return {
    connection_id: connection.id,
    model_id: "",
    display_name: "",
    context_window: null,
    max_output_tokens: null,
    supports_tools: null,
    supports_vision: null,
    supports_reasoning: null,
    reasoning_options: [],
    adapter: connection.default_adapter,
    metadata_source: "manual",
    metadata_updated_at: null,
    user_overrides: {},
    available: true,
    revision: 1,
    discovered_at: "",
    protocol: connection.wire_api ?? "chat_completions",
    capability_source: "manual",
    capability_confidence: "high",
    capabilities_json: {},
  };
}

function DeleteConnectionDialog(props: {
  open: boolean;
  connectionName: string;
  busy: boolean;
  onOpenChange: (open: boolean) => void;
  onConfirm: () => void;
}) {
  return <Dialog.Root open={props.open} onOpenChange={props.onOpenChange}>
    <Dialog.Portal>
      <Dialog.Overlay className="dialog-overlay confirmation-overlay" />
      <Dialog.Content className="connection-delete-dialog">
        <TriangleAlert size={22} aria-hidden="true" />
        <div>
          <Dialog.Title>删除连接“{props.connectionName}”？</Dialog.Title>
          <Dialog.Description>将删除连接配置、已获取的模型和数据库中的 API Key，此操作无法撤销。</Dialog.Description>
        </div>
        <div className="connection-delete-actions">
          <Dialog.Close asChild><button type="button" disabled={props.busy}>取消</button></Dialog.Close>
          <button type="button" className="confirm-delete" disabled={props.busy} onClick={props.onConfirm}>{props.busy ? "删除中" : "确认删除"}</button>
        </div>
      </Dialog.Content>
    </Dialog.Portal>
  </Dialog.Root>;
}

export function formatCapacity(value: number | null | undefined): string {
  if (!value) return "--";
  if (value >= 1_000_000) return `${Number((value / 1_000_000).toFixed(1))}M`;
  if (value >= 1_000) return `${Number((value / 1_000).toFixed(value >= 100_000 ? 0 : 1))}K`;
  return String(value);
}
