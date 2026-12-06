import * as Dialog from "@radix-ui/react-dialog";
import { useEffect, useId, useState } from "react";

import { ModelAdapterSelect } from "./ModelAdapterSelect";
import { REASONING_CHOICES, updateReasoningOptions } from "./reasoning";
import { MODEL_WIRE_APIS, type ModelAdapterId, type ModelProfile, type ModelWireApi } from "./types";
import { WireApiSelect } from "./WireApiSelect";

export type ModelProfileUpdate = {
  model_id: string;
  display_name: string;
  context_window: number | null;
  max_output_tokens: number | null;
  supports_tools: boolean | null;
  supports_vision: boolean | null;
  supports_reasoning: boolean | null;
  reasoning_options: string[];
  adapter: ModelAdapterId;
  protocol?: ModelWireApi;
  inherit_protocol?: boolean;
  capabilities_json: Record<string, unknown>;
  enabled: boolean;
};

function asWireApi(value: string | undefined): ModelWireApi {
  return MODEL_WIRE_APIS.includes(value as ModelWireApi)
    ? value as ModelWireApi
    : "chat_completions";
}

function positiveInteger(value: string, label: string): number | null {
  const trimmed = value.trim();
  if (!trimmed) return null;
  const parsed = Number(trimmed);
  if (!Number.isInteger(parsed) || parsed <= 0) throw new Error(`${label}必须是正整数`);
  return parsed;
}

function asObject(value: unknown, label: string): Record<string, unknown> | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error(`高级能力 ${label} 必须是对象`);
  }
  return value as Record<string, unknown>;
}

function validateProtocols(value: Record<string, unknown>, label: string): void {
  const protocols = asObject(value.protocols, `${label}.protocols`);
  if (!protocols) return;
  for (const [protocol, capabilities] of Object.entries(protocols)) {
    if (!MODEL_WIRE_APIS.includes(protocol as ModelWireApi)) {
      throw new Error(`高级能力 ${label}.protocols 包含无效 Wire API`);
    }
    asObject(capabilities, `${label}.protocols.${protocol}`);
  }
}

function validateCapabilities(value: Record<string, unknown>): void {
  const reasoning = asObject(value.reasoning, "reasoning");
  if (reasoning) {
    const native = reasoning.native;
    if (native !== undefined && (!Array.isArray(native) || native.some((item) => typeof item !== "string"))) {
      throw new Error("高级能力 reasoning.native 必须是字符串数组");
    }
    asObject(reasoning.aliases, "reasoning.aliases");
  }
  const promptCache = asObject(value.prompt_cache, "prompt_cache");
  if (promptCache) {
    if (promptCache.key_policy !== undefined
      && !["omit", "session", "custom"].includes(String(promptCache.key_policy))) {
      throw new Error("高级能力 prompt_cache.key_policy 无效");
    }
    validateProtocols(promptCache, "prompt_cache");
  }
  const toolSchema = asObject(value.tool_schema, "tool_schema");
  if (toolSchema) {
    validateProtocols(toolSchema, "tool_schema");
    const protocols = toolSchema.protocols as Record<string, Record<string, unknown>> | undefined;
    for (const [protocol, capabilities] of Object.entries(protocols ?? {})) {
      const mode = capabilities.mode;
      if (mode !== undefined && !["explicit_epoch", "allowed_tools", "generic_dispatcher"].includes(String(mode))) {
        throw new Error(`高级能力 tool_schema.protocols.${protocol}.mode 无效`);
      }
    }
  }
}

export function ModelProfileEditorDialog(props: {
  model: ModelProfile;
  mode?: "add" | "edit";
  open: boolean;
  busy: boolean;
  onClose: () => void;
  onSave: (values: ModelProfileUpdate) => Promise<void>;
}) {
  const titleId = useId();
  const modelId = useId();
  const displayNameId = useId();
  const contextWindowId = useId();
  const maxOutputId = useId();
  const capabilitiesId = useId();
  const [modelIdentifier, setModelIdentifier] = useState(props.model.model_id);
  const [displayName, setDisplayName] = useState(props.model.display_name);
  const [enabled, setEnabled] = useState(props.model.enabled !== false);
  const [contextWindow, setContextWindow] = useState(
    props.model.context_window ? String(props.model.context_window) : "",
  );
  const [maxOutputTokens, setMaxOutputTokens] = useState(
    props.model.max_output_tokens ? String(props.model.max_output_tokens) : "",
  );
  const [supportsTools, setSupportsTools] = useState(props.model.supports_tools);
  const [supportsVision, setSupportsVision] = useState(props.model.supports_vision);
  const [supportsReasoning, setSupportsReasoning] = useState(props.model.supports_reasoning);
  const [reasoningOptions, setReasoningOptions] = useState(props.model.reasoning_options);
  const [adapter, setAdapter] = useState(props.model.adapter);
  const [overrideProtocol, setOverrideProtocol] = useState(
    Object.prototype.hasOwnProperty.call(props.model.user_overrides, "protocol"),
  );
  const [wireApi, setWireApi] = useState<ModelWireApi>(asWireApi(props.model.protocol));
  const [capabilitiesText, setCapabilitiesText] = useState(
    JSON.stringify(props.model.capabilities_json ?? {}, null, 2),
  );
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!props.open) return;
    setModelIdentifier(props.model.model_id);
    setDisplayName(props.model.display_name);
    setContextWindow(props.model.context_window ? String(props.model.context_window) : "");
    setMaxOutputTokens(props.model.max_output_tokens ? String(props.model.max_output_tokens) : "");
    // 保留 null 表示能力未知；只有用户显式操作复选框才写入布尔值。
    setSupportsTools(props.model.supports_tools);
    setSupportsVision(props.model.supports_vision);
    setSupportsReasoning(props.model.supports_reasoning);
    setReasoningOptions(props.model.reasoning_options);
    setAdapter(props.model.adapter);
    setOverrideProtocol(Object.prototype.hasOwnProperty.call(props.model.user_overrides, "protocol"));
    setWireApi(asWireApi(props.model.protocol));
    setCapabilitiesText(JSON.stringify(props.model.capabilities_json ?? {}, null, 2));
    setError("");
    setSaving(false);
  }, [props.model, props.open]);

  const toggleReasoningOption = (option: string, checked: boolean) => {
    setReasoningOptions((current) => updateReasoningOptions(current, option, checked));
  };

  const save = async () => {
    setError("");
    setSaving(true);
    // 先完成结构校验再调用接口；失败时保留整份草稿，避免用户重填高级能力。
    try {
      const parsedCapabilities = JSON.parse(capabilitiesText || "{}");
      if (!parsedCapabilities || typeof parsedCapabilities !== "object" || Array.isArray(parsedCapabilities)) {
        throw new Error("高级能力 JSON 必须是对象");
      }
      validateCapabilities(parsedCapabilities as Record<string, unknown>);
      const context = positiveInteger(contextWindow, "上下文窗口");
      const maxOutput = positiveInteger(maxOutputTokens, "最大输出 token");
      if (context && maxOutput && maxOutput >= context) {
        throw new Error("最大输出 token 必须小于上下文窗口");
      }
      if (!modelIdentifier.trim()) throw new Error("模型 ID 不能为空");
      if (!displayName.trim()) throw new Error("显示名称不能为空");
      await props.onSave({
        model_id: modelIdentifier.trim(),
        display_name: displayName.trim(),
        context_window: context,
        max_output_tokens: maxOutput,
        supports_tools: supportsTools,
        supports_vision: supportsVision,
        supports_reasoning: supportsReasoning,
        reasoning_options: supportsReasoning === false ? [] : reasoningOptions,
        adapter,
        enabled,
        ...(overrideProtocol ? { protocol: wireApi } : { inherit_protocol: true }),
        capabilities_json: parsedCapabilities as Record<string, unknown>,
      });
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "保存模型能力失败");
    } finally {
      setSaving(false);
    }
  };
  const isBusy = props.busy || saving;

  return <Dialog.Root open={props.open} onOpenChange={(open) => { if (!open && !isBusy) props.onClose(); }}>
    <Dialog.Portal>
      <Dialog.Overlay className="dialog-overlay" />
      <Dialog.Content className="model-capability-dialog" aria-labelledby={titleId}>
        <header>
          <div><Dialog.Title id={titleId}>{props.mode === "add" ? "添加模型" : `${props.model.display_name} 模型能力`}</Dialog.Title><p>集中配置容量、模态、工具、推理和协议能力。</p></div>
          <Dialog.Close asChild><button type="button" className="icon-button" aria-label="关闭模型能力编辑器" disabled={isBusy}>×</button></Dialog.Close>
        </header>
        <div className="model-capability-fields">
          <h3 className="model-capability-section-title">基础信息</h3>
          <label htmlFor={modelId}><span>模型 ID</span><input id={modelId} value={modelIdentifier} readOnly={props.mode !== "add"} onChange={(event) => setModelIdentifier(event.target.value)} /></label>
          <label htmlFor={displayNameId}><span>显示名称</span><input id={displayNameId} value={displayName} onChange={(event) => setDisplayName(event.target.value)} /></label>
          <label className="model-capability-enabled"><input type="checkbox" checked={enabled} onChange={(event) => setEnabled(event.target.checked)} />在模型选择器中启用</label>
          <h3 className="model-capability-section-title">容量</h3>
          <label htmlFor={contextWindowId}><span>上下文窗口</span><input id={contextWindowId} type="number" min="1" value={contextWindow} onChange={(event) => setContextWindow(event.target.value)} /></label>
          <label htmlFor={maxOutputId}><span>最大输出 token</span><input id={maxOutputId} type="number" min="1" value={maxOutputTokens} onChange={(event) => setMaxOutputTokens(event.target.value)} /></label>
          <h3 className="model-capability-section-title">输入能力</h3>
          <div className="model-capability-checkboxes">
            <label><input type="checkbox" checked={supportsVision === true} onChange={(event) => setSupportsVision(event.target.checked)} />支持视觉</label>
          </div>
          <h3 className="model-capability-section-title">工具能力</h3>
          <div className="model-capability-checkboxes">
            <label><input type="checkbox" checked={supportsTools === true} onChange={(event) => setSupportsTools(event.target.checked)} />支持工具</label>
          </div>
          <h3 className="model-capability-section-title">推理能力</h3>
          <fieldset className="model-reasoning-editor">
            <legend>推理能力</legend>
            <label className="model-reasoning-support"><input type="checkbox" checked={supportsReasoning === true} onChange={(event) => {
              setSupportsReasoning(event.target.checked);
              if (event.target.checked && !reasoningOptions.length) setReasoningOptions(["none", "enabled"]);
            }} />支持推理</label>
            {supportsReasoning === true ? <div className="model-reasoning-options">{REASONING_CHOICES.map((choice) => <label key={choice}><input type="checkbox" checked={reasoningOptions.includes(choice)} onChange={(event) => toggleReasoningOption(choice, event.target.checked)} />{choice}</label>)}</div> : null}
          </fieldset>
          <h3 className="model-capability-section-title">协议</h3>
          <div className="model-adapter-field"><span>模型适配器</span><ModelAdapterSelect value={adapter} ariaLabel="模型适配器" onChange={setAdapter} /></div>
          <div className="model-adapter-field"><span>连接 Wire API</span><label className="model-protocol-toggle"><input type="checkbox" checked={overrideProtocol} onChange={(event) => setOverrideProtocol(event.target.checked)} />覆盖连接 Wire API</label>{overrideProtocol ? <WireApiSelect value={wireApi} ariaLabel="模型 Wire API" onChange={setWireApi} /> : null}</div>
          <h3 className="model-capability-section-title">高级能力</h3>
          <label className="wide" htmlFor={capabilitiesId}><span>高级能力 JSON</span><textarea id={capabilitiesId} rows={7} value={capabilitiesText} onChange={(event) => setCapabilitiesText(event.target.value)} /></label>
          {error ? <p className="model-capability-error" role="alert">{error}</p> : null}
        </div>
        <footer><button type="button" onClick={props.onClose} disabled={isBusy}>取消</button><button type="button" className="primary-action" onClick={() => void save()} disabled={isBusy}>{isBusy ? "保存中" : "保存能力"}</button></footer>
      </Dialog.Content>
    </Dialog.Portal>
  </Dialog.Root>;
}
