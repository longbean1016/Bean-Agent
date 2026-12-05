import * as Dialog from "@radix-ui/react-dialog";
import { useEffect, useId, useState } from "react";

import { ModelAdapterSelect } from "./ModelAdapterSelect";
import { REASONING_CHOICES } from "./reasoning";
import type { ModelAdapterId, ModelProfile, ModelWireApi } from "./types";
import { WireApiSelect } from "./WireApiSelect";

export type ModelProfileUpdate = {
  display_name: string;
  context_window: number | null;
  max_output_tokens: number | null;
  supports_tools: boolean;
  supports_vision: boolean;
  supports_reasoning: boolean;
  reasoning_options: string[];
  adapter: ModelAdapterId;
  protocol?: ModelWireApi;
  inherit_protocol?: boolean;
  capabilities_json: Record<string, unknown>;
};

function asWireApi(value: string | undefined): ModelWireApi {
  return value === "responses" ? "responses" : "chat_completions";
}

function positiveInteger(value: string, label: string): number | null {
  const trimmed = value.trim();
  if (!trimmed) return null;
  const parsed = Number(trimmed);
  if (!Number.isInteger(parsed) || parsed <= 0) throw new Error(`${label}必须是正整数`);
  return parsed;
}

export function ModelProfileEditorDialog(props: {
  model: ModelProfile;
  open: boolean;
  busy: boolean;
  onClose: () => void;
  onSave: (values: ModelProfileUpdate) => Promise<void>;
}) {
  const titleId = useId();
  const displayNameId = useId();
  const contextWindowId = useId();
  const maxOutputId = useId();
  const capabilitiesId = useId();
  const [displayName, setDisplayName] = useState(props.model.display_name);
  const [contextWindow, setContextWindow] = useState(
    props.model.context_window ? String(props.model.context_window) : "",
  );
  const [maxOutputTokens, setMaxOutputTokens] = useState(
    props.model.max_output_tokens ? String(props.model.max_output_tokens) : "",
  );
  const [supportsTools, setSupportsTools] = useState(props.model.supports_tools === true);
  const [supportsVision, setSupportsVision] = useState(props.model.supports_vision === true);
  const [supportsReasoning, setSupportsReasoning] = useState(props.model.supports_reasoning === true);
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
    setDisplayName(props.model.display_name);
    setContextWindow(props.model.context_window ? String(props.model.context_window) : "");
    setMaxOutputTokens(props.model.max_output_tokens ? String(props.model.max_output_tokens) : "");
    setSupportsTools(props.model.supports_tools === true);
    setSupportsVision(props.model.supports_vision === true);
    setSupportsReasoning(props.model.supports_reasoning === true);
    setReasoningOptions(props.model.reasoning_options);
    setAdapter(props.model.adapter);
    setOverrideProtocol(Object.prototype.hasOwnProperty.call(props.model.user_overrides, "protocol"));
    setWireApi(asWireApi(props.model.protocol));
    setCapabilitiesText(JSON.stringify(props.model.capabilities_json ?? {}, null, 2));
    setError("");
    setSaving(false);
  }, [props.model, props.open]);

  const toggleReasoningOption = (option: string, checked: boolean) => {
    setReasoningOptions((current) => {
      if (!checked) return current.filter((item) => item !== option);
      if (option === "enabled") {
        return REASONING_CHOICES.filter((item) => item === "none" || item === "enabled");
      }
      const withoutToggle = current.filter((item) => item !== "enabled");
      return REASONING_CHOICES.filter((item) => withoutToggle.includes(item) || item === option);
    });
  };

  const save = async () => {
    setError("");
    setSaving(true);
    try {
      const parsedCapabilities = JSON.parse(capabilitiesText || "{}");
      if (!parsedCapabilities || typeof parsedCapabilities !== "object" || Array.isArray(parsedCapabilities)) {
        throw new Error("高级能力 JSON 必须是对象");
      }
      const context = positiveInteger(contextWindow, "上下文窗口");
      const maxOutput = positiveInteger(maxOutputTokens, "最大输出 token");
      if (context && maxOutput && maxOutput >= context) {
        throw new Error("最大输出 token 必须小于上下文窗口");
      }
      if (!displayName.trim()) throw new Error("显示名称不能为空");
      await props.onSave({
        display_name: displayName.trim(),
        context_window: context,
        max_output_tokens: maxOutput,
        supports_tools: supportsTools,
        supports_vision: supportsVision,
        supports_reasoning: supportsReasoning,
        reasoning_options: supportsReasoning ? reasoningOptions : [],
        adapter,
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
          <div><Dialog.Title id={titleId}>{props.model.display_name} 模型能力</Dialog.Title><p>集中配置容量、模态、工具、推理和协议能力。</p></div>
          <Dialog.Close asChild><button type="button" className="icon-button" aria-label="关闭模型能力编辑器" disabled={isBusy}>×</button></Dialog.Close>
        </header>
        <div className="model-capability-fields">
          <label htmlFor={displayNameId}><span>显示名称</span><input id={displayNameId} value={displayName} onChange={(event) => setDisplayName(event.target.value)} /></label>
          <label htmlFor={contextWindowId}><span>上下文窗口</span><input id={contextWindowId} type="number" min="1" value={contextWindow} onChange={(event) => setContextWindow(event.target.value)} /></label>
          <label htmlFor={maxOutputId}><span>最大输出 token</span><input id={maxOutputId} type="number" min="1" value={maxOutputTokens} onChange={(event) => setMaxOutputTokens(event.target.value)} /></label>
          <div className="model-capability-checkboxes">
            <label><input type="checkbox" checked={supportsTools} onChange={(event) => setSupportsTools(event.target.checked)} />支持工具</label>
            <label><input type="checkbox" checked={supportsVision} onChange={(event) => setSupportsVision(event.target.checked)} />支持视觉</label>
          </div>
          <div className="model-adapter-field"><span>模型适配器</span><ModelAdapterSelect value={adapter} ariaLabel="模型适配器" onChange={setAdapter} /></div>
          <div className="model-adapter-field"><span>连接 Wire API</span><label className="model-protocol-toggle"><input type="checkbox" checked={overrideProtocol} onChange={(event) => setOverrideProtocol(event.target.checked)} />覆盖连接 Wire API</label>{overrideProtocol ? <WireApiSelect value={wireApi} ariaLabel="模型 Wire API" onChange={setWireApi} /> : null}</div>
          <fieldset className="model-reasoning-editor">
            <legend>推理能力</legend>
            <label className="model-reasoning-support"><input type="checkbox" checked={supportsReasoning} onChange={(event) => {
              setSupportsReasoning(event.target.checked);
              if (event.target.checked && !reasoningOptions.length) setReasoningOptions(["none", "enabled"]);
            }} />支持推理</label>
            {supportsReasoning ? <div className="model-reasoning-options">{REASONING_CHOICES.map((choice) => <label key={choice}><input type="checkbox" checked={reasoningOptions.includes(choice)} onChange={(event) => toggleReasoningOption(choice, event.target.checked)} />{choice}</label>)}</div> : null}
          </fieldset>
          <label className="wide" htmlFor={capabilitiesId}><span>高级能力 JSON</span><textarea id={capabilitiesId} rows={7} value={capabilitiesText} onChange={(event) => setCapabilitiesText(event.target.value)} /></label>
          {error ? <p className="model-capability-error" role="alert">{error}</p> : null}
        </div>
        <footer><button type="button" onClick={props.onClose} disabled={isBusy}>取消</button><button type="button" className="primary-action" onClick={() => void save()} disabled={isBusy}>{isBusy ? "保存中" : "保存能力"}</button></footer>
      </Dialog.Content>
    </Dialog.Portal>
  </Dialog.Root>;
}
