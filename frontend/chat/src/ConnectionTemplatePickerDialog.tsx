import * as Dialog from "@radix-ui/react-dialog";
import { Bot, ChevronRight, Plus } from "lucide-react";

import { MODEL_CONNECTION_TEMPLATE_GROUPS, type ModelConnectionTemplate } from "./modelConnectionTemplates";

function templateMark(template: ModelConnectionTemplate): string {
  const value = `${template.provider} ${template.name}`.toLocaleLowerCase();
  if (value.includes("deepseek")) return "DS";
  if (value.includes("qwen") || value.includes("dashscope")) return "QW";
  if (value.includes("anthropic")) return "AN";
  if (value.includes("openai")) return "OA";
  if (value.includes("moonshot") || value.includes("kimi")) return "KM";
  if (value.includes("zai") || value.includes("bigmodel") || value.includes("glm")) return "GL";
  if (value.includes("minimax")) return "MM";
  if (value.includes("xai") || value.includes("grok")) return "XA";
  if (value.includes("openrouter")) return "OR";
  return template.name.slice(0, 2).toLocaleUpperCase();
}

export function ConnectionTemplatePickerDialog(props: {
  open: boolean;
  onClose: () => void;
  onSelect: (template: ModelConnectionTemplate | null) => void;
}) {
  return <Dialog.Root open={props.open} onOpenChange={(open) => { if (!open) props.onClose(); }}>
    <Dialog.Portal>
      <Dialog.Overlay className="dialog-overlay" />
      <Dialog.Content className="connection-template-dialog">
        <header><Dialog.Title>添加模型连接</Dialog.Title><p>选择一个常用模板，或从空配置开始。</p></header>
        <div className="connection-template-groups">
          {MODEL_CONNECTION_TEMPLATE_GROUPS.map((group) => <section key={group.id}>
            <h3>{group.title}</h3>
            <div className="connection-template-grid">
              {group.id === "custom" ? <button type="button" className="connection-template-card custom" onClick={() => props.onSelect(null)}>
                <span className="connection-template-icon"><Plus size={18} aria-hidden="true" /></span>
                <span><strong>自定义连接</strong><small>手动填写地址、协议和适配器</small></span>
                <ChevronRight size={16} aria-hidden="true" />
              </button> : group.templates.map((template) => <button
                type="button"
                className="connection-template-card"
                key={template.id}
                onClick={() => props.onSelect(template)}
              >
                <span className="connection-template-icon" data-provider={template.provider}>
                  {templateMark(template)}
                </span>
                <span><strong>{template.name}</strong><small>{template.description}</small><em>{template.builtinModels.length} 个常用模型</em></span>
                <ChevronRight size={16} aria-hidden="true" />
              </button>)}
            </div>
          </section>)}
        </div>
        <footer><Dialog.Close asChild><button type="button">取消</button></Dialog.Close></footer>
      </Dialog.Content>
    </Dialog.Portal>
  </Dialog.Root>;
}
