import * as Dialog from "@radix-ui/react-dialog";
import { Bot, ChevronRight, Plus } from "lucide-react";

import { providerMark } from "./providerPresentation";
import type { ProviderTemplate } from "./types";

export function ConnectionTemplatePickerDialog(props: {
  open: boolean;
  templates: ProviderTemplate[];
  onClose: () => void;
  onSelect: (template: ProviderTemplate | null) => void;
}) {
  return <Dialog.Root open={props.open} onOpenChange={(open) => { if (!open) props.onClose(); }}>
    <Dialog.Portal>
      <Dialog.Overlay className="dialog-overlay" />
      <Dialog.Content className="connection-template-dialog">
        <header><Dialog.Title>添加模型连接</Dialog.Title><p>选择一个后端提供的供应商模板，或从空配置开始。</p></header>
        <div className="connection-template-groups">
          <section>
            <h3>内置模板</h3>
            <div className="connection-template-grid">
              {props.templates.map((template) => <button
                type="button"
                className="connection-template-card"
                key={template.template_id}
                onClick={() => props.onSelect(template)}
              >
                <span className="connection-template-icon" data-provider={template.provider}>
                  {providerMark(template.provider, template.name)}
                </span>
                <span><strong>{template.name}</strong><small>{template.description}</small><em>{template.models.length} 个内置模型</em></span>
                <ChevronRight size={16} aria-hidden="true" />
              </button>)}
            </div>
          </section>
          <section>
            <h3>自定义连接</h3>
            <div className="connection-template-grid">
              <button type="button" className="connection-template-card custom" onClick={() => props.onSelect(null)}>
                <span className="connection-template-icon"><Plus size={18} aria-hidden="true" /></span>
                <span><strong>自定义连接</strong><small>手动填写地址、协议和适配器</small></span>
                <ChevronRight size={16} aria-hidden="true" />
              </button>
            </div>
          </section>
        </div>
        <footer><Dialog.Close asChild><button type="button">取消</button></Dialog.Close></footer>
      </Dialog.Content>
    </Dialog.Portal>
  </Dialog.Root>;
}
