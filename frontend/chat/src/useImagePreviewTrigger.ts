import { useRef, useState } from "react";

export function useImagePreviewTrigger() {
  const [open, setOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  const openPreview = (index: number, trigger: HTMLButtonElement) => {
    triggerRef.current = trigger;
    setActiveIndex(index);
    setOpen(true);
  };

  const handleOpenChange = (nextOpen: boolean) => {
    setOpen(nextOpen);
    if (!nextOpen) {
      // 预览关闭后把焦点还给触发的缩略图，保证键盘用户不会丢失当前位置。
      window.setTimeout(() => triggerRef.current?.focus(), 0);
    }
  };

  return { open, activeIndex, openPreview, handleOpenChange };
}
