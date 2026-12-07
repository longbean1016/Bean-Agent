import * as Dialog from "@radix-ui/react-dialog";
import { ChevronLeft, ChevronRight, Download, Minus, Plus, RotateCcw, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

export type ImagePreviewItem = {
  src: string;
  alt: string;
  filename?: string;
};

type ImagePreviewDialogProps = {
  open: boolean;
  items: ImagePreviewItem[];
  initialIndex: number;
  onOpenChange: (open: boolean) => void;
};

type Point = { x: number; y: number };

export function ImagePreviewDialog({ open, items, initialIndex, onOpenChange }: ImagePreviewDialogProps) {
  const [index, setIndex] = useState(initialIndex);
  // 缩放范围固定为 50%~300%；切换图片必须重置视图，避免上一张的
  // 拖拽偏移污染下一张图片。
  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState<Point>({ x: 0, y: 0 });
  const [imageFailed, setImageFailed] = useState(false);
  const dragRef = useRef<{ pointerId: number; start: Point; origin: Point } | null>(null);
  const item = items[index];
  const hasMultiple = items.length > 1;

  useEffect(() => {
    if (!open) return;
    setIndex(Math.min(Math.max(initialIndex, 0), Math.max(items.length - 1, 0)));
    setScale(1);
    setOffset({ x: 0, y: 0 });
    setImageFailed(false);
  }, [initialIndex, items.length, open]);

  const resetView = () => {
    // 重置必须同时恢复缩放和位移，否则图片仍会停在旧拖拽位置。
    setScale(1);
    setOffset({ x: 0, y: 0 });
  };

  const changeZoom = (delta: number) => {
    setScale((current) => Math.min(3, Math.max(0.5, current + delta)));
    setOffset({ x: 0, y: 0 });
  };

  const move = (direction: -1 | 1) => {
    if (!hasMultiple) return;
    setIndex((current) => (current + direction + items.length) % items.length);
    resetView();
    setImageFailed(false);
  };

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      // 预览层独占方向键与缩放快捷键；Escape 显式关闭，配合触发器焦点恢复。
      if (event.defaultPrevented) return;
      if (event.key === "ArrowLeft") { event.preventDefault(); move(-1); }
      if (event.key === "ArrowRight") { event.preventDefault(); move(1); }
      if (event.key === "+" || event.key === "=") { event.preventDefault(); changeZoom(0.5); }
      if (event.key === "-") { event.preventDefault(); changeZoom(-0.5); }
      if (event.key === "0") { event.preventDefault(); resetView(); }
      if (event.key === "Escape") { event.preventDefault(); onOpenChange(false); }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [items.length, open, onOpenChange]);

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="image-preview-overlay" />
        <Dialog.Content
          className="image-preview-dialog"
          aria-label="图片预览"
          onPointerDown={(event) => {
            // 只有放大后才允许拖拽，避免普通点击缩略图时产生意外位移。
            if (scale <= 1) return;
            if (event.button !== 0) return;
            event.currentTarget.setPointerCapture(event.pointerId);
            dragRef.current = {
              pointerId: event.pointerId,
              start: { x: event.clientX, y: event.clientY },
              origin: offset,
            };
          }}
          onPointerMove={(event) => {
            const drag = dragRef.current;
            if (!drag || drag.pointerId !== event.pointerId) return;
            setOffset({
              x: drag.origin.x + event.clientX - drag.start.x,
              y: drag.origin.y + event.clientY - drag.start.y,
            });
          }}
          onPointerUp={(event) => {
            if (dragRef.current?.pointerId === event.pointerId) {
              dragRef.current = null;
              event.currentTarget.releasePointerCapture(event.pointerId);
            }
          }}
          onWheel={(event) => {
            event.preventDefault();
            changeZoom(event.deltaY > 0 ? -0.25 : 0.25);
          }}
        >
          <Dialog.Title className="image-preview-title">{item?.filename || item?.alt || "图片预览"}</Dialog.Title>
          <Dialog.Close asChild>
            <button className="image-preview-icon" type="button" aria-label="关闭"><X size={20} /></button>
          </Dialog.Close>
          {hasMultiple ? (
            <>
              <button className="image-preview-nav previous" type="button" aria-label="上一张图片" onClick={() => move(-1)}><ChevronLeft /></button>
              <button className="image-preview-nav next" type="button" aria-label="下一张图片" onClick={() => move(1)}><ChevronRight /></button>
            </>
          ) : null}
          {item ? (
            <div className="image-preview-stage">
              {imageFailed ? (
                <p className="image-preview-error" role="alert">图片加载失败</p>
              ) : (
                <img
                  className="image-preview-image"
                  src={item.src}
                  alt={item.alt}
                  draggable={false}
                  onError={() => setImageFailed(true)}
                  style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})` }}
                />
              )}
            </div>
          ) : null}
          <div className="image-preview-toolbar">
            <button type="button" className="image-preview-icon" aria-label="缩小" onClick={() => changeZoom(-0.5)}><Minus size={18} /></button>
            <button type="button" className="image-preview-zoom" aria-label="重置缩放" onClick={resetView}>{Math.round(scale * 100)}%</button>
            <button type="button" className="image-preview-icon" aria-label="放大" onClick={() => changeZoom(0.5)}><Plus size={18} /></button>
            {item ? (
              <a className="image-preview-icon" aria-label="下载图片" href={item.src} download={item.filename || item.alt}><Download size={18} /></a>
            ) : null}
            <button type="button" className="image-preview-icon image-preview-reset" aria-label="重置视图" onClick={resetView}><RotateCcw size={18} /></button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
