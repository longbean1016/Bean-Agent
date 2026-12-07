import { useRef, useState } from "react";
import type { ComponentPropsWithoutRef } from "react";
import { ImagePreviewDialog } from "./ImagePreviewDialog";
import "./imageGallery.css";

export function MarkdownImage({ src, alt, className, ...props }: ComponentPropsWithoutRef<"img">) {
  const [open, setOpen] = useState(false);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  if (!src) return null;
  const label = alt || "图片";
  return (
    <>
      <button
        type="button"
        className="image-attachment markdown-image-attachment"
        aria-label={`预览 ${label}`}
        onClick={(event) => {
          triggerRef.current = event.currentTarget;
          setOpen(true);
        }}
      >
        <img {...props} src={src} alt={label} className={className} />
      </button>
      <ImagePreviewDialog
        open={open}
        items={[{ src, alt: label, filename: label }]}
        initialIndex={0}
        onOpenChange={(nextOpen) => {
          setOpen(nextOpen);
          if (!nextOpen) {
            window.setTimeout(() => triggerRef.current?.focus(), 0);
          }
        }}
      />
    </>
  );
}
