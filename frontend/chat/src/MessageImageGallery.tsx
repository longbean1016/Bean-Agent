import { useRef, useState } from "react";
import { FileText } from "lucide-react";
import { ImagePreviewDialog, type ImagePreviewItem } from "./ImagePreviewDialog";
import "./imageGallery.css";

export function MessageImageGallery({ items }: { items: ImagePreviewItem[] }) {
  const [open, setOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  return (
    <>
      <div className="attachment-gallery">
        {items.map((item, index) => (
          <button
            className="image-attachment"
            type="button"
            key={`${item.src}-${index}`}
            aria-label={`预览 ${item.alt}`}
            onClick={(event) => {
              triggerRef.current = event.currentTarget;
              setActiveIndex(index);
              setOpen(true);
            }}
          >
            <img src={item.src} alt={item.alt} />
          </button>
        ))}
      </div>
      <ImagePreviewDialog
        open={open}
        items={items}
        initialIndex={activeIndex}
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

export function FileAttachmentLink({ href, filename }: { href: string; filename: string }) {
  return <a className="file-attachment" href={href} target="_blank" rel="noreferrer"><FileText size={17} /><span>{filename}</span></a>;
}
