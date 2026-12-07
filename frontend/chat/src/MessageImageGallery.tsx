import { useState } from "react";
import { ImagePreviewDialog, type ImagePreviewItem } from "./ImagePreviewDialog";
import { useImagePreviewTrigger } from "./useImagePreviewTrigger";
import "./imageGallery.css";

export function MessageImageGallery({ items }: { items: ImagePreviewItem[] }) {
  const preview = useImagePreviewTrigger();
  // 失败状态按源地址记录；React 复用节点时不能沿用上一张图的错误状态。
  const [failedSources, setFailedSources] = useState<Record<string, true>>({});

  return (
    <>
      <div className="attachment-gallery">
        {items.map((item, index) => (
          <button
            className={`image-attachment${failedSources[item.src] ? " failed" : ""}`}
            type="button"
            key={`${item.src}-${index}`}
            aria-label={`预览 ${item.alt}`}
            disabled={Boolean(failedSources[item.src])}
            onClick={(event) => preview.openPreview(index, event.currentTarget)}
          >
            {failedSources[item.src] ? (
              <span className="image-load-error">图片加载失败</span>
            ) : (
              <img
                src={item.src}
                alt={item.alt}
                onError={() => setFailedSources((current) => ({ ...current, [item.src]: true }))}
              />
            )}
          </button>
        ))}
      </div>
      <ImagePreviewDialog
        open={preview.open}
        items={items}
        initialIndex={preview.activeIndex}
        onOpenChange={preview.handleOpenChange}
      />
    </>
  );
}
