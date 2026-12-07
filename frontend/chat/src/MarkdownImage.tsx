import { Children, isValidElement, useState, type ComponentPropsWithoutRef, type ReactElement, type ReactNode } from "react";
import { ImagePreviewDialog } from "./ImagePreviewDialog";
import { MessageImageGallery } from "./MessageImageGallery";
import { useImagePreviewTrigger } from "./useImagePreviewTrigger";
import "./imageGallery.css";

export function MarkdownImage({ src, alt, className, ...props }: ComponentPropsWithoutRef<"img">) {
  const preview = useImagePreviewTrigger();
  const [failed, setFailed] = useState(false);
  if (!src) return null;
  const label = alt || "图片";
  return (
    <>
      <button
        type="button"
        className="image-attachment markdown-image-attachment"
        aria-label={`预览 ${label}`}
        disabled={failed}
        onClick={(event) => preview.openPreview(0, event.currentTarget)}
      >
        {failed ? (
          <span className="image-load-error">图片加载失败</span>
        ) : (
          <img
            {...props}
            src={src}
            alt={label}
            className={className}
            onError={(event) => {
              setFailed(true);
              props.onError?.(event);
            }}
          />
        )}
      </button>
      <ImagePreviewDialog
        open={preview.open}
        items={[{ src, alt: label, filename: label }]}
        initialIndex={0}
        onOpenChange={preview.handleOpenChange}
      />
    </>
  );
}

type MarkdownImageElementProps = {
  src?: string;
  alt?: string;
};

export function MarkdownImageParagraph({ children }: { children?: ReactNode }) {
  // 只有同一段落中直接相邻的 Markdown 图片才合并成画廊；普通文本段落保持原样，
  // 避免把带说明文字的图片误当成纯图片组。
  const imageElements = Children.toArray(children).filter(
    (child): child is ReactElement<MarkdownImageElementProps> =>
      isValidElement<MarkdownImageElementProps>(child) &&
      child.type === MarkdownImage &&
      typeof child.props.src === "string",
  );
  if (imageElements.length >= 2) {
    return (
      <MessageImageGallery
        items={imageElements.map((element) => ({
          src: element.props.src ?? "",
          alt: element.props.alt || "图片",
          filename: element.props.alt || "图片",
        }))}
      />
    );
  }
  return <p>{children}</p>;
}
