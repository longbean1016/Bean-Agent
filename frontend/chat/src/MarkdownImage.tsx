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
  // 只有整段都是图片时才合并成画廊；文字与图片混排时保留原始段落，
  // 避免画廊替换掉说明文字。
  const meaningfulChildren = Children.toArray(children).filter(
    (child) => typeof child !== "string" || child.trim().length > 0,
  );
  const imageElements = meaningfulChildren.filter(
    (child): child is ReactElement<MarkdownImageElementProps> =>
      isValidElement<MarkdownImageElementProps>(child) &&
      child.type === MarkdownImage &&
      typeof child.props.src === "string",
  );
  if (meaningfulChildren.length >= 2 && imageElements.length === meaningfulChildren.length) {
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
