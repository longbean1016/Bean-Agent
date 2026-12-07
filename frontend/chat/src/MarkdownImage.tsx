import { Children, isValidElement, type ComponentPropsWithoutRef, type ReactElement, type ReactNode } from "react";
import { ImagePreviewDialog } from "./ImagePreviewDialog";
import { MessageImageGallery } from "./MessageImageGallery";
import { useImagePreviewTrigger } from "./useImagePreviewTrigger";
import "./imageGallery.css";

export function MarkdownImage({ src, alt, className, ...props }: ComponentPropsWithoutRef<"img">) {
  const preview = useImagePreviewTrigger();
  if (!src) return null;
  const label = alt || "图片";
  return (
    <>
      <button
        type="button"
        className="image-attachment markdown-image-attachment"
        aria-label={`预览 ${label}`}
        onClick={(event) => preview.openPreview(0, event.currentTarget)}
      >
        <img {...props} src={src} alt={label} className={className} />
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
