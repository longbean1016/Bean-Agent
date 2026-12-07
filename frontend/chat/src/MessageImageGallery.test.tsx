import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { MessageImageGallery } from "./MessageImageGallery";
import { MarkdownImage, MarkdownImageParagraph } from "./MarkdownImage";

afterEach(cleanup);

describe("MessageImageGallery", () => {
  it("opens a preview and supports zoom, navigation and escape", async () => {
    render(
      <MessageImageGallery
        items={[
          { src: "/uploads/one.png", alt: "one" },
          { src: "/uploads/two.png", alt: "two" },
        ]}
      />,
    );

    const trigger = screen.getByRole("button", { name: "预览 one" });
    fireEvent.click(trigger);
    expect(screen.getByRole("dialog", { name: "one" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "one" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "下载图片" })).toHaveAttribute("download", "one");

    fireEvent.click(screen.getByRole("button", { name: "放大" }));
    expect(screen.getByRole("button", { name: "重置缩放" })).toHaveTextContent("150%");
    fireEvent.click(screen.getByRole("button", { name: "下一张图片" }));
    expect(screen.getByRole("img", { name: "two" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "重置缩放" })).toHaveTextContent("100%");

    fireEvent.keyDown(document, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByRole("dialog", { name: "one" })).not.toBeInTheDocument();
    });
    await waitFor(() => expect(trigger).toHaveFocus());
  });

  it("wraps markdown images with the shared preview interaction", async () => {
    render(<MarkdownImage src="/uploads/markdown.png" alt="markdown image" />);

    fireEvent.click(screen.getByRole("button", { name: "预览 markdown image" }));
    expect(screen.getByRole("dialog", { name: "markdown image" })).toBeInTheDocument();
  });

  it("shows a readable placeholder when a markdown image fails to load", () => {
    render(<MarkdownImage src="/uploads/markdown-broken.png" alt="markdown broken" />);

    fireEvent.error(screen.getByRole("img", { name: "markdown broken" }));
    expect(screen.getByText("图片加载失败")).toBeVisible();
    expect(screen.getByRole("button", { name: "预览 markdown broken" })).toBeDisabled();
  });

  it("keeps mixed markdown text and images as a normal paragraph", () => {
    render(
      <MarkdownImageParagraph>
        图片说明：
        <MarkdownImage src="/uploads/markdown-1.png" alt="markdown one" />
        <MarkdownImage src="/uploads/markdown-2.png" alt="markdown two" />
      </MarkdownImageParagraph>,
    );

    expect(screen.getByText("图片说明：")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "预览 markdown one" }));
    expect(screen.queryByRole("button", { name: "下一张图片" })).not.toBeInTheDocument();
  });

  it("groups consecutive markdown images into one preview sequence", () => {
    render(
      <MarkdownImageParagraph>
        <MarkdownImage src="/uploads/markdown-1.png" alt="markdown one" />
        <MarkdownImage src="/uploads/markdown-2.png" alt="markdown two" />
      </MarkdownImageParagraph>,
    );

    fireEvent.click(screen.getByRole("button", { name: "预览 markdown one" }));
    expect(screen.getByRole("button", { name: "下一张图片" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "下一张图片" }));
    expect(screen.getByRole("dialog", { name: "markdown two" })).toBeInTheDocument();
  });

  it("shows a readable placeholder when a gallery image fails to load", () => {
    render(<MessageImageGallery items={[{ src: "/uploads/broken.png", alt: "broken" }]} />);

    fireEvent.error(screen.getByRole("img", { name: "broken" }));
    expect(screen.getByText("图片加载失败")).toBeVisible();
    expect(screen.getByRole("button", { name: "预览 broken" })).toBeDisabled();
  });
});
