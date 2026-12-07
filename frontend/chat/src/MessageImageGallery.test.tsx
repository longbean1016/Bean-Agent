import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { MessageImageGallery } from "./MessageImageGallery";
import { MarkdownImage } from "./MarkdownImage";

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
});
