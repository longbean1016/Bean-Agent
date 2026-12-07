import { Image } from "lucide-react";

export function VisionCapabilityBadge() {
  return (
    <span
      className="model-capability-badge"
      data-model-capability="vision"
      aria-label="支持视觉输入"
      title="支持视觉输入"
    >
      <Image size={11} aria-hidden="true" />
      视觉
    </span>
  );
}
