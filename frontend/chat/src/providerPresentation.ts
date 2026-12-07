export function providerMark(provider: string, name: string): string {
  const value = `${provider} ${name}`.toLocaleLowerCase();
  if (value.includes("deepseek")) return "DS";
  if (value.includes("qwen") || value.includes("dashscope")) return "QW";
  if (value.includes("anthropic") || value.includes("claude")) return "AN";
  if (value.includes("openai")) return "OA";
  if (value.includes("moonshot") || value.includes("kimi")) return "KM";
  if (value.includes("bigmodel") || value.includes("zai") || value.includes("glm") || value.includes("z.ai")) return "GL";
  if (value.includes("minimax")) return "MM";
  if (value.includes("xai") || value.includes("grok")) return "XA";
  if (value.includes("openrouter")) return "OR";
  return name.trim().slice(0, 2).toLocaleUpperCase() || "AI";
}
