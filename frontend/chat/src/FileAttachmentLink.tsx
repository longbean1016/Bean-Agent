import { FileText } from "lucide-react";

export function FileAttachmentLink({ href, filename }: { href: string; filename: string }) {
  return <a className="file-attachment" href={href} target="_blank" rel="noreferrer"><FileText size={17} /><span>{filename}</span></a>;
}
