// @vitest-environment node
import { describe, expect, it } from "vitest";
import { parseInline, parseMarkdown } from "@/lib/markdown";

describe("parseInline", () => {
  it("splits bold and code and keeps plain text", () => {
    expect(parseInline("use **bold** and `code` here")).toEqual([
      { kind: "text", text: "use " },
      { kind: "bold", text: "bold" },
      { kind: "text", text: " and " },
      { kind: "code", text: "code" },
      { kind: "text", text: " here" },
    ]);
  });

  it("leaves unclosed markers as text", () => {
    expect(parseInline("a **open and `tick")).toEqual([{ kind: "text", text: "a **open and `tick" }]);
  });
});

describe("parseMarkdown", () => {
  it("parses headings, paragraphs and lists", () => {
    const blocks = parseMarkdown("### Title\nfirst line\nsecond line\n\n- one\n- two\n\n1. a\n2. b");
    expect(blocks).toEqual([
      { kind: "heading", level: 3, inlines: [{ kind: "text", text: "Title" }] },
      { kind: "paragraph", inlines: [{ kind: "text", text: "first line second line" }] },
      { kind: "list", ordered: false, items: [[{ kind: "text", text: "one" }], [{ kind: "text", text: "two" }]] },
      { kind: "list", ordered: true, items: [[{ kind: "text", text: "a" }], [{ kind: "text", text: "b" }]] },
    ]);
  });

  it("keeps fenced code verbatim and treats an unclosed fence as code to the end", () => {
    const closed = parseMarkdown("```ts\nconst x = 1;\n<b>not html</b>\n```");
    expect(closed).toEqual([{ kind: "code", language: "ts", text: "const x = 1;\n<b>not html</b>" }]);
    const streaming = parseMarkdown("```zig\nconst a = 2;");
    expect(streaming).toEqual([{ kind: "code", language: "zig", text: "const a = 2;" }]);
  });

  it("never returns HTML, even when the reply contains markup", () => {
    const blocks = parseMarkdown("<script>alert(1)</script>");
    expect(blocks).toEqual([{ kind: "paragraph", inlines: [{ kind: "text", text: "<script>alert(1)</script>" }] }]);
  });
});
