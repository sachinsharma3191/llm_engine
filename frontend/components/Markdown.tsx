"use client";

import { useState } from "react";
import { type Block, type Inline, parseMarkdown } from "@/lib/markdown";

function Inlines({ parts }: { parts: Inline[] }) {
  return (
    <>
      {parts.map((part, index) => {
        if (part.kind === "bold") return <strong key={index}>{part.text}</strong>;
        if (part.kind === "code") return <code key={index}>{part.text}</code>;
        return <span key={index}>{part.text}</span>;
      })}
    </>
  );
}

/** A fenced code block with its own copy button, so the code can be copied without the rest of the reply. */
function CodeBlock({ language, text }: { language: string; text: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };
  return (
    <div className="md-code">
      <div className="md-code-bar">
        <span className="md-code-lang">{language}</span>
        <button type="button" className="ghost small-button" aria-label="Copy code" onClick={() => void copy()}>
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre>
        <code>{text}</code>
      </pre>
    </div>
  );
}

function BlockView({ block }: { block: Block }) {
  switch (block.kind) {
    case "heading": {
      const Tag = `h${Math.min(block.level + 2, 6)}` as "h3";
      return (
        <Tag className="md-heading">
          <Inlines parts={block.inlines} />
        </Tag>
      );
    }
    case "list": {
      const Tag = block.ordered ? "ol" : "ul";
      return (
        <Tag className="md-list">
          {block.items.map((item, index) => (
            <li key={index}>
              <Inlines parts={item} />
            </li>
          ))}
        </Tag>
      );
    }
    case "code":
      return <CodeBlock language={block.language} text={block.text} />;
    case "paragraph":
      return (
        <p>
          <Inlines parts={block.inlines} />
        </p>
      );
  }
}

/** Renders a model reply as text elements only. Nothing from the reply is parsed as HTML. */
export function Markdown({ source }: { source: string }) {
  return (
    <div className="md">
      {parseMarkdown(source).map((block, index) => (
        <BlockView key={index} block={block} />
      ))}
    </div>
  );
}
