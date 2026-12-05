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
      return (
        <div className="md-code">
          {block.language ? <div className="md-code-lang">{block.language}</div> : null}
          <pre>
            <code>{block.text}</code>
          </pre>
        </div>
      );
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
