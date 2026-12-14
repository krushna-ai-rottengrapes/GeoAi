"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

/** Assistant answers: GitHub-flavoured Markdown (tables, lists, code). Raw HTML is not rendered. */
export function Markdown({ children }: { children: string }) {
  return (
    <div className="md">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children: label }) => (
            <a href={href} target="_blank" rel="noreferrer">
              {label}
            </a>
          ),
          table: ({ children: rows }) => (
            <div className="table-wrap md-table">
              <table>{rows}</table>
            </div>
          ),
        }}
      >
        {children}
      </ReactMarkdown>
    </div>
  );
}
