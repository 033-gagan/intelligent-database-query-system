import React, { useState } from "react";

function splitMarkdownRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function isSeparatorRow(line) {
  return /^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$/.test(line.trim());
}

function stripLatex(text) {
  let out = String(text);
  out = out.replace(/\\textbf\{([^{}]*)\}/g, "**$1**");
  for (let pass = 0; pass < 3; pass += 1) {
    out = out.replace(/\\(?:text|mathrm|mathbf|mathit|operatorname|mathcal)\{([^{}]*)\}/g, "$1");
    out = out.replace(/\\frac\{([^{}]*)\}\{([^{}]*)\}/g, "($1)/($2)");
  }
  out = out.replace(/\$\$([\s\S]*?)\$\$/g, "$1");
  out = out.replace(/\\\[([\s\S]*?)\\\]/g, "$1");
  out = out.replace(/\\\(([\s\S]*?)\\\)/g, "$1");
  out = out.replace(/\$([^\d$\n][^$\n]*?|[^$\n]*?[\\^_{}=<>][^$\n]*?)\$/g, "$1");
  out = out
    .replace(/\\times\b/g, "×")
    .replace(/\\cdot\b/g, "·")
    .replace(/\\leq\b/g, "<=")
    .replace(/\\geq\b/g, ">=")
    .replace(/\\neq\b/g, "!=")
    .replace(/\\approx\b/g, "≈")
    .replace(/\\rightarrow\b|\\to\b/g, "->");
  return out;
}

function renderInlineBold(text) {
  const parts = String(text).split(/(\*\*[^*\n]+?\*\*)/g);
  return parts.map((part, idx) =>
    part.startsWith("**") && part.endsWith("**") && part.length > 4 ? (
      <strong key={idx}>{part.slice(2, -2)}</strong>
    ) : (
      part
    )
  );
}

const UL_RE = /^\s*[-*•]\s+(.+)$/;
const OL_RE = /^\s*(\d+)[.)]\s+(.+)$/;

function RichAnswerBody({ text }) {
  if (!text) return null;
  const lines = stripLatex(text).split(/\r?\n/);
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const isTableStart =
      i + 1 < lines.length &&
      lines[i].includes("|") &&
      isSeparatorRow(lines[i + 1]);

    if (isTableStart) {
      const headers = splitMarkdownRow(lines[i]);
      const rows = [];
      i += 2;
      while (i < lines.length && lines[i].includes("|") && lines[i].trim() !== "") {
        rows.push(splitMarkdownRow(lines[i]));
        i += 1;
      }
      blocks.push({ type: "table", headers, rows });
      continue;
    }

    if (UL_RE.test(lines[i])) {
      const items = [];
      while (i < lines.length && UL_RE.test(lines[i])) {
        items.push(lines[i].match(UL_RE)[1]);
        i += 1;
      }
      blocks.push({ type: "ul", items });
      continue;
    }

    if (OL_RE.test(lines[i])) {
      const firstMatch = lines[i].match(OL_RE);
      const start = Number(firstMatch[1]);
      const items = [];
      while (i < lines.length && OL_RE.test(lines[i])) {
        items.push(lines[i].match(OL_RE)[2]);
        i += 1;
      }
      blocks.push({ type: "ol", start, items });
      continue;
    }

    const textLines = [];
    while (
      i < lines.length &&
      !(i + 1 < lines.length && lines[i].includes("|") && isSeparatorRow(lines[i + 1])) &&
      !UL_RE.test(lines[i]) &&
      !OL_RE.test(lines[i])
    ) {
      textLines.push(lines[i]);
      i += 1;
    }
    const joined = textLines.join("\n");
    if (joined.trim()) {
      blocks.push({ type: "text", content: joined });
    }
  }

  return (
    <div className="answer-body">
      {blocks.map((block, idx) => {
        if (block.type === "table") {
          return (
            <div key={idx} style={{ overflowX: "auto", margin: "8px 0", whiteSpace: "normal" }}>
              <table className="answer-table">
                <thead>
                  <tr>
                    {block.headers.map((h, hIdx) => (
                      <th key={hIdx}>{renderInlineBold(h)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {block.rows.map((row, rIdx) => (
                    <tr key={rIdx}>
                      {block.headers.map((_, cIdx) => (
                        <td key={cIdx}>{renderInlineBold(row[cIdx] ?? "")}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }
        if (block.type === "ul") {
          return (
            <ul key={idx} style={{ margin: "6px 0 6px 20px", padding: 0, whiteSpace: "normal" }}>
              {block.items.map((item, itemIdx) => (
                <li key={itemIdx} style={{ marginBottom: 4 }}>
                  {renderInlineBold(item)}
                </li>
              ))}
            </ul>
          );
        }
        if (block.type === "ol") {
          return (
            <ol
              key={idx}
              start={block.start}
              style={{ margin: "6px 0 6px 20px", padding: 0, whiteSpace: "normal" }}
            >
              {block.items.map((item, itemIdx) => (
                <li key={itemIdx} style={{ marginBottom: 4 }}>
                  {renderInlineBold(item)}
                </li>
              ))}
            </ol>
          );
        }
        return <div key={idx}>{renderInlineBold(block.content)}</div>;
      })}
    </div>
  );
}

function normalizeWhitespace(value) {
  return String(value || "").replace(/\s+/g, " ").trim();
}

function normalizePipeRow(value) {
  return normalizeWhitespace(value)
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim())
    .join(" | ");
}

export function isConflictClaimQuoted(source, citations = []) {
  const cleanClaim = normalizeWhitespace(source?.claim).replace(/^["']+|["']+$/g, "").trim();
  if (!cleanClaim) return false;
  const target = cleanClaim.toLowerCase();
  const pipeTarget = cleanClaim.includes("|") ? normalizePipeRow(cleanClaim).toLowerCase() : target;

  const matchingCitations = (citations || []).filter(
    (c) =>
      c.document_name === source.document_name &&
      Number(c.version_number) === Number(source.version_number) &&
      Number(c.page_number) === Number(source.page_number)
  );
  const pool = matchingCitations.length > 0 ? matchingCitations : citations || [];

  return pool.some((cite) => {
    const rawSnippet = String(cite?.snippet || "");
    if (!rawSnippet) return false;
    const normSnippet = normalizeWhitespace(rawSnippet).toLowerCase();
    if (normSnippet.includes(target)) return true;

    return rawSnippet.split(/\r?\n/).some((line) => {
      if (!line.includes("|")) return false;
      const normRow = normalizePipeRow(line).toLowerCase();
      return normRow.includes(pipeTarget) || normRow.replace(/\s*\|\s*/g, " ").includes(target);
    });
  });
}

export function formatConflictSource(source, citations = []) {
  const cleanClaim = normalizeWhitespace(source?.claim).replace(/^["']+|["']+$/g, "").trim();
  const prefix = `${source.document_name} v${source.version_number} p.${source.page_number}`;
  if (!cleanClaim) return prefix;
  if (isConflictClaimQuoted(source, citations)) {
    return `${prefix}: "${cleanClaim}"`;
  }
  return `${prefix}: ${cleanClaim}`;
}

export default function AnswerCard({ message }) {
  const [showEvidence, setShowEvidence] = useState(false);
  const structured = message.structured_response;

  if (!structured) {
    return (
      <div className="answer-card">
        <RichAnswerBody text={message.content} />
      </div>
    );
  }

  return (
    <div className="answer-card">
      <RichAnswerBody text={structured.answer || message.content} />

      {structured.insufficient_information && (
        <div className="alert-box alert-warning">
          <strong>Insufficient Information:</strong>{" "}
          {structured.missing_information_details ||
            "The uploaded documents do not contain enough evidence to answer fully."}
        </div>
      )}

      {structured.conflicts?.length > 0 && (
        <div className="alert-box alert-conflict">
          <strong>Conflicting Information Detected:</strong>
          <ul style={{ margin: "6px 0 0 18px", padding: 0 }}>
            {structured.conflicts.map((conflict, idx) => (
              <li key={idx}>
                {conflict.description}
                {conflict.sources?.length > 0 && (
                  <span>
                    {" "}
                    (
                    {conflict.sources
                      .map((s) => formatConflictSource(s, structured.citations))
                      .join(" vs. ")}
                    )
                  </span>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}

      {(structured.direct_facts?.length > 0 || structured.calculations?.length > 0) && (
        <div className="reliability-grid">
          {structured.direct_facts?.length > 0 && (
            <div className="sub-panel facts">
              <h4>Directly Stated Facts</h4>
              {structured.direct_facts.map((fact, idx) => (
                <div key={idx} className="fact-item">
                  <div>{fact.fact}</div>
                  <div className="doc-meta">
                    Source: {fact.document_name} (v{fact.version_number}, p. {fact.page_number})
                  </div>
                </div>
              ))}
            </div>
          )}

          {structured.calculations?.length > 0 && (
            <div className="sub-panel calc">
              <h4>Calculated Results (Verified)</h4>
              {structured.calculations.map((calc, idx) => (
                <div key={idx} className="calc-item">
                  <div>
                    <strong>{calc.label}:</strong> {calc.result}
                    {calc.unit ? ` ${calc.unit}` : ""}
                  </div>
                  <div className="doc-meta">
                    Formula: <code>{calc.formula}</code>
                    {calc.source_references?.length > 0 && (
                      <> • Inputs from {calc.source_references.join(", ")}</>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {structured.citations?.length > 0 && (
        <>
          <div className="cite-row">
            {structured.citations.map((cite, idx) => (
              <span key={idx} className="cite-chip">
                {cite.document_name} v{cite.version_number} • p. {cite.page_number} ({cite.chunk_type})
              </span>
            ))}
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => setShowEvidence((v) => !v)}
            >
              {showEvidence ? "Hide Evidence" : `View Evidence (${structured.citations.length})`}
            </button>
          </div>

          {showEvidence && (
            <div className="evidence-drawer">
              {structured.citations.map((cite, idx) => (
                <div key={idx} style={{ marginBottom: idx < structured.citations.length - 1 ? 10 : 0 }}>
                  <strong>
                    [{cite.document_name} v{cite.version_number}, p. {cite.page_number}]
                  </strong>
                  <pre style={{ whiteSpace: "pre-wrap", margin: "4px 0 0", fontFamily: "inherit" }}>
                    {cite.snippet}
                  </pre>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}
