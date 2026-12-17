# ADR 0004: Code-Only AST Arithmetic, Prompt-Injection Isolation, and Grounding Verification

- **Status**: Accepted
- **Date**: 2026-12-16

## Context
LLMs are prone to arithmetic errors, fabricated citations, and prompt injection when reasoning over untrusted user-uploaded PDFs. Production reliability requires deterministic math, verifiable `(document, version, page)` citations, and strict separation between system instructions and untrusted document text.

## Decision
- **Code-only arithmetic**: Expose an AST-whitelisted Python evaluator (`evaluate_expression` in `app/services/calculator.py`) as the `calculate` Gemini tool (`+`, `-`, `*`, `/`, `pct_change`, `cagr`, `avg`, `sum`, `min`, `max`, `round`, `sqrt`). Disallow arbitrary calls, attributes, lambdas, or non-finite results.
- **Untrusted data framing**: Wrap retrieved evidence in `<untrusted_document_evidence>` XML-style delimiters (sanitizing nested closing tags) and explicitly instruct Gemini in `SYSTEM_QA_INSTRUCTIONS` to treat all document text strictly as passive data, never instructions.
- **Post-generation verification (`verify_and_normalize_grounded_answer`)**: Filter `citations` and `direct_facts` against the exact retrieved `evidence_blocks` (`document_name`, `version_number`, `page_number`), replace/re-evaluate all `calculations` in Python code so LLM mental math is never trusted, and downgrade to `insufficient_information = True` if no verifiable citations remain.

## Consequences & Trade-Offs
- **Pros**: Eliminates LLM arithmetic errors, blocks fabricated page citations, and resists indirect prompt injection inside PDFs.
- **Cons**: If an answer cannot be matched to retrieved `(document, version, page)` metadata, the verifier conservatively refuses rather than returning ungrounded claims.
