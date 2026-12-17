# ADR 0003: Hybrid Retrieval with RRF, Per-Document Diversity, and Footnote Expansion

- **Status**: Accepted
- **Date**: 2026-12-16

## Context
Users ask questions that blend conceptual phrasing ("growth drivers", "onboarding credits") with exact identifiers ("HIPAA", "Q1 2026", "v2") across multiple uploaded PDFs. Pure dense retrieval misses exact codes; pure keyword search misses paraphrases; naive top-k ranking allows one verbose document to crowd out a second comparison period.

## Decision
- Run tenant-scoped dense `pgvector` cosine search (`top 25`) and sparse PostgreSQL `websearch_to_tsquery` + `ts_rank_cd` (`top 25`) with stopword filtering and safe token sanitization (`_extract_search_terms`) so hyphenated tokens or punctuation never trigger unintended FTS negation syntax.
- Fuse dense and sparse rankings using Reciprocal Rank Fusion (`RRF`, `k = 60`).
- Apply per-document diversity capping (`max_per_doc = 4`) before filling remaining `top_k` slots, and automatically expand same-page `footnote` chunks for every selected chunk.

## Alternatives Considered
- **Dense-only retrieval** or **linear score normalization**: Vulnerable to exact-term misses and brittle score scale calibration across cosine vs `ts_rank_cd`.

## Consequences & Trade-Offs
- **Pros**: Deterministic, scale-invariant fusion, multi-document representation in comparisons, and zero missed same-page exceptions.
- **Cons**: Does not yet include a cross-encoder reranker pass over fused candidates; `InMemoryDocumentRepository` mirrors the same RRF + token-frequency + diversity logic for offline testing.
