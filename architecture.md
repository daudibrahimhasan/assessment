# Architecture

## Overview

The system has five stages that run in sequence:

```
Input (PDF / image / text)
        │
        ▼
  Document Processor ─── OCR fallback, text cleaning, field extraction
        │
        ▼
  Chunker + Embedder ─── 500-char overlapping windows, sentence-transformer
        │
        ▼
  Vector Store (ChromaDB) ─── local, persistent, per-document metadata
        │
        ▼
  Draft Generator ─── system prompt + retrieved chunks + learned preferences
        │
        ▼
  Operator Edit Loop ─── diff → rule extraction → preference persistence
```

## Design Decisions

### Why pdfplumber + Tesseract (not just one)?

Most legal PDFs are text-native — pdfplumber handles those instantly. But scanned documents and old filings are common in legal work, so we need an OCR path too. The system checks text density per page and only triggers OCR when pdfplumber doesn't return enough text. This keeps things fast for the common case.

### Why local embeddings instead of an API?

Two reasons. First, legal documents are sensitive — sending them to an external embedding API raises confidentiality concerns, especially for a firm like PSL. Second, it means the system works without any API keys, which makes it easier to evaluate and demo. The tradeoff is that all-MiniLM-L6-v2 isn't as strong as text-embedding-3-small, but for paragraph-level legal text retrieval it's good enough.

### Why ChromaDB?

It's the simplest vector store that supports persistence, metadata filtering, and works as a library (no server process). For a production system handling thousands of documents, I'd consider pgvector or Weaviate, but ChromaDB is the right choice for this scope.

### Why 500-char chunks with 100-char overlap?

Legal documents have dense paragraphs. 500 characters is roughly one paragraph — small enough to be a precise retrieval unit, large enough to contain a complete thought. The 100-char overlap prevents us from splitting a sentence across chunks and losing context at the boundary.

### Why template-based generation as a fallback?

The assessment says "we care about engineering quality and grounding, not visual polish." A template that pulls directly from extracted fields and retrieved chunks shows the pipeline works end to end, even without an LLM. When an API key is available, the system uses it — but it's not a hard dependency.

### Why heuristic rule extraction alongside LLM-based?

The improvement loop is worth 25 points. Making it depend on an API key would mean the reviewer can't see it work out of the box. The heuristic analyzer detects common edit patterns (date formatting changes, added section references, dollar amounts, bullet-point restructuring) and extracts rules from them. It's not as flexible as LLM-based extraction, but it's deterministic and always available.

## Assumptions

- **Document scale**: This is designed for tens to low hundreds of documents, not millions. ChromaDB and local embeddings are the right tools at this scale.
- **Draft type**: I chose Case Fact Summaries because they have a clear structure (parties, facts, dates, evidence) that maps well to retrieval and grounding.
- **OCR quality**: The system flags OCR corruption but doesn't attempt sophisticated correction. A production system would use a spell-checker or language model for post-OCR correction.
- **Operator edits**: The learning loop assumes edits are meaningful (not just typo fixes). The heuristic analyzer looks for structural patterns, not character-level changes.

## Tradeoffs

| Decision | Benefit | Cost |
|----------|---------|------|
| Local embeddings | No API key needed, privacy | Lower retrieval quality vs. commercial embeddings |
| Template-based fallback | Works without LLM, deterministic | Less natural output than LLM-generated drafts |
| Regex field extraction | Fast, no dependencies | Misses complex entity relationships |
| Heuristic rule extraction | Always available, no API cost | Only catches common patterns |
| ChromaDB (local) | Simple, no infrastructure | Won't scale past ~10K documents |
