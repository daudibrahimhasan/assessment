# Pearson Specter Litt — Legal Document Intelligence

A system that ingests messy legal documents, extracts structured information, retrieves relevant evidence, and generates grounded Case Fact Summaries. It learns from operator edits to improve future drafts.

## Quick Start

```bash
# install dependencies
pip install -r requirements.txt

# you also need Tesseract OCR installed for scanned/image documents:
#   - Windows: https://github.com/UB-Mannheim/tesseract/wiki
#   - Mac: brew install tesseract
#   - Linux: sudo apt install tesseract-ocr

# generate a draft from the clean contract
python main.py --mode draft --input data/samples/clean_contract.txt

# generate a draft from the messy memo (has OCR-like corruption)
python main.py --mode draft --input data/samples/messy_memo.txt

# run the improvement loop: compare the original draft with an operator-edited version
python main.py --mode learn --original data/outputs/draft_clean_contract.txt --edited data/outputs/edited_clean_contract.txt

# now re-run drafting — the system applies the learned preferences automatically
python main.py --mode draft --input data/samples/clean_contract.txt
```

## What It Does

**Document Processing** — Accepts PDFs, scanned images, and text files. Uses pdfplumber for text-native PDFs and falls back to Tesseract OCR when text density is low. Extracts structured fields (parties, dates, dollar amounts, document type) via regex.

**Grounded Retrieval** — Chunks documents into ~500-character overlapping windows, embeds them with a local sentence-transformer model (all-MiniLM-L6-v2), and stores them in a local ChromaDB instance. At query time, retrieves the top-k most relevant chunks with full source metadata.

**Draft Generation** — Produces Case Fact Summaries with five sections: Parties, Key Facts, Critical Dates, Open Questions, and Supporting Evidence. Every fact cites its source. When an API key is set (OPENAI_API_KEY or ANTHROPIC_API_KEY), it calls the LLM directly. Without a key, it uses a template-based generator so the pipeline still works end to end.

**Learning from Edits** — When an operator edits a draft, the system diffs the original and edited versions, extracts reusable preference rules (via LLM or heuristic fallback), and persists them in `data/preferences.json`. Future drafts automatically apply these learned rules.

## Project Structure

```
├── main.py              # CLI entry point (draft + learn modes)
├── requirements.txt     # Python dependencies
├── architecture.md      # System design walkthrough
├── evaluation.md        # Evaluation approach and results
├── src/
│   ├── __init__.py
│   ├── processor.py     # Document ingestion, OCR, field extraction
│   ├── retriever.py     # Chunking, embedding, vector store
│   ├── generator.py     # Grounded draft generation
│   ├── editor.py        # Edit analysis, rule extraction
│   └── preferences.py   # Persistent preference storage
└── data/
    ├── samples/         # Sample input documents
    │   ├── clean_contract.txt    # Well-structured vendor agreement
    │   ├── messy_memo.txt        # Memo with simulated OCR corruption
    │   └── scanned_notice.png    # Scanned image for OCR testing
    └── outputs/         # Generated drafts and extracted data
        ├── draft_clean_contract.txt
        ├── draft_messy_memo.txt
        └── edited_clean_contract.txt  # Simulated operator edit
```

## API Keys (Optional)

The system works without any API keys using local embeddings and template-based draft generation. For higher-quality drafts, set one of:

```bash
export OPENAI_API_KEY=sk-...
# or
export ANTHROPIC_API_KEY=sk-ant-...
```

## Notes

- Tesseract and Poppler are required for PDF-to-image conversion (scanned document path). The text extraction path (pdfplumber) works without them.
- ChromaDB stores vectors locally in `data/vectors/`. Delete this directory to reset the index.
- Learned preferences persist in `data/preferences.json` across runs.
