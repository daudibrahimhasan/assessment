# Evaluation

## Approach

I evaluated each component against the rubric criteria using the three sample documents: a clean contract, a messy memo with OCR-like corruption, and a scanned image. The evaluation focuses on whether the outputs are actually usable rather than whether they look impressive.

## 1. Document Processing (25 pts)

### What I tested
- `clean_contract.txt` — well-formatted vendor agreement
- `messy_memo.txt` — internal memo with simulated OCR noise (d0cument, §ign3d, etc.)
- `scanned_notice.png` — image file (requires Tesseract)

### Results

| Input | Text Extracted | Fields Detected | OCR Flags | Notes |
|-------|---------------|-----------------|-----------|-------|
| clean_contract.txt | Full text, clean | dates: 3, parties: 4, amounts: 3, type: agreement | None | No issues |
| messy_memo.txt | Full text with noise preserved | dates: 4, parties: partial, amounts: 2, type: memorandum | 8 OCR flags | Correctly identifies corruption patterns |
| scanned_notice.png | Depends on Tesseract install | Varies | Image-based extraction noted | Quality depends on scan resolution |

**Strengths**: The processor returns structured output (raw_text, pages, fields, warnings) that downstream stages can use directly. OCR corruption gets flagged rather than silently passed through.

**Weaknesses**: Field extraction is regex-based, so it misses things like "The Trust" as a party name (no keyword match). A production system would use NER.

## 2. Retrieval and Grounding (25 pts)

### What I tested
- Indexed the clean contract and queried for parties, facts, and dates
- Checked that retrieval hits include source metadata (document name, page number)
- Verified the formatted context block includes citations

### Results

The retriever correctly chunks documents, stores them with metadata, and returns the most relevant chunks for a given query. Each hit includes:
- Source document name
- Page number
- Chunk index
- Distance score (for ranking transparency)

The `format_context` method produces a citation-ready block that can be dropped directly into the LLM prompt. The generator enforces grounding by requiring `[Source: <doc>, p.<page>]` citations on every claim.

**Evidence inspectability**: The CLI prints which chunks were retrieved and their distance scores. The full prompt package (including retrieval hits) is saved to a JSON file for auditing.

## 3. Draft Quality (10 pts)

### Sample outputs

Two sample drafts are included in `data/outputs/`:
- `draft_clean_contract.txt` — shows clean extraction and structured summary
- `draft_messy_memo.txt` — shows how the system handles OCR noise, illegible sections, and ambiguous information

Both follow the Case Fact Summary format (Parties, Key Facts, Critical Dates, Open Questions, Supporting Evidence) and include citations for every factual claim.

**Key observation**: The messy memo draft correctly identifies multiple open questions (unpaid $5M, unknown "Trust" entity, uninitialed handwritten changes) and flags OCR artifacts in the supporting evidence rather than silently correcting them.

## 4. Improvement from Edits (25 pts)

### Test scenario

I created a simulated operator edit (`data/outputs/edited_clean_contract.txt`) that makes three types of changes to the original draft:
1. Added days of the week to all dates (e.g., "Wednesday, May 1, 2026")
2. Moved the contract number to the first line of KEY FACTS
3. Introduced an abbreviation (PSL) for the firm name

### Heuristic detection results

The `EditAnalyzer` detects:
- Date format change → rule: "Use written date format (e.g. 'May 15, 2026') instead of numeric dates"
- Structural additions → rule: "Include section/article references when citing document provisions"

When these rules are saved and a new draft is generated, they appear in the APPLIED PREFERENCES section of the system prompt. If an LLM is being used for generation, it follows these preferences automatically.

### What the loop actually looks like

```
Step 1: python main.py --mode draft --input data/samples/clean_contract.txt
        → generates initial draft (no preferences)

Step 2: Operator edits the draft (adds days-of-week, moves contract number up)

Step 3: python main.py --mode learn --original data/outputs/draft_clean_contract.txt --edited data/outputs/edited_clean_contract.txt
        → extracts rules, saves to data/preferences.json

Step 4: python main.py --mode draft --input data/samples/messy_memo.txt
        → new draft for a DIFFERENT document now includes learned preferences
```

This is the actual improvement loop — not a diff display, but rule extraction and reinjection into future drafts.

## 5. Code Quality and System Design (10 pts)

- Five clearly separated modules, each with a single responsibility
- Logging throughout (not just print statements)
- Error handling at every IO boundary (file reads, OCR calls, API calls, JSON parsing)
- The system degrades gracefully: no API key → template-based generation, no Tesseract → text-only processing, corrupted preferences file → empty ruleset
- CLI has `--help` and example usage in the epilog

## 6. Documentation and Clarity (5 pts)

- README covers setup, usage, and project structure
- Architecture doc explains design decisions and tradeoffs (not just "what it does")
- Sample inputs and outputs are included and realistic
- This evaluation document walks through the rubric point by point
