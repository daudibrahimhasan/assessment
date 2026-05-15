"""
main.py — CLI for the Pearson Specter Litt document intelligence system

Two modes:
  draft  — process a document, retrieve context, generate a grounded draft
  learn  — compare an original draft with operator edits, extract preference rules

Examples:
  python main.py --mode draft --input data/samples/clean_contract.txt
  python main.py --mode learn --original data/outputs/draft_clean_contract.txt --edited data/outputs/edited_clean_contract.txt
"""

import argparse
import os
import sys
import json
import logging

from src.processor import DocumentProcessor
from src.retriever import Retriever
from src.generator import DraftGenerator
from src.editor import EditAnalyzer
from src.preferences import PreferenceStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")


def run_draft(args):
    """Process a document and generate a grounded draft."""
    if not args.input:
        print("Error: --input is required for draft mode")
        sys.exit(1)

    if not os.path.exists(args.input):
        print(f"Error: file not found - {args.input}")
        sys.exit(1)

    # step 1: extract text and structure
    processor = DocumentProcessor()
    log.info("Processing %s...", args.input)
    result = processor.process(args.input)

    print(f"\n--- Document Processing ---")
    print(f"  Source:     {result['source_file']}")
    print(f"  Pages:      {result['page_count']}")
    print(f"  Fields:     {json.dumps(result['fields'], indent=4)}")
    if result["warnings"]:
        print(f"  Warnings:")
        for w in result["warnings"]:
            print(f"    ! {w}")

    # step 2: index chunks in vector store
    retriever = Retriever()
    n_chunks = retriever.index_document(
        result["source_file"],
        result["pages"],
    )
    print(f"\n--- Retrieval ---")
    print(f"  Indexed {n_chunks} chunks")

    # step 3: retrieve relevant context
    query = "Identify all parties, key facts, dates, and obligations"
    hits = retriever.retrieve(query, n_results=5)
    context = retriever.format_context(hits)

    print(f"  Retrieved {len(hits)} chunks for drafting")
    for h in hits:
        dist = f" (distance: {h['distance']:.3f})" if h.get("distance") is not None else ""
        print(f"    - {h['source']} p.{h['page']}{dist}")

    # step 4: generate the draft
    pref_store = PreferenceStore()
    preferences = pref_store.get_rules()

    generator = DraftGenerator()
    output = generator.generate(context, preferences, result["fields"])

    print(f"\n--- Draft Generation ---")
    print(f"  Method: {output['method']}")
    if preferences:
        print(f"  Applied {len(preferences)} learned preferences")

    # save everything
    base_name = os.path.basename(args.input)
    out_dir = "data/outputs"
    os.makedirs(out_dir, exist_ok=True)

    # save the draft
    draft_path = os.path.join(out_dir, f"draft_{base_name}.txt")
    with open(draft_path, "w", encoding="utf-8") as f:
        f.write(output["draft"])

    # save the full prompt package (for inspection)
    prompt_path = os.path.join(out_dir, f"prompt_{base_name}.json")
    with open(prompt_path, "w", encoding="utf-8") as f:
        json.dump({
            "system_prompt": output["system_prompt"],
            "user_prompt": output["user_prompt"],
            "method": output["method"],
            "source_fields": result["fields"],
            "retrieval_hits": [
                {"source": h["source"], "page": h["page"], "distance": h.get("distance")}
                for h in hits
            ],
        }, f, indent=2)

    # save the extracted text (for downstream inspection)
    text_path = os.path.join(out_dir, f"extracted_{base_name}.txt")
    with open(text_path, "w", encoding="utf-8") as f:
        f.write(result["raw_text"])

    print(f"\n--- Output Files ---")
    print(f"  Draft:         {draft_path}")
    print(f"  Prompt data:   {prompt_path}")
    print(f"  Extracted text: {text_path}")


def run_learn(args):
    """Compare original and edited drafts, extract preference rules."""
    if not args.original or not args.edited:
        print("Error: --original and --edited are both required for learn mode")
        sys.exit(1)

    for path in [args.original, args.edited]:
        if not os.path.exists(path):
            print(f"Error: file not found - {path}")
            sys.exit(1)

    with open(args.original, "r", encoding="utf-8") as f:
        original = f.read()
    with open(args.edited, "r", encoding="utf-8") as f:
        edited = f.read()

    analyzer = EditAnalyzer()
    result = analyzer.analyze(original, edited)

    print(f"\n--- Edit Analysis ---")
    print(f"  {result['diff_summary']}")
    print(f"  Method: {result['method']}")
    print(f"\n  Extracted rules:")
    for r in result["rules"]:
        print(f"    -> {r}")

    # save the rules
    pref_store = PreferenceStore()
    added = pref_store.add_rules(result["rules"])

    if added:
        print(f"\n  Saved {len(added)} new rules to preferences")
    else:
        print(f"\n  No new rules (all were duplicates of existing preferences)")

    all_rules = pref_store.get_rules()
    print(f"\n--- Active Preferences ({len(all_rules)} total) ---")
    for r in all_rules:
        print(f"    * {r}")


def main():
    parser = argparse.ArgumentParser(
        description="Pearson Specter Litt - Legal Document Intelligence",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode draft --input data/samples/clean_contract.txt
  python main.py --mode draft --input data/samples/messy_memo.txt
  python main.py --mode learn --original data/outputs/draft_original.txt --edited data/outputs/draft_edited.txt
        """,
    )
    parser.add_argument("--mode", choices=["draft", "learn"], required=True,
                        help="'draft' to process + generate, 'learn' to extract edit preferences")
    parser.add_argument("--input", help="Path to input document (draft mode)")
    parser.add_argument("--original", help="Path to original draft (learn mode)")
    parser.add_argument("--edited", help="Path to edited draft (learn mode)")

    args = parser.parse_args()

    if args.mode == "draft":
        run_draft(args)
    elif args.mode == "learn":
        run_learn(args)


if __name__ == "__main__":
    main()
