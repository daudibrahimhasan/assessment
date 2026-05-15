"""
processor.py — document ingestion and text extraction

Handles three input types:
  - text-native PDFs (pdfplumber)
  - scanned PDFs / images (tesseract OCR via pdf2image)
  - raw text files

The main idea is to try the fast path first (pdfplumber) and only
fall back to OCR when we don't get enough text out. This matters
because OCR is slow and error-prone, so we want to avoid it when
we can.
"""

import os
import re
import logging

import pdfplumber
import pytesseract
from pdf2image import convert_from_path
from PIL import Image

logger = logging.getLogger(__name__)

# characters per page below which we assume the PDF is scanned
MIN_TEXT_DENSITY = 50

# patterns that suggest OCR garbled a word — digits or symbols
# showing up where letters should be
OCR_NOISE_PATTERN = re.compile(
    r'\b[A-Za-z]*[0§\$@][A-Za-z]+\b'   # e.g. "d0cument", "§igned"
    r'|'
    r'\b[A-Za-z]+[0§\$@][A-Za-z]*\b'   # e.g. "amoun7", "curr3ncy"
)


class DocumentProcessor:
    """Ingests a file and returns cleaned text plus basic structured fields."""

    SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".txt"}

    def __init__(self, tesseract_cmd=None):
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    # ------------------------------------------------------------------
    # public interface
    # ------------------------------------------------------------------

    def process(self, file_path):
        """
        Main entry point.  Returns a dict with:
          - raw_text:   the full extracted text (cleaned)
          - pages:      list of per-page text strings (when available)
          - fields:     dict of structured data we managed to pull out
          - warnings:   any issues we noticed during extraction
        """
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Can't handle {ext} files — supported: {self.SUPPORTED_EXTENSIONS}")

        warnings = []

        if ext == ".pdf":
            raw_pages, method = self._extract_pdf(file_path)
            if method == "ocr":
                warnings.append("Used OCR fallback — text may contain errors")
        elif ext in (".png", ".jpg", ".jpeg", ".tiff"):
            raw_pages = [self._ocr_image(file_path)]
            warnings.append("Image input — extracted via OCR")
        else:
            # plain text
            with open(file_path, "r", encoding="utf-8") as f:
                raw_pages = [f.read()]

        # clean each page and flag OCR noise
        cleaned_pages = []
        for page_text in raw_pages:
            cleaned, ocr_flags = self._clean(page_text)
            if ocr_flags:
                warnings.extend(ocr_flags)
            cleaned_pages.append(cleaned)

        full_text = "\n\n".join(cleaned_pages)

        # pull out whatever structured info we can
        fields = self._extract_fields(full_text)

        return {
            "raw_text": full_text,
            "pages": cleaned_pages,
            "fields": fields,
            "warnings": warnings,
            "source_file": os.path.basename(file_path),
            "page_count": len(cleaned_pages),
        }

    # ------------------------------------------------------------------
    # PDF handling
    # ------------------------------------------------------------------

    def _extract_pdf(self, path):
        """Try pdfplumber first; fall back to OCR if we get very little text."""
        pages = []
        try:
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    t = page.extract_text() or ""
                    pages.append(t)
        except Exception as e:
            logger.warning("pdfplumber failed on %s: %s", path, e)

        total_chars = sum(len(p) for p in pages)
        n_pages = max(len(pages), 1)

        if total_chars / n_pages >= MIN_TEXT_DENSITY:
            return pages, "native"

        # not enough text — probably a scan
        logger.info("Low text density (%.0f chars/page), falling back to OCR", total_chars / n_pages)
        return self._ocr_pdf(path), "ocr"

    def _ocr_pdf(self, path):
        """Convert each page to an image, then OCR it."""
        try:
            images = convert_from_path(path)
        except Exception as e:
            return [f"[OCR ERROR: could not convert PDF to images — {e}]"]

        pages = []
        for img in images:
            try:
                pages.append(pytesseract.image_to_string(img))
            except Exception as e:
                pages.append(f"[OCR ERROR on page: {e}]")
        return pages

    def _ocr_image(self, path):
        """OCR a standalone image file."""
        try:
            img = Image.open(path)
            return pytesseract.image_to_string(img)
        except Exception as e:
            return f"[OCR ERROR: {e}]"

    # ------------------------------------------------------------------
    # text cleanup
    # ------------------------------------------------------------------

    def _clean(self, text):
        """Normalize whitespace and flag likely OCR corruption."""
        flags = []

        # collapse runs of whitespace but keep paragraph breaks
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)

        # find words that look garbled and tag them
        matches = OCR_NOISE_PATTERN.findall(text)
        for m in matches:
            text = text.replace(m, f"{m} [OCR?]")
            flags.append(f"Possible OCR error: '{m}'")

        return text.strip(), flags

    # ------------------------------------------------------------------
    # structured field extraction
    # ------------------------------------------------------------------

    def _extract_fields(self, text):
        """
        Best-effort extraction of common legal-document fields.
        Nothing fancy — just regex. A production system would use
        spaCy NER or a fine-tuned model here, but this covers the
        basics for the assessment.
        """
        fields = {}

        # dates — look for common US formats
        date_patterns = [
            r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
            r'\b\d{1,2}/\d{1,2}/\d{2,4}\b',
            r'\b\d{4}-\d{2}-\d{2}\b',
        ]
        dates_found = []
        for pat in date_patterns:
            dates_found.extend(re.findall(pat, text, re.IGNORECASE))
        if dates_found:
            fields["dates"] = list(dict.fromkeys(dates_found))  # dedupe, keep order

        # party names — look for numbered-list parties or "Plaintiff/Defendant" labels
        # we look specifically for lines like "1. Name (the 'Role')" or "Plaintiff: Name"
        party_hits = re.findall(
            r'(?:^\s*\d+\.\s+)(.+?)(?:\n|$)'   # numbered list items near PARTIES header
            r'|'
            r'(?:Plaintiff|Defendant|Landlord|Tenant|Buyer|Seller)[:\s]+([^\n]{3,80})',
            text, re.MULTILINE
        )
        # flatten tuple matches from alternation
        parties = []
        for groups in party_hits:
            for g in groups:
                g = g.strip()
                if g and len(g) < 120:  # skip anything that looks like a full paragraph
                    parties.append(g)
        if parties:
            fields["parties"] = parties[:10]  # cap at 10 to avoid noise

        # dollar amounts
        amounts = re.findall(r'\$[\d,]+(?:\.\d{2})?', text)
        if amounts:
            fields["amounts"] = amounts

        # document type guess — just check for keywords near the top
        first_500 = text[:500].upper()
        doc_types = {
            "CONTRACT": "contract",
            "AGREEMENT": "agreement",
            "LEASE": "lease",
            "NOTICE": "notice",
            "MEMO": "memorandum",
            "MEMORANDUM": "memorandum",
            "COMPLAINT": "complaint",
            "MOTION": "motion",
            "AFFIDAVIT": "affidavit",
        }
        for keyword, label in doc_types.items():
            if keyword in first_500:
                fields["doc_type"] = label
                break

        return fields
