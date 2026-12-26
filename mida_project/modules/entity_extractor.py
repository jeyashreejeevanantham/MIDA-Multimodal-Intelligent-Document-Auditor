"""
entity_extractor.py
--------------------
Step 2 of MIDA: Information Extraction (Named Entity Recognition)

Responsibility:
    Take the raw OCR text block and pull out the fields an auditor
    actually cares about:
        - vendor_name   (who issued the document)
        - date          (when it was issued)
        - total_amount  (the monetary value to check for fraud)
        - line_items    (optional, secondary amounts found)

Design choice:
    Pure transformer NER models (e.g. bert-large-cased-finetuned-conll03)
    are trained for general-purpose entity types (PERSON, ORG, LOC, MISC).
    They are NOT trained to know "this specific number is the *total*
    amount owed" — that is a receipt-specific, positional/semantic task.

    So MIDA uses a **hybrid approach**, which is also what most real
    invoice-processing systems do:
        1. spaCy's pretrained model -> general entities (ORG, DATE, MONEY)
           as candidates.
        2. Rule-based regex + heuristics -> resolve ambiguity, e.g. picking
           the *largest* / *last* MONEY value near the word "total" as the
           actual total, rather than a random line-item price.

    This mirrors how you'd describe it in an interview: "I used a
    transformer NER model for candidate generation, and rule-based
    heuristics for disambiguation" — a very defensible, realistic design.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional
from datetime import datetime

try:
    import spacy
except ImportError:  # pragma: no cover
    spacy = None


MONEY_PATTERN = re.compile(
    r"(?:USD|\$|₹|Rs\.?|INR|€|£)\s?([0-9]{1,3}(?:[,\s][0-9]{3})*(?:\.[0-9]{1,2})?)"
    r"|([0-9]{1,3}(?:[,\s][0-9]{3})*\.[0-9]{2})\b"
)

DATE_PATTERN = re.compile(
    r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s?\d{1,2},?\s?\d{2,4})\b",
    re.IGNORECASE,
)

TOTAL_KEYWORDS = ["grand total", "amount due", "balance due", "net payable", "total"]
SUBTOTAL_EXCLUSIONS = ["subtotal", "sub-total", "sub total"]


@dataclass
class ExtractedEntities:
    vendor_name: Optional[str] = None
    date: Optional[str] = None
    total_amount: Optional[float] = None
    all_amounts_found: List[float] = field(default_factory=list)
    raw_text: str = ""


class EntityExtractor:
    def __init__(self, use_spacy: bool = True, spacy_model: str = "en_core_web_sm"):
        self.nlp = None
        if use_spacy and spacy is not None:
            try:
                self.nlp = spacy.load(spacy_model)
            except OSError:
                # Model not downloaded yet.
                # Run: python -m spacy download en_core_web_sm
                self.nlp = None

    # ---------- Vendor ----------
    def _extract_vendor(self, text: str) -> Optional[str]:
        """
        Heuristic: the vendor name is almost always in the first 1-3 lines
        of a receipt/invoice (the letterhead), and spaCy tags it as ORG.
        Fallback: just return the first non-empty line.
        """
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        header_text = "\n".join(lines[:4])

        if self.nlp is not None:
            doc = self.nlp(header_text)
            orgs = [ent.text.strip() for ent in doc.ents if ent.label_ == "ORG"]
            if orgs:
                return orgs[0]

        # Fallback: first line that isn't purely numeric/symbols
        for line in lines:
            if re.search(r"[A-Za-z]{3,}", line):
                return line
        return None

    # ---------- Date ----------
    def _extract_date(self, text: str) -> Optional[str]:
        match = DATE_PATTERN.search(text)
        return match.group(0) if match else None

    # ---------- Amounts ----------
    def _extract_amounts(self, text: str) -> List[float]:
        amounts = []
        for match in MONEY_PATTERN.finditer(text):
            raw = match.group(1) or match.group(2)
            if raw:
                cleaned = raw.replace(",", "").replace(" ", "")
                try:
                    amounts.append(float(cleaned))
                except ValueError:
                    continue
        return amounts

    def _extract_total(self, text: str, amounts: List[float]) -> Optional[float]:
        """
        Priority order:
          1. A money value found on the same line as a TOTAL keyword.
          2. Otherwise, the maximum amount found anywhere in the document
             (totals are almost always the largest line item).
        """
        lines = text.splitlines()

        # Scan from the bottom up: totals are almost always the last
        # monetary line on a receipt/invoice, appearing after line items
        # and subtotal/tax breakdowns.
        for line in reversed(lines):
            lower = line.lower()
            if any(excl in lower for excl in SUBTOTAL_EXCLUSIONS):
                continue  # explicitly skip "Subtotal" lines
            if any(keyword in lower for keyword in TOTAL_KEYWORDS):
                line_amounts = self._extract_amounts(line)
                if line_amounts:
                    return max(line_amounts)

        if amounts:
            return max(amounts)
        return None

    def extract(self, text: str) -> ExtractedEntities:
        amounts = self._extract_amounts(text)
        total = self._extract_total(text, amounts)
        vendor = self._extract_vendor(text)
        date = self._extract_date(text)

        return ExtractedEntities(
            vendor_name=vendor,
            date=date,
            total_amount=total,
            all_amounts_found=amounts,
            raw_text=text,
        )
