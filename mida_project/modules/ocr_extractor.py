"""
ocr_extractor.py
----------------
Step 1 of MIDA: Data Ingestion & Computer Vision (OCR)

Responsibility:
    Take an uploaded image (or a PDF page converted to an image) of an
    invoice/receipt/prescription and return the raw text EasyOCR can find,
    along with bounding-box coordinates and confidence scores.

Why EasyOCR:
    - Pure Python, no external binary dependency (unlike Tesseract, which
      needs a system install).
    - Works reasonably well out-of-the-box on receipts/invoices without
      any fine-tuning, which is ideal for a portfolio project.

If you later want to upgrade this file to LayoutLM, the function
signature (`extract_text_from_image`) should stay the same so the rest
of the pipeline (NER + anomaly detection + UI) does not need to change.
"""

from typing import List, Dict
import numpy as np

try:
    import easyocr
except ImportError:  # pragma: no cover
    easyocr = None


class OCRExtractor:
    def __init__(self, languages: List[str] = None, gpu: bool = False):
        """
        languages: list of language codes EasyOCR should load, e.g. ['en']
        gpu: set True if you have CUDA available locally (faster);
             keep False for a laptop/CPU-only demo.
        """
        if easyocr is None:
            raise ImportError(
                "easyocr is not installed. Run: pip install easyocr"
            )
        self.languages = languages or ["en"]
        # reader is expensive to construct -> build once, reuse for every image
        self.reader = easyocr.Reader(self.languages, gpu=gpu)

    def extract_text_from_image(self, image: np.ndarray) -> List[Dict]:
        """
        image: a numpy array (H x W x 3) — e.g. from PIL.Image via np.array(img)
               or cv2.imread(path).

        Returns a list of dicts, one per detected text region:
            {
                "text": "TOTAL: $150.00",
                "confidence": 0.93,
                "bbox": [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]  # 4 corner points
            }
        """
        raw_results = self.reader.readtext(image)  # list of (bbox, text, conf)

        structured_results = []
        for bbox, text, confidence in raw_results:
            structured_results.append(
                {
                    "text": text,
                    "confidence": float(confidence),
                    "bbox": [[float(x), float(y)] for x, y in bbox],
                }
            )
        return structured_results

    @staticmethod
    def join_text(ocr_results: List[Dict]) -> str:
        """Flatten OCR output into a single block of text for downstream NER."""
        return "\n".join(item["text"] for item in ocr_results)


def load_image_as_array(file_path_or_bytes):
    """
    Helper to load an uploaded file (path or bytes buffer) into a numpy
    array that EasyOCR can consume. Handles both plain images and the
    first page of a PDF.
    """
    from PIL import Image
    import io

    if isinstance(file_path_or_bytes, (bytes, bytearray)):
        img = Image.open(io.BytesIO(file_path_or_bytes)).convert("RGB")
    else:
        img = Image.open(file_path_or_bytes).convert("RGB")

    return np.array(img)


def load_pdf_first_page_as_array(pdf_path: str, dpi: int = 200):
    """
    Converts the first page of a PDF invoice into an image array using
    pdf2image (requires poppler-utils installed on the system).
    """
    from pdf2image import convert_from_path

    pages = convert_from_path(pdf_path, dpi=dpi)
    if not pages:
        raise ValueError("No pages found in PDF.")
    return np.array(pages[0].convert("RGB"))
