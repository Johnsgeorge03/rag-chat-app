from pathlib import Path

import pypdfium2 as pdfium
import pytesseract
from pypdf import PdfReader
from pytesseract import TesseractNotFoundError

from app.config import settings


def _extract_page_with_ocr(document: pdfium.PdfDocument, page_index: int) -> str:
    try:
        page = document[page_index]
        image = page.render(scale=settings.ocr_dpi / 72).to_pil()
        return (pytesseract.image_to_string(image, lang=settings.ocr_language) or "").strip()
    except TesseractNotFoundError as exc:
        raise ValueError(
            "OCR support is not available because Tesseract is not installed."
        ) from exc


def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    ocr_document = pdfium.PdfDocument(file_path)
    pages: list[str] = []

    for page_index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(text)
            continue

        ocr_text = _extract_page_with_ocr(ocr_document, page_index)
        if ocr_text:
            pages.append(ocr_text)

    return "\n\n".join(pages).strip()


def ensure_pdf(file_path: str) -> None:
    if Path(file_path).suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")
