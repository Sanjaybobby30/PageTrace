"""Read text locally, invoking OCR only for image inputs and textless pages."""
import io
import os
import shutil
import subprocess
from pathlib import Path
from threading import Lock

from PIL import Image, ImageOps, UnidentifiedImageError
import pypdfium2 as pdfium

from .rotation import correct

MAX_FILE = 8 * 1024 * 1024
MAX_PAGES, MAX_SCANS, MAX_PIXELS, MAX_TEXT = 24, 6, 12_000_000, 100_000
PDF_LOCK = Lock()  # PDFium calls must not run in concurrent threads.


def tesseract():
    path = os.getenv("TESSERACT_CMD") or "tesseract"
    return shutil.which(path) or shutil.which(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def ocr(image, rotate=True):
    exe = tesseract()
    if not exe:
        raise ValueError("For scans, install Tesseract with English data or use a PDF with text.")
    image = ImageOps.autocontrast(ImageOps.grayscale(image))
    deg = 0
    if rotate:
        image, deg, _ = correct(image)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    try:
        r = subprocess.run([exe, "stdin", "stdout", "-l", "eng", "--psm", "6"],
                           input=buf.getvalue(), capture_output=True, check=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("OCR failed. Check Tesseract English data or try a smaller scan.") from exc
    return {"text": r.stdout.decode("utf-8", errors="replace").strip(), "method": "OCR",
            "correction": deg}


def text_page(s):
    return {"text": s.replace("\r", "").strip(), "method": "Text", "correction": 0}


def read_pdf(raw, rotate):
    pages, scans = [], 0
    with PDF_LOCK, pdfium.PdfDocument(raw) as pdf:
        if len(pdf) > MAX_PAGES:
            raise ValueError(f"Use a PDF of at most {MAX_PAGES} pages.")
        for i in range(len(pdf)):
            page = pdf[i]
            text = page.get_textpage().get_text_bounded().strip()
            if text:
                pages.append(text_page(text))
            else:
                scans += 1
                if scans > MAX_SCANS:
                    raise ValueError(f"Use a PDF with at most {MAX_SCANS} scanned pages.")
                w, h = page.get_size()
                if min(w, h) < 1 or max(w, h) > 16000:
                    raise ValueError("Unsupported page dimensions.")
                scale = min(2.5, 3000 / max(w, h))
                img = page.render(scale=scale).to_pil().copy()
                pages.append(ocr(img, rotate))
            page.close()
    return pages


def read(raw: bytes, filename: str, rotate=True):
    if not 0 < len(raw) <= MAX_FILE:
        raise ValueError("Choose a nonempty file up to 8 MB.")
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".pdf":
            pages = read_pdf(raw, rotate)
        elif suffix in {".jpg", ".jpeg", ".png"}:
            with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG"]) as img:
                if img.width * img.height > MAX_PIXELS:
                    raise ValueError("Use an image of at most 12 megapixels.")
                pages = [ocr(ImageOps.exif_transpose(img), rotate)]
        elif suffix == ".txt":
            pages = [text_page(p) for p in raw.decode("utf-8-sig").split("\f")]
        else:
            raise ValueError("Choose a PDF, UTF-8 TXT, PNG or JPG file.")
    except (pdfium.PdfiumError, UnidentifiedImageError, UnicodeError, OSError,
            Image.DecompressionBombError) as exc:
        raise ValueError("Could not read that file. Check the file type or remove PDF encryption.") from exc
    if len(pages) > MAX_PAGES or sum(len(p["text"]) for p in pages) > MAX_TEXT:
        raise ValueError("Use up to 24 pages and 100,000 extracted characters.")
    if not any(p["text"].strip() for p in pages):
        raise ValueError("No text found. Try a clearer English scan.")
    return pages
