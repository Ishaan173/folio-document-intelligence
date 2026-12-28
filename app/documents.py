"""Physical PDF page numbers are assigned before extraction, including blank pages."""
import os
from .ocr import tesseract
import subprocess
import threading

import pymupdf as pdf

PDF_LOCK = threading.Lock()
MAX_PAGES = 100
MAX_CHARS = 800_000


def render(page, width):
    size = max(page.rect.width, page.rect.height)
    if not 0 < size < 100000:
        raise ValueError("Invalid PDF page dimensions")
    zoom = min(width / size, 5)
    return page.get_pixmap(matrix=pdf.Matrix(zoom, zoom), alpha=False).tobytes("png")


def scan(page):
    cmd = tesseract()
    if not cmd:
        raise ValueError("OCR needs Tesseract on PATH or TESSERACT_CMD set to its executable.")
    try:
        result = subprocess.run(
            [cmd, "stdin", "stdout", "-l", os.getenv("OCR_LANG", "eng"), "--psm", "6"],
            input=render(page, 2600), capture_output=True, timeout=35, check=True)
        return result.stdout.decode("utf-8", errors="replace").strip()
    except (subprocess.SubprocessError, OSError) as exc:
        raise ValueError("OCR failed. Check Tesseract and OCR_LANG language data.") from exc


def extract(name, raw, force=False):
    if name.lower().endswith(".txt"):
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("Save text as UTF-8.") from None
        if not text.strip() or "\0" in text or len(text) > MAX_CHARS:
            raise ValueError("Empty, binary or oversized text file.")
        pages = [(s.strip(), "text") for s in text.split("\f")]
        if len(pages) > MAX_PAGES:
            raise ValueError("Maximum 100 pages per document.")
        return pages, []
    if not name.lower().endswith(".pdf") or b"%PDF-" not in raw[:1024]:
        raise ValueError("Choose PDF or UTF-8 TXT files.")
    pages, warnings = [], []
    total = 0
    with PDF_LOCK:
        try:
            doc = pdf.open(stream=raw, filetype="pdf")
        except Exception:
            raise ValueError("Cannot open this PDF. Check that it is intact.") from None
        with doc:
            if doc.needs_pass:
                raise ValueError("Unlock the PDF before uploading it.")
            if not 1 <= len(doc) <= MAX_PAGES:
                raise ValueError("PDFs must contain 1 to 100 pages.")
            for n, page in enumerate(doc, 1):
                text = page.get_text("text", sort=True).replace("\x00", "").strip()
                method = "text"
                if force or not text or (len(text) < 120 and page.get_images()):
                    try:
                        ocr_text = scan(page)
                        if ocr_text and (force or len(ocr_text) >= len(text)):
                            text, method = ocr_text, "ocr"
                    except ValueError as exc:
                        warnings.append(f"p. {n} – {exc}")
                if not text:
                    method = "blank"
                    warnings.append(f"p. {n} – no readable text.")
                total += len(text)
                if total > MAX_CHARS:
                    raise ValueError("Document exceeds 800,000 extracted characters.")
                pages.append((text, method))
    if not any(t for t, _ in pages):
        raise ValueError("No readable text. " + " ".join(warnings[:2]))
    return pages, warnings


def preview(raw, number):
    with PDF_LOCK, pdf.open(stream=bytes(raw), filetype="pdf") as doc:
        return render(doc[number - 1], 1550)


def examples():
    records = []
    for label, due, length, weight in [
        ("Autumn", "12 October", "1,500", "30%"),
        ("Spring", "18 March", "2,000", "40%")
    ]:
        with PDF_LOCK, pdf.open() as doc:
            for i, lines in enumerate([
                ["Research projects", "Students investigate an urban transport problem in teams of three.",
                 "Every team must interview two commuters and map one bus route.",
                 "The project includes a written report and a short presentation."],
                ["Submission guidelines", f"The report deadline is {due}.",
                 f"The report must contain {length} words and include a route map.",
                 f"The final report contributes {weight} of the course grade.",
                 "Each team has ten minutes to present its findings."]]):
                p = doc.new_page(width=540, height=720)
                p.draw_rect((0, 0, 540, 16), color=None, fill=(.15,.42,.37))
                p.insert_text((44, 72), label.upper() + "   /   URBAN MOBILITY     +     SAMPLE BRIEF", fontsize=11)
                p.insert_text((44, 140), lines[0], fontsize=25, fontname="hebo")
                for j, sentence in enumerate(lines[1:]):
                    p.insert_text((44, 204 + j * 45), sentence, fontsize=12)
                p.insert_text((44, 678), f"Student handbook    /    {i+1}", fontsize=11)
            records.append((label + " brief.pdf", doc.tobytes()))
    return records
