"""
Document Processing Pipeline for Phase 6 RAG:
- Supports PDF, DOCX, PPTX, XLSX, CSV, TXT, Markdown, HTML, JSON, XML
- Page segmentation, metadata extraction, table extraction, image extraction
- Optional OCR hook (pytesseract) for scanned pages / images
- Language detection & smart overlapping chunking
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

from bs4 import BeautifulSoup
from defusedxml import ElementTree as SafeET
import docx
import openpyxl
from pypdf import PdfReader

from .security import validate_uploaded_file

DEFAULT_MEDIA_DIR = Path(__file__).resolve().parent.parent / "data" / "rag_media"

LANG_STOPWORDS: Dict[str, Tuple[str, ...]] = {
    "en": ("the", "and", "of", "to", "in", "for", "with", "that", "revenue", "report"),
    "es": ("el", "la", "los", "las", "de", "en", "para", "con", "por", "una"),
    "fr": ("le", "la", "les", "de", "et", "pour", "dans", "avec", "des", "une"),
    "de": ("der", "die", "das", "und", "mit", "für", "von", "ein", "eine", "auf"),
}


def get_media_dir() -> Path:
    d = Path(os.getenv("DATALYZE_RAG_MEDIA_DIR") or DEFAULT_MEDIA_DIR)
    d.mkdir(parents=True, exist_ok=True)
    return d


def detect_language(text: str) -> str:
    sample = (text or "")[:3000].lower()
    if re.search(r"[\u0900-\u097f]", sample):
        return "hi"
    if re.search(r"[\u4e00-\u9fff]", sample):
        return "zh"
    tokens = set(re.findall(r"[a-z]{2,}", sample))
    if not tokens:
        return "en"
    scores = {lang: len(tokens & set(words)) for lang, words in LANG_STOPWORDS.items()}
    best_lang = max(scores, key=lambda k: scores[k])
    return best_lang if scores[best_lang] > 0 else "en"


def _run_ocr_on_image_bytes(raw_bytes: bytes) -> str:
    """Runs pytesseract OCR if Tesseract binary + pytesseract are available; otherwise inspects image dimensions cleanly."""
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(raw_bytes))
        w, h = img.size
        if shutil.which("tesseract"):
            import pytesseract  # type: ignore
            extracted = pytesseract.image_to_string(img).strip()
            if extracted:
                return extracted
        return f"[Embedded Image {w}x{h}px]"
    except Exception:
        return ""


def _extract_pdf(file_path: str, doc_id: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], Dict[str, Any]]:
    reader = PdfReader(file_path)
    pages: List[Dict[str, Any]] = []
    tables: List[Dict[str, Any]] = []
    images: List[str] = []
    ocr_used = False

    meta_raw = reader.metadata or {}
    metadata = {
        "page_count": len(reader.pages),
        "title": str(getattr(meta_raw, "title", "") or meta_raw.get("/Title") or ""),
        "author": str(getattr(meta_raw, "author", "") or meta_raw.get("/Author") or ""),
    }

    media_out = get_media_dir() / doc_id
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        page_imgs = 0
        try:
            for img_idx, image_file in enumerate(getattr(page, "images", [])):
                page_imgs += 1
                media_out.mkdir(parents=True, exist_ok=True)
                img_path = media_out / f"page{idx}_img{img_idx + 1}_{image_file.name}"
                img_path.write_bytes(image_file.data)
                images.append(str(img_path))
                if not txt:
                    ocr_txt = _run_ocr_on_image_bytes(image_file.data)
                    if ocr_txt:
                        txt = f"[OCR Page {idx}] {ocr_txt}"
                        ocr_used = True
        except Exception:
            pass

        if not txt:
            txt = f"[Scanned PDF Page {idx} — OCR fallback marker; {page_imgs} image(s) detected]"
            ocr_used = True

        # Heuristic pipe/whitespace table extraction
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        multi_col_lines = [ln for ln in lines if len(re.split(r"\s{2,}|\t|\|", ln)) >= 3]
        if len(multi_col_lines) >= 2:
            tables.append({"page": idx, "rows": multi_col_lines[:15]})

        pages.append({"page": idx, "text": txt, "char_count": len(txt), "images_count": page_imgs})

    metadata["ocr_applied"] = ocr_used
    return pages, tables, images, metadata


def _extract_docx(file_path: str, doc_id: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], Dict[str, Any]]:
    document = docx.Document(file_path)
    para_blocks = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]

    tables: List[Dict[str, Any]] = []
    table_text_lines: List[str] = []
    for t_idx, tbl in enumerate(document.tables, start=1):
        rows_data = []
        for row in tbl.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            rows_data.append(cells)
            table_text_lines.append(" | ".join(cells))
        tables.append({"table_index": t_idx, "rows": rows_data[:25]})

    images: List[str] = []
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            media_entries = [n for n in zf.namelist() if n.startswith("word/media/")]
            if media_entries:
                media_out = get_media_dir() / doc_id
                media_out.mkdir(parents=True, exist_ok=True)
                for m in media_entries[:10]:
                    out_file = media_out / Path(m).name
                    out_file.write_bytes(zf.read(m))
                    images.append(str(out_file))
    except Exception:
        pass

    combined_lines = para_blocks + (["\nExtracted Tables:\n" + "\n".join(table_text_lines)] if table_text_lines else [])
    full_text = "\n\n".join(combined_lines)
    pages = [{"page": 1, "text": full_text, "char_count": len(full_text)}]
    core = document.core_properties
    metadata = {
        "page_count": 1,
        "title": str(getattr(core, "title", "") or ""),
        "author": str(getattr(core, "author", "") or ""),
    }
    return pages, tables, images, metadata


def _extract_pptx(file_path: str, doc_id: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], Dict[str, Any]]:
    pages: List[Dict[str, Any]] = []
    tables: List[Dict[str, Any]] = []
    images: List[str] = []
    metadata: Dict[str, Any] = {"title": "", "author": ""}

    with zipfile.ZipFile(file_path, "r") as zf:
        slide_names = sorted(
            [n for n in zf.namelist() if re.match(r"^ppt/slides/slide\d+\.xml$", n)],
            key=lambda s: int(re.findall(r"\d+", s)[0]),
        )
        for idx, sname in enumerate(slide_names, start=1):
            root = ET.fromstring(zf.read(sname))
            texts = [el.text.strip() for el in root.iter() if el.tag.endswith("}t") and el.text and el.text.strip()]
            # Extract tables (`<a:tbl>`) if present
            for tbl_el in [el for el in root.iter() if el.tag.endswith("}tbl")]:
                t_rows = []
                for tr in [r for r in tbl_el.iter() if r.tag.endswith("}tr")]:
                    cells = [
                        " ".join(t.text.strip() for t in tc.iter() if t.tag.endswith("}t") and t.text)
                        for tc in [c for c in tr.iter() if c.tag.endswith("}tc")]
                    ]
                    if any(cells):
                        t_rows.append(cells)
                if t_rows:
                    tables.append({"slide": idx, "rows": t_rows[:20]})

            slide_txt = "\n".join(texts)
            pages.append({"page": idx, "text": slide_txt, "char_count": len(slide_txt)})

        media_entries = [n for n in zf.namelist() if n.startswith("ppt/media/")]
        if media_entries:
            media_out = get_media_dir() / doc_id
            media_out.mkdir(parents=True, exist_ok=True)
            for m in media_entries[:10]:
                out_f = media_out / Path(m).name
                out_f.write_bytes(zf.read(m))
                images.append(str(out_f))

    metadata["page_count"] = len(pages)
    return pages, tables, images, metadata


def _extract_xlsx(file_path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], Dict[str, Any]]:
    wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
    pages: List[Dict[str, Any]] = []
    tables: List[Dict[str, Any]] = []
    try:
        for idx, sheet_name in enumerate(wb.sheetnames, start=1):
            ws = wb[sheet_name]
            rows = []
            lines = [f"Sheet: {sheet_name}"]
            for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
                if r_idx >= 500:
                    break
                vals = ["" if v is None else str(v) for v in row]
                if any(vals):
                    rows.append(vals)
                    lines.append(" | ".join(vals))
            txt = "\n".join(lines)
            pages.append({"page": idx, "sheet": sheet_name, "text": txt, "char_count": len(txt)})
            tables.append({"sheet": sheet_name, "rows": rows[:40]})
    finally:
        wb.close()
    return pages, tables, [], {"page_count": len(pages), "sheets": len(pages)}


def _extract_csv(file_path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        rows = [row for _, row in zip(range(1000), reader)]
    lines = [" | ".join(r) for r in rows]
    txt = "\n".join(lines)
    return (
        [{"page": 1, "text": txt, "char_count": len(txt)}],
        [{"table_index": 1, "rows": rows[:50]}],
        [],
        {"page_count": 1, "row_count": len(rows)},
    )


def _extract_html(file_path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], Dict[str, Any]]:
    raw = Path(file_path).read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    tables = []
    for t_idx, tbl in enumerate(soup.find_all("table"), start=1):
        t_rows = []
        for tr in tbl.find_all("tr")[:30]:
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["th", "td"])]
            if cells:
                t_rows.append(cells)
        if t_rows:
            tables.append({"table_index": t_idx, "rows": t_rows})
    txt = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n", strip=True))
    return [{"page": 1, "text": txt, "char_count": len(txt)}], tables, [], {"page_count": 1, "title": title}


def _extract_json_or_xml(file_path: str, ext: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], Dict[str, Any]]:
    raw = Path(file_path).read_text(encoding="utf-8", errors="replace")
    if ext == ".json":
        try:
            obj = json.loads(raw)
            txt = json.dumps(obj, indent=2, ensure_ascii=False)
        except Exception:
            txt = raw
    else:
        try:
            root = SafeET.fromstring(raw)
            lines = [f"{el.tag}: {el.text.strip()}" for el in root.iter() if el.text and el.text.strip()]
            txt = "\n".join(lines) or raw
        except Exception:
            txt = raw
    return [{"page": 1, "text": txt, "char_count": len(txt)}], [], [], {"page_count": 1}


def smart_chunk_pages(
    pages: List[Dict[str, Any]],
    *,
    doc_id: str,
    doc_name: str,
    chunk_size: int = 750,
    chunk_overlap: int = 140,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Splits segmented pages into sentence/paragraph-aware chunks with smart overlap,
    preserving page numbers, offsets, and source citations.
    """
    c_size = max(150, min(int(chunk_size), 3000))
    overlap = max(0, min(int(chunk_overlap), c_size // 2))
    chunks: List[Dict[str, Any]] = []
    chunk_idx = 0

    for p in pages:
        page_num = int(p.get("page") or 1)
        text = str(p.get("text") or "").strip()
        if not text:
            continue

        start = 0
        n = len(text)
        while start < n:
            end = min(n, start + c_size)
            if end < n:
                # Try snapping backward cleanly to paragraph or sentence boundary
                snap = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
                if snap > start + int(c_size * 0.45):
                    end = snap + 1
            snippet = text[start:end].strip()
            if snippet:
                chunk_idx += 1
                meta = {
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "page": page_num,
                    "chunk_index": chunk_idx,
                    "start_char": start,
                    "end_char": end,
                    **(extra_metadata or {}),
                }
                chunks.append({
                    "chunk_id": f"{doc_id}::p{page_num}_c{chunk_idx}",
                    "text": snippet,
                    "metadata": meta,
                })
            if end >= n:
                break
            next_start = max(start + 1, end - overlap)
            start = next_start

    return chunks


def process_document(
    file_path: str,
    *,
    doc_id: str,
    original_name: str = "",
    chunk_size: int = 750,
    chunk_overlap: int = 140,
    collection: str = "default",
    tags: Optional[List[str]] = None,
    category: str = "general",
) -> Dict[str, Any]:
    """
    Runs end-to-end security check, extraction (text, tables, images, metadata, pages),
    language detection, and overlapping chunking for all supported document types.
    """
    sec = validate_uploaded_file(file_path, original_name)
    ext = sec["extension"]
    doc_name = original_name or Path(file_path).name

    if ext == ".pdf":
        pages, tables, images, meta = _extract_pdf(file_path, doc_id)
    elif ext == ".docx":
        pages, tables, images, meta = _extract_docx(file_path, doc_id)
    elif ext == ".pptx":
        pages, tables, images, meta = _extract_pptx(file_path, doc_id)
    elif ext in {".xlsx", ".xls"}:
        pages, tables, images, meta = _extract_xlsx(file_path)
    elif ext == ".csv":
        pages, tables, images, meta = _extract_csv(file_path)
    elif ext in {".html", ".htm"}:
        pages, tables, images, meta = _extract_html(file_path)
    elif ext in {".json", ".xml"}:
        pages, tables, images, meta = _extract_json_or_xml(file_path, ext)
    else:
        raw_txt = Path(file_path).read_text(encoding="utf-8", errors="replace")
        pages = [{"page": 1, "text": raw_txt, "char_count": len(raw_txt)}]
        tables, images, meta = [], [], {"page_count": 1}

    combined_text = "\n\n".join(p["text"] for p in pages if p.get("text"))
    language = detect_language(combined_text)

    doc_metadata = {
        **meta,
        "extension": ext,
        "size_bytes": sec["size_bytes"],
        "sha256": sec["sha256"],
        "language": language,
        "collection": collection,
        "tags": tags or [],
        "category": category,
        "table_count": len(tables),
        "image_count": len(images),
        "security_warnings": sec["warnings"],
    }

    chunks = smart_chunk_pages(
        pages,
        doc_id=doc_id,
        doc_name=doc_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        extra_metadata={
            "collection": collection,
            "category": category,
            "file_type": ext.lstrip("."),
            "language": language,
            "tags": ",".join(tags or []),
        },
    )

    return {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "file_path": str(file_path),
        "sha256": sec["sha256"],
        "language": language,
        "metadata": doc_metadata,
        "pages": pages,
        "tables": tables,
        "images": images,
        "full_text": combined_text,
        "chunks": chunks,
    }
