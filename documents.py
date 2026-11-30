"""Conservative, layout-aware extraction for spoken narration (no LLM rewriting)."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
import re
from pathlib import Path
from zipfile import ZipFile

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_PAGES = 100
PAGE_LABEL = re.compile(r"^(?:[-–—]\s*)?(?:(?:page|p\.|seite|página|pagina)\s*)?(?:\d{1,5}|[ivxlcdm]{1,8})(?:\s*(?:of|sur|/|de|von)\s*\d{1,5})?(?:\s*[-–—])?$", re.I)

@dataclass(frozen=True)
class Line:
    text: str
    top: float
    bottom: float
    x0: float
    x1: float

@dataclass
class Page:
    height: float
    width: float
    lines: list[Line]

@dataclass(frozen=True)
class Extracted:
    text: str
    removed: int = 0
    warnings: tuple[str, ...] = ()


def normalize(text):
    return re.sub(r'[ \t\u00a0]+', ' ', text.replace('\u00ad', '')).strip()


def margin(line, page):
    if line.bottom <= page.height * .12:
        return 'top'
    if line.top >= page.height * .88:
        return 'bottom'
    return ''


def fingerprint(line):
    # Dates, page counters, and repeated titles that contain page counters.
    text = normalize(line.text).casefold()
    # Normalize explicit pagination, not arbitrary changing numbers in headings.
    return re.sub(r'(\b(?:page|p\.|seite|página|pagina)\s*)\d+(?:\s*(?:of|sur|/|de|von)\s*\d+)?$|([|–—]\s*)\d+$', lambda m: (m.group(1) or m.group(2)) + '#', text)


def page_number(line, page):
    if not PAGE_LABEL.fullmatch(line.text.strip()):
        return False
    # Do not discard standalone body numbers or Roman-numbered headings.
    # Plain numerals only count in an outer margin; explicitly labelled page
    # numbers can be slightly further in.
    explicit = bool(re.match(r'^(?:page|p\.|seite|página|pagina)\s*', line.text, re.I))
    edge = line.bottom <= page.height * .08 or line.top >= page.height * .92
    return edge or (explicit and bool(margin(line, page)))


def clean_pages(pages, remove_furniture=True):
    """Remove only positional pagination and repeated margin text, not body numbers."""
    counts = Counter()
    for page in pages:
        counts.update({(margin(line, page), fingerprint(line)) for line in page.lines if margin(line, page)})
    threshold = max(2, (len(pages) + 1) // 2)
    paragraphs, removed = [], 0
    for page in pages:
        kept = []
        for line in page.lines:
            zone = margin(line, page)
            repeated = zone and counts[(zone, fingerprint(line))] >= threshold
            if remove_furniture and (page_number(line, page) or repeated):
                removed += 1
            else:
                kept.append(line)
        last = None
        for line in kept:
            text = normalize(line.text)
            if not text:
                continue
            height = max(1, line.bottom - line.top)
            # Large vertical spaces, indented blocks, and bullet starts mark paragraphs.
            new = (last is None or line.top - last.bottom > height * .8
                   or abs(line.x0 - last.x0) > 26
                   or bool(re.match(r'^(?:[•●▪◦]|[-–]\s|\d+[.)]\s)', text)))
            if last is None and paragraphs and not re.search(r'[.!?。！？:;।][\"”’)]?$', paragraphs[-1]):
                new = False  # continue a sentence spanning a page break
            if not paragraphs or new:
                paragraphs.append(text)
            else:
                # Preserve real hyphens rather than guessing whether a word is compound.
                joiner = '' if paragraphs[-1].endswith('-') and text[:1].islower() else ' '
                paragraphs[-1] += joiner + text
            last = line
    return '\n\n'.join(paragraphs), removed


def words_to_lines(words):
    groups = []
    for word in sorted(words, key=lambda w: (w['top'], w['x0'])):
        if not groups or abs(word['top'] - groups[-1][0]['top']) > 3:
            groups.append([word])
        else:
            groups[-1].append(word)
    result = []
    for group in groups:
        group.sort(key=lambda w: w['x0'])
        result.append(Line(normalize(' '.join(w['text'] for w in group)),
            min(w['top'] for w in group), max(w['bottom'] for w in group),
            min(w['x0'] for w in group), max(w['x1'] for w in group)))
    return result


def ocr_page(page, language):
    import pytesseract
    image = page.to_image(resolution=180).original
    data = pytesseract.image_to_data(image, lang=language, config='--psm 3',
                                     output_type=pytesseract.Output.DICT, timeout=45)
    groups = defaultdict(list)
    sx, sy = page.width / image.width, page.height / image.height
    for i, text in enumerate(data['text']):
        if text.strip():
            key = tuple(data[k][i] for k in ('block_num', 'par_num', 'line_num'))
            groups[key].append((text, data['left'][i]*sx, data['top'][i]*sy,
                                (data['left'][i]+data['width'][i])*sx,
                                (data['top'][i]+data['height'][i])*sy))
    return [Line(' '.join(w[0] for w in group), min(w[2] for w in group),
                 max(w[4] for w in group), min(w[1] for w in group), max(w[3] for w in group))
            for group in groups.values()]


def extract_pdf(data, remove_furniture=True, ocr=False, ocr_language='eng', start=1, end=None):
    import pdfplumber
    pages, warnings, skipped, recognized = [], [], [], []
    with pdfplumber.open(BytesIO(data)) as pdf:
        total = len(pdf.pages)
        end = min(total, end if end is not None else total)
        if start < 1 or start > end:
            raise ValueError(f'Choose a valid page range (document has {total} pages).')
        if end - start + 1 > MAX_PAGES:
            raise ValueError(f'Choose at most {MAX_PAGES} pages per extraction.')
        for index in range(start-1, end):
            page = pdf.pages[index]
            words = page.extract_words(x_tolerance=2, y_tolerance=3)
            lines = words_to_lines(words)
            # A scan can contain only a selectable page number; inspect body text.
            body_chars = sum(len(l.text) for l in lines if not page_number(l, Page(page.height, page.width, [])))
            if body_chars < 20 and page.images:
                if ocr:
                    try:
                        lines = ocr_page(page, ocr_language)
                        recognized.append(index+1)
                    except Exception:
                        skipped.append(index+1)
                else:
                    skipped.append(index+1)
            elif not lines:
                skipped.append(index+1)
            pages.append(Page(page.height, page.width, lines))
            page.close()
        if end < total or start > 1:
            warnings.append(f'Extracted pages {start}–{end} of {total}.')
    if skipped:
        warnings.append('Possible unreadable or image-only pages: ' + ', '.join(map(str, skipped)) + '. Enable OCR or verify the original; content may be missing.')
    if recognized:
        warnings.append('OCR used on pages ' + ', '.join(map(str, recognized)) + '. Check recognition accuracy.')
    text, removed = clean_pages(pages, remove_furniture)
    if not text.strip():
        raise ValueError('No readable text found. Enable OCR for scanned PDFs and check the document.')
    return Extracted(text, removed, tuple(warnings))


def extract_docx(data):
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    from docx.oxml.ns import qn
    # Bound decompressed size before opening untrusted ZIP-based documents.
    with ZipFile(BytesIO(data)) as archive:
        if sum(i.file_size for i in archive.infolist()) > 100 * 1024 * 1024:
            raise ValueError('Word document is too large after decompression.')
    doc = Document(BytesIO(data))
    parts = []
    for item in doc.element.body:
        if item.tag == qn('w:p'):
            paragraph = Paragraph(item, doc)
            text = normalize(paragraph.text)
            if text:
                parts.append(text)
        elif item.tag == qn('w:tbl'):
            table = Table(item, doc)
            for row in table.rows:
                # Avoid repeating a horizontally merged cell.
                seen, cells = set(), []
                for cell in row.cells:
                    if cell._tc not in seen:
                        seen.add(cell._tc)
                        if normalize(cell.text):
                            cells.append(normalize(cell.text).replace('\n', ' '))
                if cells:
                    parts.append('; '.join(cells))
    if not parts:
        raise ValueError('No readable Word body text found.')
    return Extracted('\n\n'.join(parts))


def extract_document(data, filename, **options):
    if not data or len(data) > MAX_FILE_BYTES:
        raise ValueError('Upload a nonempty file of at most 20 MB.')
    suffix = Path(filename).suffix.lower()
    if suffix == '.pdf':
        return extract_pdf(data, **options)
    if suffix == '.docx':
        return extract_docx(data)
    raise ValueError('Upload a PDF or a Word .docx file. Save legacy .doc files as .docx first.')
