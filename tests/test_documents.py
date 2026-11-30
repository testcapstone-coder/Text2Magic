import io
import unittest
from documents import extract_document, clean_pages, Page, Line

class DocumentTests(unittest.TestCase):
    def test_margin_cleanup_preserves_body_numbers(self):
        def page(n):
            return Page(800, 600, [Line('Annual report', 30, 40, 50, 150),
                Line(f'Financial year {2025+n}.', 100, 110, 50, 200),
                Line('42', 200, 210, 50, 65), Line(f'Page {n} of 2', 760, 770, 250, 350)])
        text, removed = clean_pages([page(1), page(2)])
        self.assertEqual(removed, 4)
        self.assertNotIn('Annual report', text)
        self.assertNotIn('Page ', text)
        self.assertIn('2026', text)
        self.assertEqual(text.count('42'), 2)

    def test_cross_page_sentence(self):
        pages = [Page(800, 600, [Line('A sentence that', 700, 710, 50, 200)]),
                 Page(800, 600, [Line('continues on the next page.', 100, 110, 50, 300)])]
        self.assertEqual(clean_pages(pages)[0], 'A sentence that continues on the next page.')

    def test_keep_margins_option(self):
        p = Page(800, 600, [Line('Page 1', 760, 770, 250, 300)])
        self.assertEqual(clean_pages([p], False), ('Page 1', 0))

    def test_pdf_real_extraction(self):
        from reportlab.pdfgen import canvas
        b = io.BytesIO()
        c = canvas.Canvas(b, pagesize=(600, 800))
        for n in (1,2):
            c.drawString(50, 775, 'Confidential report')
            c.drawString(50, 650, f'Section {n}: revenue was 123 million.')
            c.drawCentredString(300, 25, f'Page {n} of 2')
            c.showPage()
        c.save()
        result = extract_document(b.getvalue(), 'report.pdf')
        self.assertEqual(result.removed, 4)
        self.assertIn('Section 1: revenue was 123 million.', result.text)
        self.assertIn('Section 2: revenue was 123 million.', result.text)
        self.assertNotIn('Confidential report', result.text)
        selected = extract_document(b.getvalue(), 'report.pdf', start=2, end=2)
        self.assertNotIn('Section 1', selected.text)
        self.assertTrue(selected.warnings)

    def test_word_order_and_headers(self):
        from docx import Document
        d = Document()
        d.sections[0].header.paragraphs[0].text = 'Repeated header'
        d.sections[0].footer.paragraphs[0].text = 'Page 1'
        d.add_paragraph('Opening paragraph.')
        table = d.add_table(rows=1, cols=2)
        table.cell(0,0).text = 'Revenue'
        table.cell(0,1).text = '100'
        d.add_paragraph('Closing paragraph.')
        b = io.BytesIO(); d.save(b)
        result = extract_document(b.getvalue(), 'report.docx')
        self.assertEqual(result.text, 'Opening paragraph.\n\nRevenue; 100\n\nClosing paragraph.')
        self.assertNotIn('Page 1', result.text)

    def test_invalid_file(self):
        for name, data in [('bad.doc', b'abc'), ('empty.pdf', b'')]:
            with self.assertRaises(ValueError):
                extract_document(data, name)

    def test_scanned_pdf_warning(self):
        from PIL import Image, ImageDraw
        from reportlab.pdfgen import canvas
        from reportlab.lib.utils import ImageReader
        image = Image.new('RGB', (600, 800), 'white')
        ImageDraw.Draw(image).text((30,100), 'Scanned text', fill='black')
        b = io.BytesIO(); c = canvas.Canvas(b, pagesize=(600,800))
        c.drawImage(ImageReader(image),0,0,600,800); c.showPage()
        c.drawString(50,600,'Readable text on second page.'); c.save()
        result = extract_document(b.getvalue(),'scan.pdf')
        self.assertIn('Readable text', result.text)
        self.assertTrue(any('image-only pages: 1' in w for w in result.warnings))

if __name__ == '__main__':
    unittest.main()
