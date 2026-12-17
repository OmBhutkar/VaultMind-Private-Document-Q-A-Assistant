"""
Uploading more than JPG/PNG/PDF: every format in config.UPLOAD_FORMATS is read
into text (readers/, modules/ocr_pipeline.py) the way an OCR'd page is laid out,
so cleaning, alerts and chat treat all of them alike.

Word / PowerPoint / OpenDocument files are built here from their XML (no extra
libraries are needed or used); Excel files with openpyxl, which the app already
depends on. None of this needs the OCR engine: the OCR step is replaced by a
stub where a test reaches it.
"""

from __future__ import annotations

import io
import zipfile
from datetime import date, datetime, timedelta

import pytest
from PIL import Image

import config
import readers
from modules import document_manager, ocr_pipeline
from readers import common
from tests import helpers


def read(tmp_path, name: str, data: bytes, **kwargs) -> list[dict]:
    path = tmp_path / name
    path.write_bytes(data)
    return readers.read(str(path), name.rsplit(".", 1)[1].lower(), **kwargs)


def text_of(pages: list[dict]) -> str:
    return "\n--page--\n".join(p["text"] for p in pages)


def zipped(parts: dict[str, str | bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# The list of formats
# --------------------------------------------------------------------------- #

def test_every_uploadable_format_has_a_way_to_be_read():
    for extension in config.ALLOWED_DOCUMENT_EXTENSIONS:
        assert (extension == "pdf" or extension in config.IMAGE_EXTENSIONS
                or readers.can_read(extension)), extension


def test_the_formats_the_upload_card_promises():
    for extension in ("jpg", "png", "webp", "tiff", "gif", "pdf", "docx", "odt", "rtf", "xlsx", "csv",
                      "pptx", "html", "htm", "mhtml", "txt", "md", "json", "xml", "epub", "eml"):
        assert extension in config.ALLOWED_DOCUMENT_EXTENSIONS, extension
    assert not config.ALLOWED_DOCUMENT_EXTENSIONS & set(config.LEGACY_FORMAT_HINTS)


# --------------------------------------------------------------------------- #
# Word
# --------------------------------------------------------------------------- #

W = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
     'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
     'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
     'xmlns:v="urn:schemas-microsoft-com:vml"')
RELS = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>')


def para(text: str, extra_props: str = "") -> str:
    props = f"<w:pPr>{extra_props}</w:pPr>" if extra_props else ""
    return f'<w:p>{props}<w:r><w:t xml:space="preserve">{text}</w:t></w:r></w:p>'


def docx(body: str, **parts: str) -> bytes:
    files = {"[Content_Types].xml": "<Types/>", "_rels/.rels": RELS,
             "word/document.xml": f"<w:document {W}><w:body>{body}</w:body></w:document>"}
    files.update({name.replace("__", "/"): content for name, content in parts.items()})
    return zipped(files)


def cell(text: str, props: str = "") -> str:
    return f"<w:tc><w:tcPr>{props}</w:tcPr>{para(text)}</w:tc>"


def row(*cells: str, header: bool = False) -> str:
    return f"<w:tr>{'<w:trPr><w:tblHeader/></w:trPr>' if header else ''}{''.join(cells)}</w:tr>"


def test_word_paragraphs_tabs_lists_and_deleted_text(tmp_path):
    body = (para("Policy Number: MSI/1")
            + '<w:p><w:r><w:t>Insured Name:</w:t></w:r><w:r><w:tab/></w:r><w:r><w:t>Rahul Sharma</w:t></w:r></w:p>'
            + para("Covered", '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="3"/></w:numPr>')
            + para("Not a list", '<w:numPr><w:numId w:val="0"/></w:numPr>')
            + '<w:p><w:r><w:t>kept</w:t></w:r><w:del><w:r><w:delText>removed</w:delText></w:r></w:del></w:p>')
    (page,) = read(tmp_path, "a.docx", docx(body))
    lines = page["text"].splitlines()
    assert lines[0] == "Policy Number: MSI/1"
    assert lines[1] == "Insured Name:    Rahul Sharma"          # the tab is a column gap
    assert "- Covered" in lines and "Not a list" in lines
    assert "kept" in lines and "removed" not in page["text"]
    assert page["source"] == "text" and page["confidence"] == 1.0


def test_word_list_styles_count_as_lists(tmp_path):
    styles = (f'<w:styles {W}><w:style w:type="paragraph" w:styleId="ListBullet"><w:pPr><w:numPr><w:numId w:val="5"/>'
              f'</w:numPr></w:pPr></w:style><w:style w:type="paragraph" w:styleId="Normal"/></w:styles>')
    body = para("Own damage", '<w:pStyle w:val="ListBullet"/>') + para("Plain", '<w:pStyle w:val="Normal"/>')
    (page,) = read(tmp_path, "a.docx", docx(body, **{"word/styles.xml": styles}))
    assert page["text"].splitlines() == ["- Own damage", "Plain"]


def test_word_tables_keep_columns_lined_up_across_empty_and_merged_cells(tmp_path):
    table = ("<w:tbl>"
             + row(cell("Benefit"), cell("Included"), cell("Limit"), cell("Notes"), header=True)
             + row(cell("Roadside"), cell("Yes"), cell("100 km"), cell(""))
             + row(cell("Towing"), cell("Yes"), cell(""), cell("Within city"))
             + row(cell("Total", '<w:gridSpan w:val="2"/>'), cell("5"), cell("x"))
             + "</w:tbl>")
    (page,) = read(tmp_path, "t.docx", docx(table))
    lines = page["text"].splitlines()
    assert lines[0] == "Benefit | Included | Limit | Notes"
    assert "Roadside — Included: Yes; Limit: 100 km" in lines
    assert "Towing — Included: Yes; Notes: Within city" in lines      # the empty Limit did not shift Notes
    assert "Total — Limit: 5; Notes: x" in lines                       # the merged cell kept its two columns


def test_word_key_value_tables_become_label_value_lines(tmp_path):
    table = "<w:tbl>" + row(cell("Registration Number"), cell("MH 12 QR 4488")) + row(cell("Premium"), cell("Rs. 14,780")) + "</w:tbl>"
    (page,) = read(tmp_path, "kv.docx", docx(table))
    assert page["text"].splitlines() == ["Registration Number    MH 12 QR 4488", "Premium    Rs. 14,780"]


def test_word_vertically_merged_cells_repeat_their_text(tmp_path):
    table = ("<w:tbl>" + row(cell("Cover"), cell("Item"), cell("Amount"), header=True)
             + row(cell("Health", '<w:vMerge w:val="restart"/>'), cell("Hospital"), cell("5"))
             + row(cell("", "<w:vMerge/>"), cell("Medicine"), cell("2")) + "</w:tbl>")
    (page,) = read(tmp_path, "m.docx", docx(table))
    assert "Health — Item: Hospital; Amount: 5" in page["text"]
    assert "Health — Item: Medicine; Amount: 2" in page["text"]


def test_word_page_breaks_become_pages(tmp_path):
    hard = '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'
    rendered = '<w:p><w:r><w:lastRenderedPageBreak/><w:t>Third</w:t></w:r></w:p>'
    pages = read(tmp_path, "p.docx", docx(para("First") + hard + para("Second") + rendered))
    assert [p["text"] for p in pages] == ["First", "Second", "Third"]
    assert [p["page_number"] for p in pages] == [1, 2, 3]


def test_word_text_boxes_headers_footers_and_footnotes(tmp_path):
    box = ('<w:p><w:r><mc:AlternateContent><mc:Choice><w:drawing><wps:txbx><w:txbxContent>' + para("Boxed note")
           + '</w:txbxContent></wps:txbx></w:drawing></mc:Choice><mc:Fallback><w:pict><v:textbox><w:txbxContent>'
           + para("Boxed note") + '</w:txbxContent></v:textbox></w:pict></mc:Fallback></mc:AlternateContent></w:r></w:p>')
    header = f"<w:hdr {W}>{para('Acme Insurance Ltd.')}{para('Page 3 of 9')}</w:hdr>"
    footer = f"<w:ftr {W}>{para('Customer care 1800-1')}</w:ftr>"
    notes = (f'<w:footnotes {W}><w:footnote w:type="separator" w:id="-1">{para("---")}</w:footnote>'
             f'<w:footnote w:id="1">{para("See clause 4.")}</w:footnote></w:footnotes>')
    data = docx(para("Body text") + box, **{"word/header1.xml": header, "word/footer1.xml": footer, "word/footnotes.xml": notes})
    (page,) = read(tmp_path, "b.docx", data)
    text = page["text"]
    assert text.count("Boxed note") == 1                      # the fallback copy is not read twice
    assert text.splitlines()[0] == "Acme Insurance Ltd."       # the header first
    assert "Page 3 of 9" not in text and "---" not in text    # page numbers and separators are noise
    assert "Customer care 1800-1" in text and text.rstrip().endswith("See clause 4.")


def test_word_file_with_no_page_breaks_is_cut_into_pages_by_length(tmp_path):
    body = "".join(para(f"Line number {i} " + "word " * 30) for i in range(120))
    pages = read(tmp_path, "long.docx", docx(body))
    assert len(pages) >= 3
    assert all(len(p["text"]) <= config.TEXT_PAGE_CHARS * 1.5 + 200 for p in pages)
    assert "Line number 0 " in pages[0]["text"] and "Line number 119 " in pages[-1]["text"]


def test_a_word_file_that_is_not_a_zip_or_has_no_body_is_refused_plainly(tmp_path):
    with pytest.raises(readers.ReaderError, match="isn't a valid Word"):
        read(tmp_path, "bad.docx", b"this is not a zip")
    with pytest.raises(readers.ReaderError, match="isn't a valid Word"):
        read(tmp_path, "empty.docx", zipped({"hello.txt": "x"}))
    with pytest.raises(readers.ReaderError, match="No readable text"):
        read(tmp_path, "blank.docx", docx(para("   ")))


# --------------------------------------------------------------------------- #
# PowerPoint
# --------------------------------------------------------------------------- #

P_NS = ('xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"')
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def shape(text: str, placeholder: str = "", bullet: bool = False) -> str:
    ph = f'<p:ph type="{placeholder}"/>' if placeholder else ""
    bu = "<a:pPr><a:buChar char=\"•\"/></a:pPr>" if bullet else ""
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="1" name="s"/><p:cNvSpPr/><p:nvPr>{ph}</p:nvPr></p:nvSpPr>'
            f'<p:txBody><a:p>{bu}<a:r><a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp>')


def slide(*shapes: str) -> str:
    return f'<p:sld {P_NS}><p:cSld><p:spTree>{"".join(shapes)}</p:spTree></p:cSld></p:sld>'


def test_powerpoint_slides_in_presentation_order_with_tables_and_notes(tmp_path):
    table = ('<p:graphicFrame><a:graphic><a:graphicData><a:tbl>'
             + "".join("<a:tr>" + "".join(f"<a:tc><a:txBody><a:p><a:r><a:t>{c}</a:t></a:r></a:p></a:txBody></a:tc>" for c in r) + "</a:tr>"
                       for r in (("Event", "Date", "Venue"), ("Kickoff", "10-Mar-2027", "Mumbai")))
             + '</a:tbl></a:graphicData></a:graphic></p:graphicFrame>')
    notes = (f'<p:notes {P_NS}><p:cSld><p:spTree>{shape("slide image", "sldImg")}{shape("Say hello first", "body")}'
             f'{shape("7", "sldNum")}</p:spTree></p:cSld></p:notes>')
    files = {
        "[Content_Types].xml": "<Types/>",
        "_rels/.rels": RELS.replace("word/document.xml", "ppt/presentation.xml"),
        # slide2 comes FIRST in the deck although it is the second file
        "ppt/presentation.xml": f'<p:presentation {P_NS}><p:sldIdLst><p:sldId id="1" r:id="rId9"/><p:sldId id="2" r:id="rId8"/></p:sldIdLst></p:presentation>',
        "ppt/_rels/presentation.xml.rels": f'<Relationships xmlns="{REL_NS}"><Relationship Id="rId8" Type="x/slide" Target="slides/slide1.xml"/><Relationship Id="rId9" Type="x/slide" Target="slides/slide2.xml"/></Relationships>',
        "ppt/slides/slide1.xml": slide(shape("Agenda", "title"), shape("Budget", bullet=True), shape("1", "sldNum"), shape("Footer text", "ftr"), table),
        "ppt/slides/slide2.xml": slide(shape("Welcome", "ctrTitle")),
        "ppt/slides/_rels/slide1.xml.rels": f'<Relationships xmlns="{REL_NS}"><Relationship Id="rId1" Type="x/notesSlide" Target="../notesSlides/notesSlide1.xml"/></Relationships>',
        "ppt/notesSlides/notesSlide1.xml": notes,
    }
    pages = read(tmp_path, "d.pptx", zipped(files))
    assert pages[0]["text"] == "Welcome"
    second = pages[1]["text"]
    assert second.splitlines()[:2] == ["Agenda", "- Budget"]
    assert "Footer text" not in second and "\n1\n" not in f"\n{second}\n"          # footer and slide number
    assert "Event | Date | Venue" in second and "Kickoff — Date: 10-Mar-2027; Venue: Mumbai" in second
    assert second.rstrip().endswith("Notes: Say hello first") and "slide image" not in second


def test_powerpoint_without_a_slide_list_falls_back_to_file_order(tmp_path):
    files = {"[Content_Types].xml": "<Types/>", "ppt/slides/slide2.xml": slide(shape("Two")),
             "ppt/slides/slide10.xml": slide(shape("Ten")), "ppt/slides/slide1.xml": slide(shape("One")),
             "ppt/presentation.xml": f"<p:presentation {P_NS}/>"}
    assert [p["text"] for p in read(tmp_path, "n.pptx", zipped(files))] == ["One", "Two", "Ten"]


# --------------------------------------------------------------------------- #
# Excel
# --------------------------------------------------------------------------- #

def workbook(tmp_path, build) -> bytes:
    import openpyxl
    wb = openpyxl.Workbook()
    build(wb)
    path = tmp_path / "wb.xlsx"
    wb.save(path)
    return path.read_bytes()


def test_excel_sheets_dates_numbers_percentages_and_empty_cells(tmp_path):
    def build(wb):
        ws = wb.active
        ws.title = "Statement"
        ws.append(["Date", "Description", "Debit", "Credit", "Balance"])
        ws.append([datetime(2026, 10, 1), "Salary", None, 50000, 60000.0])
        ws.append([datetime(2026, 10, 3, 14, 30), "Rent", 15000, None, 45000.5])
        ws.append([])
        ws.append(["Policy Number", "MSI/1"])
        ws.append(["Expiry Date", date(2027, 2, 9)])
        ws.append(["Rate", 0.18])
        ws["B7"].number_format = "0%"
        other = wb.create_sheet("Schedule")
        other.append(["Match", "Date", "Time"])
        other.append(["A vs B", datetime(2027, 3, 10), "09:00 AM"])
        hidden = wb.create_sheet("Hidden")
        hidden.append(["secret"])
        hidden.sheet_state = "hidden"

    pages = read(tmp_path, "book.xlsx", workbook(tmp_path, build))
    assert len(pages) == 2                                      # a page per visible sheet
    first, second = pages[0]["text"].splitlines(), pages[1]["text"].splitlines()
    assert first[0] == "Sheet: Statement"
    assert "01-Oct-2026 — Description: Salary; Credit: 50000; Balance: 60000" in first
    assert "03-Oct-2026 14:30 — Description: Rent; Debit: 15000; Balance: 45000.5" in first   # the empty Credit did not shift Balance
    assert "Policy Number    MSI/1" in first and "Expiry Date    09-Feb-2027" in first
    assert "Rate    18%" in first
    assert second == ["Sheet: Schedule", "Match | Date | Time", "A vs B — Date: 10-Mar-2027; Time: 09:00 AM"]
    assert "secret" not in text_of(pages)


def test_excel_with_one_default_sheet_has_no_sheet_heading(tmp_path):
    (page,) = read(tmp_path, "one.xlsx", workbook(tmp_path, lambda wb: wb.active.append(["Name", "Anita"])))
    assert page["text"] == "Name    Anita"


def test_excel_stops_at_the_row_limit_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SPREADSHEET_MAX_ROWS", 10)
    def build(wb):
        wb.active.append(["Id", "Name", "City"])
        for i in range(50):
            wb.active.append([i, f"Person {i}", "Pune"])
    (page,) = read(tmp_path, "big.xlsx", workbook(tmp_path, build))
    assert "Only the first 10 rows" in page["text"] and "Person 5" in page["text"] and "Person 40" not in page["text"]


def test_a_damaged_excel_file_is_refused_plainly(tmp_path):
    with pytest.raises(readers.ReaderError, match="isn't a valid Excel"):
        read(tmp_path, "bad.xlsx", zipped({"x.txt": "no workbook here"}))
    with pytest.raises(readers.ReaderError, match="isn't a valid Excel"):
        read(tmp_path, "bad2.xlsx", b"nope")


# --------------------------------------------------------------------------- #
# OpenDocument
# --------------------------------------------------------------------------- #

ODF = ('xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
       'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
       'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
       'xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" '
       'xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"')


ODF_BODY = {"text": "text", "ods": "spreadsheet", "odp": "presentation"}


def odf(kind: str, body: str) -> bytes:
    tag = ODF_BODY[kind]
    return zipped({"mimetype": f"application/vnd.oasis.opendocument.{kind}",
                   "content.xml": f"<office:document-content {ODF}><office:body><office:{tag}>{body}</office:{tag}>"
                                  f"</office:body></office:document-content>"})


def test_odt_headings_tabs_spaces_lists_and_tables(tmp_path):
    body = ('<text:h>Rental Agreement</text:h><text:p>Tenant: Anita<text:s text:c="3"/>Rao</text:p>'
            '<text:p>Rent:<text:tab/>Rs. 22,000<text:line-break/>due monthly</text:p>'
            '<text:list><text:list-item><text:p>Water</text:p></text:list-item></text:list>'
            '<table:table><table:table-header-rows><table:table-row>'
            + "".join(f"<table:table-cell><text:p>{c}</text:p></table:table-cell>" for c in ("Item", "Due", "Amount"))
            + "</table:table-row></table:table-header-rows><table:table-row>"
            + "".join(f"<table:table-cell><text:p>{c}</text:p></table:table-cell>" for c in ("Maintenance", "05-Nov-2026", "1500"))
            + "</table:table-row></table:table>")
    (page,) = read(tmp_path, "r.odt", odf("text", body))
    lines = page["text"].splitlines()
    assert lines[:5] == ["Rental Agreement", "Tenant: Anita Rao", "Rent:    Rs. 22,000", "due monthly", "- Water"]
    assert "Maintenance — Due: 05-Nov-2026; Amount: 1500" in lines


def test_ods_repeated_empty_cells_keep_columns_lined_up(tmp_path):
    def cells(*values):
        out = ""
        for value in values:
            if value is None:
                out += '<table:table-cell table:number-columns-repeated="2"/>'
            else:
                out += f"<table:table-cell><text:p>{value}</text:p></table:table-cell>"
        return f"<table:table-row>{out}</table:table-row>"
    body = ('<table:table table:name="Fees">' + cells("Course", "Fee", "Tax", "Due", "Remark")
            + cells("Math", None, "01-Dec-2026") + "</table:table>"
            '<table:table table:name="Other">' + cells("A", "B", "C") + cells("1", "2", "3") + "</table:table>")
    first, second = read(tmp_path, "f.ods", odf("ods", body))
    # "Fee" and "Tax" are the two empty (repeated) cells: "Due" must still be the date's column.
    assert first["text"].splitlines()[:3] == ["Sheet: Fees", "Course | Fee | Tax | Due | Remark", "Math — Due: 01-Dec-2026"]
    assert second["text"].startswith("Sheet: Other")


def test_odp_slides_and_notes_read_once(tmp_path):
    def frame(text: str, kind: str = "") -> str:
        attribute = f' presentation:class="{kind}"' if kind else ""
        return f"<draw:frame{attribute}><draw:text-box><text:p>{text}</text:p></draw:text-box></draw:frame>"
    page = (f'<draw:page>{frame("Annual Day")}{frame("Date: 20-Dec-2026")}{frame("3", "page-number")}'
            f'<presentation:notes>{frame("Bring chairs", "notes")}</presentation:notes></draw:page>')
    (slide_page,) = read(tmp_path, "s.odp", odf("odp", page))
    assert slide_page["text"].splitlines() == ["Annual Day", "Date: 20-Dec-2026", "", "Notes: Bring chairs"]


# --------------------------------------------------------------------------- #
# Web pages, saved pages, e-mail, e-books
# --------------------------------------------------------------------------- #

INVOICE = """<!DOCTYPE html><html><head><title>Invoice 4471 - Acme</title>
<style>body{color:red}</style><script>var x = "SCRIPT-NOISE";</script></head>
<body><nav><a href="/">Home</a> MENU-NOISE</nav>
<main><h1>Tax Invoice</h1>
<p>Invoice No: <b>INV-4471</b><br>Date: 12-Oct-2026</p>
<p style="display:none">HIDDEN-NOISE</p><p hidden>HIDDEN-TOO</p>
<dl><dt>Customer</dt><dd>Anita Rao</dd><dt>GSTIN</dt><dd>27ABCDE1234F1Z5</dd></dl>
<table><thead><tr><th>Item</th><th>Qty</th><th>Rate</th><th>Amount</th></tr></thead>
<tbody><tr><td>Router</td><td>1</td><td>2,500</td><td>2,500</td></tr>
<tr><td>Cable</td><td>2</td><td></td><td>300</td></tr>
<tr><td colspan="3">Total</td><td>2,800</td></tr></tbody></table>
<ul><li>Pay within 15 days<li>Late fee applies</ul>
<p>Mail <a href="mailto:help@acme.example">us</a>, or <a href="mailto:x@y.example">x@y.example</a>.</p>
<pre>line one
   indented line two</pre><!-- COMMENT-NOISE -->
</main><footer>FOOTER-NOISE</footer></body></html>"""


def test_html_is_read_like_a_person_reads_it(tmp_path):
    (page,) = read(tmp_path, "invoice.html", INVOICE.encode())
    text = page["text"]
    for noise in ("SCRIPT-NOISE", "MENU-NOISE", "HIDDEN-NOISE", "HIDDEN-TOO", "COMMENT-NOISE", "FOOTER-NOISE", "color:red"):
        assert noise not in text, noise
    lines = text.splitlines()
    assert lines[:2] == ["Invoice 4471 - Acme", "Tax Invoice"]                      # the title, then the page
    assert "Invoice No: INV-4471" in lines and "Date: 12-Oct-2026" in lines          # <br> is a line break
    assert "Customer: Anita Rao" in lines and "GSTIN: 27ABCDE1234F1Z5" in lines      # a definition list
    assert "Item | Qty | Rate | Amount" in lines
    assert "Router — Qty: 1; Rate: 2,500; Amount: 2,500" in lines
    assert "Cable — Qty: 2; Amount: 300" in lines                                    # the empty Rate did not shift Amount
    assert "Total — Amount: 2,800" in lines                                          # colspan kept the columns
    assert "- Pay within 15 days" in lines and "- Late fee applies" in lines         # unclosed <li> tags
    assert "Mail us (help@acme.example), or x@y.example." in lines                  # an address the text doesn't show
    assert "line one" in lines and "   indented line two" in lines                  # <pre> keeps its spacing


def test_html_layout_tables_are_read_as_blocks_not_as_data(tmp_path):
    html = ("<table><tr><td><table><tr><td>Mocha</td><td>Rs. 180</td></tr></table></td></tr>"
            "<tr><td>Thank you</td></tr></table>")
    (page,) = read(tmp_path, "layout.html", html.encode())
    assert page["text"].splitlines() == ["Mocha    Rs. 180", "", "Thank you"]


def test_html_rowspans_repeat_down_their_rows(tmp_path):
    html = ("<table><tr><th>Cover</th><th>Item</th><th>Amount</th></tr>"
            '<tr><td rowspan="2">Health</td><td>Hospital</td><td>5</td></tr><tr><td>Medicine</td><td>2</td></tr></table>')
    (page,) = read(tmp_path, "span.html", html.encode())
    assert "Health — Item: Hospital; Amount: 5" in page["text"] and "Health — Item: Medicine; Amount: 2" in page["text"]


def test_html_prefers_main_content_only_when_it_holds_most_of_the_page(tmp_path):
    big = "<p>" + "real content " * 40 + "</p>"
    (page,) = read(tmp_path, "m.html", f"<body><header>SITE-HEADER</header><main>{big}</main><footer>SITE-FOOTER</footer></body>".encode())
    assert "SITE-HEADER" not in page["text"] and "real content" in page["text"]
    # A small <main> inside a document-like page must not hide the rest of it.
    (page,) = read(tmp_path, "n.html", f"<body><p>{'letter body ' * 40}</p><main>tiny</main></body>".encode())
    assert "letter body" in page["text"] and "tiny" in page["text"]


def test_html_in_other_encodings(tmp_path):
    (page,) = read(tmp_path, "w.html", '<html><head><meta charset="windows-1252"></head><body>Caf\xe9 Mocha</body></html>'.encode("cp1252"))
    assert page["text"] == "Café Mocha"
    (page,) = read(tmp_path, "u.html", "<body>पॉलिसी संख्या ४५६७</body>".encode("utf-8"))
    assert page["text"] == "पॉलिसी संख्या ४५६७"


def test_a_saved_web_page_mhtml_reads_its_html_part(tmp_path):
    mhtml = ("From: <Saved by Blink>\r\nMIME-Version: 1.0\r\n"
             'Content-Type: multipart/related; type="text/html"; boundary="B"\r\n\r\n'
             "--B\r\nContent-Type: text/html; charset=utf-8\r\nContent-Transfer-Encoding: quoted-printable\r\n\r\n"
             "<html><body><h1>Policy Renewal</h1><p>Renewal due: 01-Jan-2028 =E2=80=94 pay online.</p></body></html>\r\n"
             "--B\r\nContent-Type: image/png\r\nContent-Transfer-Encoding: base64\r\n\r\niVBORw0KGgo=\r\n--B--\r\n")
    (page,) = read(tmp_path, "saved.mhtml", mhtml.encode("ascii"))
    assert page["text"].splitlines() == ["Policy Renewal", "", "Renewal due: 01-Jan-2028 — pay online."]


def test_an_email_has_its_headers_body_and_attachment_names(tmp_path):
    eml = ("From: bank@example.com\r\nTo: me@example.com\r\nSubject: Statement ready\r\nDate: Tue, 06 Oct 2026 10:00:00 +0530\r\n"
           "MIME-Version: 1.0\r\nContent-Type: multipart/mixed; boundary=X\r\n\r\n"
           "--X\r\nContent-Type: text/plain; charset=utf-8\r\n\r\nYour statement is attached. Due date: 20-Oct-2026\r\n"
           "--X\r\nContent-Type: application/pdf; name=stmt.pdf\r\nContent-Disposition: attachment; filename=stmt.pdf\r\n"
           "Content-Transfer-Encoding: base64\r\n\r\nJVBERi0=\r\n--X--\r\n")
    (page,) = read(tmp_path, "mail.eml", eml.encode("ascii"))
    lines = page["text"].splitlines()
    assert lines[:4] == ["Subject: Statement ready", "From: bank@example.com", "To: me@example.com",
                         "Date: Tue, 06 Oct 2026 10:00:00 +0530"]
    assert "Your statement is attached. Due date: 20-Oct-2026" in lines and lines[-1] == "Attachment: stmt.pdf"


def test_an_epub_is_read_chapter_by_chapter_in_reading_order(tmp_path):
    files = {
        "mimetype": "application/epub+zip",
        "META-INF/container.xml": '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>',
        "OEBPS/content.opf": ('<package xmlns="http://www.idpf.org/2007/opf"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
                              '<dc:title>My Guide</dc:title><dc:creator>A. Writer</dc:creator></metadata><manifest>'
                              '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
                              '<item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>'
                              '<item id="c1" href="ch%201.xhtml" media-type="application/xhtml+xml"/></manifest>'
                              '<spine><itemref idref="nav"/><itemref idref="c1"/><itemref idref="c2"/></spine></package>'),
        "OEBPS/nav.xhtml": "<html><body><nav><ol><li>NAV-NOISE</li></ol></nav></body></html>",
        "OEBPS/ch 1.xhtml": "<html><body><h1>Chapter One</h1><p>It begins here.</p></body></html>",
        "OEBPS/ch2.xhtml": "<html><body><h1>Chapter Two</h1><p>It ends here.</p></body></html>",
    }
    pages = read(tmp_path, "g.epub", zipped(files))
    assert pages[0]["text"].startswith("Title: My Guide\nAuthor: A. Writer\n\nChapter One")
    assert "It ends here." in pages[1]["text"] and "NAV-NOISE" not in text_of(pages)


# --------------------------------------------------------------------------- #
# Text and data files
# --------------------------------------------------------------------------- #

def test_plain_text_in_any_common_encoding(tmp_path):
    cases = {
        "utf8.txt": "पॉलिसी संख्या: ४५६७\nName: José".encode("utf-8"),
        "utf8bom.txt": "﻿Name: José".encode("utf-8"),
        "utf16.txt": "Policy Number: UTF16-1\nExpiry Date: 09-Feb-2027".encode("utf-16"),
        "latin.txt": "Name: Jos\xe9 Garc\xeda\nCity: S\xe3o Paulo".encode("cp1252"),
    }
    assert read(tmp_path, "utf8.txt", cases["utf8.txt"])[0]["text"] == "पॉलिसी संख्या: ४५६७\nName: José"
    assert read(tmp_path, "utf8bom.txt", cases["utf8bom.txt"])[0]["text"] == "Name: José"
    assert read(tmp_path, "utf16.txt", cases["utf16.txt"])[0]["text"] == "Policy Number: UTF16-1\nExpiry Date: 09-Feb-2027"
    assert read(tmp_path, "latin.txt", cases["latin.txt"])[0]["text"] == "Name: José García\nCity: São Paulo"


def test_plain_text_keeps_its_layout_and_tabs_become_columns(tmp_path):
    (page,) = read(tmp_path, "t.txt", b"Name:\tRahul\r\nCity: Pune   \r\n\r\n\r\n\r\nEnd")
    assert page["text"] == "Name:    Rahul\nCity: Pune\n\nEnd"


def test_empty_or_binary_looking_text_is_refused(tmp_path):
    with pytest.raises(readers.ReaderError, match="No readable text"):
        read(tmp_path, "empty.txt", b"  \n\n \t ")


def test_csv_becomes_a_table_with_the_right_delimiter(tmp_path):
    (page,) = read(tmp_path, "d.csv", b'Date,Description,Debit,Credit\n01-Oct-2026,Salary,,50000\n03-Oct-2026,"Rent, October",15000,\n')
    assert page["text"].splitlines() == ["Date | Description | Debit | Credit",
                                         "01-Oct-2026 — Description: Salary; Credit: 50000",
                                         "03-Oct-2026 — Description: Rent, October; Debit: 15000"]
    (page,) = read(tmp_path, "s.csv", b"Name;City;Age\nRahul;Pune;31\n")
    assert page["text"].splitlines()[1] == "Rahul — City: Pune; Age: 31"
    (page,) = read(tmp_path, "t.tsv", b"Item\tQty\tPrice\nPen\t2\t10\n")
    assert page["text"].splitlines()[1] == "Pen — Qty: 2; Price: 10"
    (page,) = read(tmp_path, "kv.csv", b"Policy Number,MSI/1\nExpiry Date,09-Feb-2027\n")
    assert page["text"].splitlines() == ["Policy Number    MSI/1", "Expiry Date    09-Feb-2027"]


def test_json_and_xml_become_label_value_lines(tmp_path):
    (page,) = read(tmp_path, "p.json", b'{"policy_number": "MSI/1", "holder": {"name": "Rahul"}, "riders": ["Zero Dep", "Engine"], '
                                       b'"claims": [{"id": 1}, {"id": 2}], "active": true, "note": null}')
    lines = page["text"].splitlines()
    assert lines[:3] == ["policy number: MSI/1", "holder name: Rahul", "riders: Zero Dep, Engine"]
    assert "claims id: 1" in lines and "claims id: 2" in lines and "active: Yes" in lines and "note" not in page["text"]
    (page,) = read(tmp_path, "p.xml", b'<?xml version="1.0"?><policy><number>MSI/1</number><holder><name>Rahul</name></holder></policy>')
    assert page["text"].splitlines() == ["policy number: MSI/1", "holder name: Rahul"]
    (page,) = read(tmp_path, "lines.json", b'{"a": 1}\n{"b": 2}\n')           # JSON Lines is not strict JSON: kept as text
    assert page["text"] == '{"a": 1}\n{"b": 2}'


def test_markdown_loses_its_markup_but_not_its_content(tmp_path):
    md = ("# Heading One\nSome **bold** and _italic_ text, a [link](https://example.com/p) and `code`.\n\n"
          "| Item | Qty | Price |\n|------|-----|-------|\n| Pen  | 2   | 10    |\n\n"
          "- one\n* two\n> quoted\n\n```\nraw | code\n```\nUse A | B syntax in prose.\n")
    (page,) = read(tmp_path, "n.md", md.encode())
    lines = page["text"].splitlines()
    assert lines[0] == "Heading One"
    assert lines[1] == "Some bold and italic text, a link (https://example.com/p) and code."
    assert "Item | Qty | Price" in lines and "Pen — Qty: 2; Price: 10" in lines
    assert "- one" in lines and "- two" in lines and "quoted" in lines
    assert "raw | code" in lines and "Use A | B syntax in prose." in lines


def test_rtf_keeps_text_accents_and_indian_scripts_and_drops_the_codes(tmp_path):
    def unicode_char(code: int) -> bytes:
        return b"\\" + b"u%d?" % code          # RTF's \uN is DECIMAL; "?" is the fallback for old readers
    rtf = (rb"{\rtf1\ansi\ansicpg1252\deff0{\fonttbl{\f0 Arial;}}{\colortbl;\red0\green0\blue0;}"
           rb"{\*\generator Hidden;}\pard Policy Number:\tab MSI/9\par Caf\'e9 " + unicode_char(8364)
           + b" price " + unicode_char(8212) + rb" \b bold\b0\par "
           rb"Name\cell Rahul\cell\row " + unicode_char(2350) + unicode_char(2366) + unicode_char(2325) + rb"\par }")
    (page,) = read(tmp_path, "l.rtf", rtf)
    assert page["text"].splitlines() == ["Policy Number:    MSI/9", "Café € price — bold", "Name    Rahul", "माक"]
    with pytest.raises(readers.ReaderError, match="valid RTF"):
        read(tmp_path, "bad.rtf", b"just text")


# --------------------------------------------------------------------------- #
# Pages, limits and safety
# --------------------------------------------------------------------------- #

def test_running_text_is_cut_into_pages_at_blank_lines_never_inside_a_line(tmp_path):
    paragraph = " ".join(f"sentence{i}." for i in range(60))
    text = "\n\n".join(paragraph for _ in range(30))
    pages = read(tmp_path, "long.txt", text.encode())
    assert len(pages) > 3 and [p["page_number"] for p in pages] == list(range(1, len(pages) + 1))
    assert all(len(p["text"]) <= config.TEXT_PAGE_CHARS * 1.5 for p in pages)
    assert all(line in (paragraph, "") for p in pages for line in p["text"].splitlines())


def test_one_enormous_line_is_split_so_pages_stay_a_page_long(tmp_path):
    pages = read(tmp_path, "one.txt", ("word " * 20000).encode())
    assert len(pages) > 20 and all(len(p["text"]) <= config.TEXT_PAGE_CHARS * 1.5 for p in pages)


def test_text_beyond_the_limit_is_cut_off_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_EXTRACTED_CHARS", 5000)
    pages = read(tmp_path, "huge.txt", ("A line of ordinary text.\n" * 2000).encode())
    assert sum(len(p["text"]) for p in pages) < 6000 and "was not read" in pages[-1]["text"]


def test_xml_with_entity_definitions_is_refused(tmp_path):
    evil = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaaaaaa"><!ENTITY b "&a;&a;&a;&a;">]><x>&b;</x>'
    with pytest.raises(readers.ReaderError, match="unsafe"):
        read(tmp_path, "evil.xml", evil)
    with pytest.raises(readers.ReaderError, match="unsafe"):
        read(tmp_path, "evil.docx", zipped({"_rels/.rels": RELS, "word/document.xml": evil.decode()}))


def test_a_zip_that_unpacks_to_far_too_much_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_UNPACKED_MB", 1)
    bomb = zipped({"_rels/.rels": RELS, "word/document.xml": "<w:document/>", "word/junk.bin": b"\0" * (3 * 1024 * 1024)})
    assert len(bomb) < 100_000                                                # tiny on disk, huge unpacked
    with pytest.raises(readers.ReaderError, match="too large once unpacked"):
        read(tmp_path, "bomb.docx", bomb)


def test_a_reader_that_crashes_gives_a_plain_message_not_a_traceback(tmp_path, monkeypatch):
    def broken(path):
        raise ZeroDivisionError("bug")
    monkeypatch.setitem(readers._READERS, "txt", broken)
    with pytest.raises(readers.ReaderError, match=r"\.txt file could not be read"):
        read(tmp_path, "x.txt", b"hello")


def test_table_text_with_odd_whitespace_is_tidied(tmp_path):
    assert common.squash(" a  b​\n\tc ") == "a b c"
    assert common.clean_text("a\r\nb\x00c­z\t\td") == "a\nbcz        d"


# --------------------------------------------------------------------------- #
# Pictures inside documents (OCR fallback)
# --------------------------------------------------------------------------- #

def png_bytes(size=(400, 300)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, "PNG")
    return buffer.getvalue()


def test_a_word_file_that_is_only_a_picture_is_read_with_ocr(tmp_path):
    seen = []
    def ocr(data, name):
        seen.append(name)
        return {"text": "Scanned text: Policy MSI/77", "confidence": 0.91}
    data = docx(para("Cover page"), **{"word/media/image2.png": png_bytes(), "word/media/image10.png": png_bytes(),
                                        "word/media/logo.emf": b"not an image type we read"})
    pages = read(tmp_path, "scan.docx", data, ocr_image=ocr)
    assert seen == ["word/media/image2.png", "word/media/image10.png"]        # in order, no .emf
    assert [p["source"] for p in pages] == ["text", "ocr", "ocr"]
    assert pages[1]["text"] == "Scanned text: Policy MSI/77" and pages[1]["confidence"] == 0.91
    assert [p["page_number"] for p in pages] == [1, 2, 3]


def test_a_file_with_plenty_of_text_is_not_ocrd(tmp_path):
    def ocr(data, name):
        raise AssertionError("must not run OCR on a file that has its own text")
    body = para("This document has more than twenty words of its own text so no picture needs to be read by OCR at all today.")
    assert read(tmp_path, "t.docx", docx(body, **{"word/media/image1.png": png_bytes()}), ocr_image=ocr)


def test_pictures_that_cannot_be_read_are_skipped_without_failing(tmp_path):
    def ocr(data, name):
        if name.endswith("1.png"):
            raise RuntimeError("engine hiccup")
        return None if name.endswith("2.png") else {"text": "good", "confidence": 1.0}
    data = docx(para("x"), **{f"word/media/image{i}.png": png_bytes() for i in (1, 2, 3)})
    assert [p["text"] for p in read(tmp_path, "s.docx", data, ocr_image=ocr)] == ["x", "good"]


def test_a_file_with_no_text_and_no_pictures_is_refused(tmp_path):
    with pytest.raises(readers.ReaderError, match="No readable text"):
        read(tmp_path, "e.docx", docx(para(" ")), ocr_image=lambda d, n: {"text": "x"})


def test_tiny_pictures_inside_documents_are_not_sent_to_ocr(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", lambda path, **k: called.append(path) or {"text": "read"})
    assert ocr_pipeline._ocr_picture(png_bytes((60, 60)), "icon.png", str(tmp_path)) is None
    assert ocr_pipeline._ocr_picture(png_bytes((160, 90)), "strip.png", str(tmp_path)) is None    # a thin strip
    assert ocr_pipeline._ocr_picture(png_bytes((160, 160)), "small.png", str(tmp_path)) is None   # big enough sides, too little area
    assert called == []
    assert ocr_pipeline._ocr_picture(png_bytes((400, 300)), "scan.png", str(tmp_path))["text"] == "read"
    assert len(called) == 1


# --------------------------------------------------------------------------- #
# Images other than JPG/PNG
# --------------------------------------------------------------------------- #

@pytest.fixture()
def fake_ocr(monkeypatch):
    """Records the images the pipeline hands to the OCR engine and 'reads' each one."""
    seen = []
    def fake(path, **kwargs):
        with Image.open(path) as image:
            seen.append((path.rsplit(".", 1)[-1], image.mode, image.size, image.getpixel((0, 0))))
        return {"text": f"text of image {len(seen)}", "confidence": 0.9, "line_count": 1}
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", fake)
    return seen


def make_image(tmp_path, name: str, fmt: str, frames: int = 1, mode: str = "RGB", **save) -> str:
    path = str(tmp_path / name)
    images = [Image.new(mode, (200, 100), color) for color in ((255, 0, 0), (0, 255, 0), (0, 0, 255))[:frames]]
    if mode == "RGBA":
        images = [Image.new("RGBA", (200, 100), (255, 0, 0, 0)) for _ in range(frames)]
    elif mode == "L":
        images = [Image.new("L", (200, 100), 90 + i) for i in range(frames)]
    images[0].save(path, fmt, save_all=frames > 1, append_images=images[1:], **save)
    return path


@pytest.mark.parametrize("name,fmt", [("a.webp", "WEBP"), ("a.bmp", "BMP"), ("a.gif", "GIF"), ("a.tif", "TIFF"), ("a.tiff", "TIFF")])
def test_other_image_formats_are_decoded_then_read(tmp_path, fake_ocr, name, fmt):
    path = make_image(tmp_path, name, fmt)
    pages = ocr_pipeline.process_document(path, name)
    assert [p["text"] for p in pages] == ["text of image 1"] and pages[0]["page_number"] == 1
    assert fake_ocr[0][0] == "png" and fake_ocr[0][1] == "RGB"                  # handed over as a plain RGB PNG


def test_a_multi_page_tiff_is_one_page_per_frame_with_progress(tmp_path, fake_ocr):
    path = make_image(tmp_path, "scan.tif", "TIFF", frames=3)
    progress = []
    pages = ocr_pipeline.process_document(path, "scan.tif", on_page=lambda done, total: progress.append((done, total)))
    assert [p["page_number"] for p in pages] == [1, 2, 3] and progress == [(0, 3), (1, 3), (2, 3)]
    assert [seen[3] for seen in fake_ocr] == [(255, 0, 0), (0, 255, 0), (0, 0, 255)]      # each frame, not frame 1 three times


def test_a_transparent_image_is_laid_over_white_not_black(tmp_path, fake_ocr):
    path = make_image(tmp_path, "logo.webp", "WEBP", mode="RGBA", lossless=True)
    ocr_pipeline.process_document(path, "logo.webp")
    assert fake_ocr[0][3] == (255, 255, 255)


def test_a_sixteen_bit_scan_is_scaled_not_clipped(tmp_path, fake_ocr):
    path = str(tmp_path / "deep.tif")
    Image.new("I;16", (200, 100), 30000).save(path, "TIFF")
    ocr_pipeline.process_document(path, "deep.tif")
    grey = fake_ocr[0][3][0]
    assert 100 < grey < 140                                                           # 30000/256 ~ 117, not clipped to 255


def test_frames_are_capped_and_a_bad_frame_does_not_sink_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_IMAGE_FRAMES", 2)
    calls = []
    def flaky(path, **kwargs):
        calls.append(path)
        if len(calls) == 1:
            raise RuntimeError("engine hiccup")
        return {"text": "fine", "confidence": 1.0, "line_count": 1}
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", flaky)
    pages = ocr_pipeline.process_document(make_image(tmp_path, "m.tif", "TIFF", frames=3), "m.tif")
    assert len(pages) == 2 and pages[0]["text"] == "" and "hiccup" in pages[0]["error"] and pages[1]["text"] == "fine"


def test_an_image_that_is_not_one_gets_a_plain_message(tmp_path):
    path = tmp_path / "fake.webp"
    path.write_bytes(b"this is not an image")
    with pytest.raises(ocr_pipeline.OcrPipelineError, match="Could not open this image"):
        ocr_pipeline.process_document(str(path), "fake.webp")


def test_jpg_and_png_still_go_straight_to_ocr(tmp_path, fake_ocr):
    path = str(tmp_path / "p.png")
    Image.new("RGB", (200, 100), (1, 2, 3)).save(path)
    ocr_pipeline.process_document(path, "p.png")
    assert fake_ocr[0][0] == "png" and fake_ocr[0][3] == (1, 2, 3)


# --------------------------------------------------------------------------- #
# Through the app: upload, view, alerts, errors
# --------------------------------------------------------------------------- #

def upload(client, name: str, data: bytes):
    return client.post("/upload", data={"file": (io.BytesIO(data), name)}, content_type="multipart/form-data")


def test_a_web_page_a_word_file_and_a_spreadsheet_upload_and_are_searchable(client, tmp_path):
    helpers.register(client, "uploader")
    tomorrow = (date.today() + timedelta(days=1)).strftime("%d-%b-%Y")
    html = f"<html><body><h1>Car Insurance</h1><p>Policy Number: MSI/55</p><p>Expiry Date: {tomorrow}</p></body></html>"
    resp = upload(client, "car_insurance.html", html.encode())
    assert resp.status_code == 200 and resp.get_json()["success"], resp.get_json()
    document = resp.get_json()["document"]
    assert document["filename"] == "car_insurance.html" and document["indexed"] is True
    assert document["page_count"] == 1 and document["confidence"] == 1.0

    view = client.get(f"/documents/{document['document_id']}").get_data(as_text=True)
    assert "Policy Number: MSI/55" in view and "SCRIPT" not in view

    body = para("Account Number: 004455") + para(f"Due Date: {tomorrow}")
    resp = upload(client, "electricity_bill.docx", docx(body))
    assert resp.status_code == 200, resp.get_json()
    assert resp.get_json()["document"]["page_count"] == 1

    def build(wb):
        wb.active.append(["Expiry Date", date.today() + timedelta(days=3)])
        wb.active.append(["Policy Number", "XLS-9"])
    resp = upload(client, "warranty.xlsx", workbook(tmp_path, build))
    assert resp.status_code == 200, resp.get_json()

    # The dates written in those files reach the alerts, whatever the format.
    titles = {a["title"] for a in client.get("/api/alerts").get_json()["alerts"]}
    assert {"Car Insurance", "Electricity Bill", "Warranty"} <= titles

    # ...and the text is in the vector index, so chat can find it.
    from modules import vector_store
    user_id = helpers.excel_manager.get_user_by_username("uploader")["user_id"]
    assert vector_store.count_document_chunks(user_id, document["document_id"]) > 0


def test_a_scanned_picture_inside_a_word_file_is_ocrd_on_upload(client, monkeypatch):
    helpers.register(client, "scanner")
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text",
                        lambda path, **k: {"text": "Policy Number: SCAN-1\nExpiry Date: 09-Feb-2027", "confidence": 0.88, "line_count": 2})
    resp = upload(client, "scan.docx", docx("", **{"word/media/image1.png": png_bytes()}))
    document = resp.get_json()["document"]
    assert resp.status_code == 200 and round(document["confidence"], 2) == 0.88
    assert "Policy Number: SCAN-1" in client.get(f"/documents/{document['document_id']}").get_data(as_text=True)


def test_unsupported_and_old_office_files_are_refused_with_what_to_do(client):
    helpers.register(client, "refused")
    resp = upload(client, "setup.exe", b"MZ")
    error = resp.get_json()["error"]
    assert resp.status_code == 400 and "(.exe)" in error and "Supported:" in error
    assert "DOCX" in error and "HTML" in error and "XLSX" in error and "PDF" in error
    for name, hint in (("old.doc", "Save As, pick .docx"), ("old.xls", "pick .xlsx"), ("old.ppt", "pick .pptx")):
        resp = upload(client, name, b"\xd0\xcf\x11\xe0")
        assert resp.status_code == 400 and hint in resp.get_json()["error"], name
    resp = upload(client, "noextension", b"x")
    assert resp.status_code == 400 and "Supported:" in resp.get_json()["error"]


def test_a_damaged_file_gets_the_readers_message_not_a_server_error(client):
    helpers.register(client, "damaged")
    resp = upload(client, "broken.docx", b"not a zip at all")
    assert resp.status_code == 400 and "isn't a valid Word" in resp.get_json()["error"]
    resp = upload(client, "blank.txt", b"   ")
    assert resp.status_code == 400 and "No readable text" in resp.get_json()["error"]


def test_the_background_upload_path_accepts_the_new_formats_too(client):
    helpers.register(client, "async_user")
    resp = client.post("/upload", data={"file": (io.BytesIO(b"Policy Number: ASYNC-1\nExpiry Date: 09-Feb-2027"), "policy.txt"),
                                        "async": "1"}, content_type="multipart/form-data")
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]
    import time
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        status = client.get(f"/api/upload/{job_id}").get_json()
        if status["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert status["status"] == "done", status
    resp = client.post("/upload", data={"file": (io.BytesIO(b"x"), "bad.exe"), "async": "1"}, content_type="multipart/form-data")
    assert resp.status_code == 400                                       # refused at once, before any job starts


def test_the_dashboard_offers_every_format_and_explains_them(client):
    helpers.register(client, "viewer")
    html = client.get("/dashboard").get_data(as_text=True)
    accept = html.split('accept="', 1)[1].split('"', 1)[0]
    for extension in ("docx", "xlsx", "pptx", "html", "mhtml", "txt", "csv", "epub", "webp", "tif", "pdf", "jpg"):
        assert f".{extension}" in accept.split(","), extension
    assert 'data-extensions="' in html and "data-legacy=" in html and "Web pages" in html and "Word &amp; documents" in html


def test_a_document_can_be_named_in_chat_by_its_new_file_name():
    from modules import chat_scope
    for name in ("report.docx", "sheet.xlsx", "page.html", "page.mhtml", "notes.md", "data.csv"):
        stem = name.rsplit(".", 1)[0]
        assert chat_scope._plain_words(name, True) == (stem,), name


def test_deleting_a_document_of_a_new_format_works_like_any_other(client):
    user = helpers.register(client, "deleter2")
    resp = upload(client, "notes.txt", b"Policy Number: DEL-1\nExpiry Date: 09-Feb-2027")
    document_id = resp.get_json()["document"]["document_id"]
    assert client.delete(f"/documents/{document_id}").status_code == 200
    assert document_manager.get_document(user, document_id) is None
