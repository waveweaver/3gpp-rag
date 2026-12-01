"""Parser tests on small Word documents generated with python-docx (no 3GPP text needed)."""

import pytest
from docx import Document

from parsers.docx_parser import DocxParser, parse_version_code


@pytest.mark.parametrize("name, release", [
    ("38300-j40.docx", "19"),
    ("38300-ib0.docx", "18"),
    ("38331-h00 NR RRC.docx", "17"),
    ("23501-g60.docx", "16"),
    ("36300-f00.docx", "15"),
    ("readme.docx", "unknown"),
])
def test_release_is_the_base36_major_version(name, release):
    assert DocxParser.parse_release_from_filename(name) == release


def test_full_version_code():
    assert parse_version_code("j40") == "19.4.0"
    assert parse_version_code("ib0") == "18.11.0"


def _spec(tmp_path, paragraphs_per_clause=12):
    doc = Document()
    h = doc.add_paragraph(style="Heading 1")
    h.add_run("5")
    h.add_run().add_tab()
    h.add_run("MAC procedures")
    h2 = doc.add_paragraph(style="Heading 2")
    h2.add_run("5.4")
    h2.add_run().add_tab()
    h2.add_run("Scheduling Request")
    for i in range(paragraphs_per_clause):
        doc.add_paragraph(f"Sentence number {i} about the scheduling request procedure in the "
                          f"MAC entity, long enough to look like a real paragraph of text.")
    path = tmp_path / "38321-j40.docx"
    doc.save(path)
    return path


def test_heading_tabs_become_spaces_in_the_breadcrumb(tmp_path):
    chunks = DocxParser().process_document(str(_spec(tmp_path)), spec_id="38321-j40")
    assert chunks[0]["breadcrumb"] == "5 MAC procedures > 5.4 Scheduling Request"


def test_paragraphs_of_a_clause_are_merged_up_to_chunk_size(tmp_path):
    p = DocxParser(chunk_size=1500, chunk_overlap=300)
    chunks = p.process_document(str(_spec(tmp_path, 12)), spec_id="38321-j40")
    body = [c for c in chunks if c["section"].startswith("5.4")]
    # 12 paragraphs of ~140 characters fit in two chunks, not twelve
    assert len(body) <= 2
    assert body[0]["chunk_length"] > 1000
    assert "Sentence number 0" in body[0]["text"] and "Sentence number 1" in body[0]["text"]


def test_chunk_ids_are_deterministic(tmp_path):
    path = str(_spec(tmp_path))
    a = DocxParser().process_document(path, spec_id="x")
    b = DocxParser().process_document(path, spec_id="x")
    assert [c["chunk_id"] for c in a] == [c["chunk_id"] for c in b]


def test_table_of_contents_lines_do_not_become_sections(tmp_path):
    doc = Document()
    toc = doc.styles.add_style("TOC 3", 1)  # paragraph style, as in 3GPP templates
    line = doc.add_paragraph(style=toc)
    line.add_run("5.4.4")
    line.add_run().add_tab()
    line.add_run("Scheduling Request")
    line.add_run().add_tab()
    line.add_run("87")
    h = doc.add_paragraph(style="Heading 3")
    h.add_run("5.4.4")
    h.add_run().add_tab()
    h.add_run("Scheduling Request")
    doc.add_paragraph("The Scheduling Request (SR) is used for requesting UL-SCH resources.")
    path = tmp_path / "38321-j40.docx"
    doc.save(path)
    chunks = DocxParser().process_document(str(path), spec_id="38321-j40")
    assert {c["section"] for c in chunks} == {"5.4.4 Scheduling Request"}
