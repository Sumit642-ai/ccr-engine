"""Convert docs/model_document.md to docs/model_document.pdf.

Run with:  python -m scripts.build_model_doc_pdf
Needs markdown-pdf (installed in the dev requirements).
"""
from __future__ import annotations

from pathlib import Path

from markdown_pdf import MarkdownPdf, Section


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    md_path = root / "docs" / "model_document.md"
    pdf_path = root / "docs" / "model_document.pdf"
    md = md_path.read_text(encoding="utf-8")
    pdf = MarkdownPdf(toc_level=2)
    pdf.add_section(Section(md, toc=True))
    pdf.save(str(pdf_path))
    print(f"wrote {pdf_path}")


if __name__ == "__main__":
    main()
