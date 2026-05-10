"""Create a minimal PDF knowledge base if the folder has no PDFs yet."""
from __future__ import annotations

from pathlib import Path

from fpdf import FPDF


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    pdf_dir = root / "Insurance Exam Documents"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    out = pdf_dir / "sample_insurance_kb.pdf"
    if out.exists():
        print(f"Already exists: {out}")
        return

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    # Helvetica/core fonts only support Latin-1; avoid em dashes and other Unicode.
    text = (
        "Virtual Insurance Agent - sample study notes\n\n"
        "Indemnity. In general insurance, indemnity means restoring the insured to the "
        "same financial position after a loss as they occupied immediately before the loss, "
        "subject to policy limits. Life and personal accident products pay fixed sums and "
        "are not strict contracts of indemnity in the same sense.\n\n"
        "Risk management is the process of identifying, analysing, and treating risks that "
        "could affect objectives. Common responses include avoidance, reduction, transfer "
        "(including insurance), and retention.\n\n"
        "Insurable interest. For life insurance, insurable interest often arises from family "
        "relationships, marriage, or pecuniary interest. For property, the owner or mortgagee "
        "typically has insurable interest.\n\n"
        "Utmost good faith. Insurance contracts rely on disclosure of material facts by the "
        "proposer and fair dealing by the insurer; misrepresentation may affect cover.\n\n"
        "Add your own PDF exam materials to this folder to replace or supplement this sample."
    )
    pdf.multi_cell(0, 6, text)
    pdf.output(str(out))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
