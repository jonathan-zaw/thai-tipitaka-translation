import fitz
import json
from pathlib import Path


def extract_pdf(pdf_path: Path):
    doc = fitz.open(pdf_path)

    print(f"Total pages: {len(doc)}")
    pages = []
    for page_number, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        pages.append({"page": page_number,"text": text,"characters": len(text)})
    doc.close()
    return pages

def create_extraction_report(pages, report_path: Path):
    total_pages = len(pages)
    total_characters = sum(page["characters"] for page in pages)

    empty_pages = [
        page for page in pages
        if page["characters"] == 0
    ]

    non_empty_pages = [
        page for page in pages
        if page["characters"] > 0
    ]

    average_characters = (
        total_characters / total_pages
        if total_pages > 0
        else 0
    )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("THAI TIPITAKA PDF EXTRACTION REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write("-" * 80 + "\n")
        f.write(f"Total pages: {total_pages}\n")
        f.write(f"Pages with text: {len(non_empty_pages)}\n")
        f.write(f"Empty pages: {len(empty_pages)}\n")
        f.write(f"Total characters: {total_characters:,}\n")
        f.write(f"Average characters per page: {average_characters:,.2f}\n\n")

        f.write("EMPTY PAGES\n")
        f.write("-" * 80 + "\n")

        if empty_pages:
            for page in empty_pages:
                f.write(f"Page {page['page']}\n")
        else:
            f.write("No empty pages.\n")

        f.write("\n")

        f.write("PAGE-BY-PAGE EXTRACTION\n")
        f.write("-" * 80 + "\n\n")

        for page in pages:
            text = page["text"]

            f.write(f"PAGE {page['page']}\n")
            f.write(f"Characters: {page['characters']}\n")

            if text:
                lines = text.splitlines()
                preview = "\n".join(lines)
                f.write("Preview:\n")
                f.write(preview)
                f.write("\n")
            else:
                f.write("Preview: [EMPTY PAGE]\n")

            f.write("\n")
            f.write("-" * 80 + "\n\n")


if __name__ == "__main__":

    # Input PDF
    pdf_path = Path(
        "data/input/9.พระสุตตันตปิฎก (สุตตันต. ๑).pdf"
    )

    # Output files
    json_output_path = Path(
        "data/output/extracted_pages.json"
    )

    report_output_path = Path(
        "data/output/extraction_report.txt"
    )

    # Extract PDF
    pages = extract_pdf(pdf_path)

    # Save JSON
    with open(
        json_output_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            pages,
            f,
            ensure_ascii=False,
            indent=2
        )

    # Save report
    create_extraction_report(
        pages,
        report_output_path
    )

    # Final message
    print()
    print("=" * 80)
    print("EXTRACTION COMPLETE")
    print("=" * 80)
    print(f"Pages extracted: {len(pages)}")
    print()
    print("JSON:")
    print(json_output_path)
    print()
    print("Report:")
    print(report_output_path)