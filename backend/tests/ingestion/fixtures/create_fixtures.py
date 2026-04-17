# Run this once to generate the fixture files. Commit the outputs, not this script.

from pathlib import Path
from docx import Document as DocxDocument
import fitz

FIXTURES_DIR = Path(__file__).parent


def create_sample_docx():
    doc = DocxDocument()
    doc.core_properties.title = "Sample Policy Document"
    doc.core_properties.author = "HR Department"
    doc.add_heading("Employee Leave Policy", level=1)
    doc.add_paragraph("Employees are entitled to 20 days of annual leave.")
    doc.add_paragraph("Primary carers may take up to 26 weeks of parental leave.")
    doc.add_heading("Expense Policy", level=1)
    doc.add_paragraph("All expenses must be submitted within 30 days of incurrence.")
    doc.save(FIXTURES_DIR / "sample.docx")
    print("Created sample.docx")


def create_sample_pdf():
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Employee Handbook - Page 1", fontsize=14)
    page1.insert_text((72, 120), "This document outlines company policies.")
    page1.insert_text((72, 150), "All employees must read this handbook carefully.")
    
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Leave Policies - Page 2", fontsize=14)
    page2.insert_text((72, 120), "Annual leave entitlement is 20 working days.")
    
    doc.save(FIXTURES_DIR / "sample.pdf")
    print("Created sample.pdf")


if __name__ == "__main__":
    create_sample_docx()
    create_sample_pdf()