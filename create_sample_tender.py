from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

def create_sample_pdf(filename="test_tender.pdf"):
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter

    c.drawString(72, height - 72, "TENDER NOTICE NO: TN-2026-001")
    c.drawString(72, height - 100, "Project: Supply and Installation of Solar Power Plant")
    c.drawString(72, height - 140, "1. Eligibility Criteria:")
    c.drawString(72, height - 160, "Average annual turnover of at least INR 5 crore in the last three financial years.")
    c.drawString(72, height - 180, "Vendor must possess a valid PAN card and GSTIN registration.")
    c.drawString(72, height - 220, "2. Earnest Money Deposit (EMD):")
    c.drawString(72, height - 240, "EMD amount is INR 5,00,000 payable via online bank transfer.")
    c.showPage()
    c.save()
    print(f"Sample PDF created: {filename}")

if __name__ == "__main__":
    create_sample_pdf()
