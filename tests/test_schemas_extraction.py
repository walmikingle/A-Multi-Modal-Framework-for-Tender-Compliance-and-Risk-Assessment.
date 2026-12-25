import pytest
from app.schemas import TenderRequirement, TenderTest, Traceability, VendorFact, FactSource

def test_tender_requirement_schema():
    req = TenderRequirement(
        requirement_id="REQ-001",
        type="turnover",
        title="Minimum Average Turnover",
        description="Average annual turnover of at least INR 5 crore in the last 3 financial years.",
        test=TenderTest(
            metric="annual turnover",
            aggregate="average",
            window="last 3 financial years",
            operator="at_least",
            threshold=50000000,
            unit="INR"
        ),
        weight="mandatory",
        traceability=Traceability(
            clause_text="Average annual turnover of at least 5 crore...",
            document_name="tender_notice.pdf",
            document_version="1.0",
            page=12,
            bounding_box=[100.0, 50.0, 150.0, 500.0]
        ),
        evaluability="automatic"
    )
    assert req.requirement_id == "REQ-001"
    assert req.type == "turnover"
    assert req.test.threshold == 50000000
    assert req.traceability.page == 12

def test_vendor_fact_schema():
    fact = VendorFact(
        fact_id="FACT-001",
        vendor_id="VENDOR-ABC",
        category="turnover",
        key="annual_turnover_fy2025",
        value=55000000,
        unit="INR",
        validity_start="2025-04-01",
        validity_end="2026-03-31",
        verification_status="verified_at_source",
        source=FactSource(
            document_name="audited_financials_2025.pdf",
            document_type="financials",
            page=4,
            verification_method="icai_udin"
        ),
        version=1
    )
    assert fact.fact_id == "FACT-001"
    assert fact.value == 55000000
    assert fact.verification_status == "verified_at_source"
