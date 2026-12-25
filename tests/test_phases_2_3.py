import pytest
from app.schemas import TenderRequirement, TenderTest, Traceability, VendorFact, FactSource
from app.vendor_pipeline import VendorPipeline
from app.rule_engine import DeterministicRuleEngine

def test_vendor_pipeline_extraction():
    pipeline = VendorPipeline(vendor_id="VEND-123")
    sample_text = "PAN Number: ABCDE1234F. Annual Turnover for FY 2025: 5,50,00,000 INR."
    facts = pipeline.process_document("financials_2025.pdf", "financials", sample_text, page=2)

    assert len(facts) >= 1
    turnover_fact = next(f for f in facts if f.category == "turnover")
    assert turnover_fact.value == 55000000.0
    assert turnover_fact.unit == "INR"

def test_deterministic_rule_engine():
    req = TenderRequirement(
        requirement_id="REQ-001",
        type="turnover",
        title="Minimum Turnover Requirement",
        description="Average annual turnover of at least INR 5 crore.",
        test=TenderTest(
            metric="annual turnover",
            operator="at_least",
            threshold=50000000,
            unit="INR"
        ),
        weight="mandatory",
        traceability=Traceability(
            clause_text="Turnover must be at least 5 crore",
            document_name="tender.pdf",
            page=5
        )
    )

    fact = VendorFact(
        fact_id="F-1",
        vendor_id="VEND-123",
        category="turnover",
        key="annual_turnover",
        value=55000000.0,
        unit="INR",
        verification_status="verified_at_source",
        source=FactSource(document_name="fin.pdf", document_type="financials", page=2)
    )

    engine = DeterministicRuleEngine([req], [fact])
    verdict, results = engine.evaluate_all()

    assert verdict == "eligible"
    assert len(results) == 1
    assert results[0].outcome == "PASS"
    assert "55000000.0" in results[0].explanation
