import pytest
from app.schemas import (
    TenderRequirement, TenderTest, Traceability, VendorFact, FactSource
)
from app.vendor_pipeline import VendorPipeline
from app.rule_engine import DeterministicRuleEngine

def test_full_e2e_pipeline():
    # 1. Simulate Tender Requirements extracted from Tender PDF (Phases 0 & 1)
    tender_requirements = [
        TenderRequirement(
            requirement_id="REQ-001",
            type="turnover",
            title="Minimum Annual Turnover",
            description="Average annual turnover must be at least INR 5 crore in the last financial year.",
            test=TenderTest(
                metric="annual turnover",
                operator="at_least",
                threshold=50000000.0,
                unit="INR"
            ),
            weight="mandatory",
            traceability=Traceability(
                clause_text="Turnover >= 50,000,000 INR",
                document_name="tender_notice_1.pdf",
                page=3
            )
        ),
        TenderRequirement(
            requirement_id="REQ-002",
            type="registration",
            title="Valid PAN Registration",
            description="Vendor must possess a valid PAN card.",
            weight="mandatory",
            traceability=Traceability(
                clause_text="Mandatory PAN registration required",
                document_name="tender_notice_1.pdf",
                page=4
            )
        )
    ]

    # 2. Simulate Vendor Document Intake & Fact Extraction (Phase 2)
    vendor_id = "VEND-CORP-99"
    vendor_pipeline = VendorPipeline(vendor_id=vendor_id)

    fin_text = "Annual financial statement report. Turnover recorded: 5,50,00,000 INR for FY 2025."
    pan_text = "Income Tax Department India. Permanent Account Number: ABCDE1234F."

    vendor_facts = []
    vendor_facts.extend(vendor_pipeline.process_document("financials_2025.pdf", "financials", fin_text, page=2))
    vendor_facts.extend(vendor_pipeline.process_document("pan_card.pdf", "pan", pan_text, page=1))

    assert len(vendor_facts) >= 2

    # 3. Simulate Deterministic Rule Engine Evaluation (Phase 3)
    engine = DeterministicRuleEngine(
        requirements=tender_requirements,
        facts=vendor_facts,
        bid_due_date="2026-12-31"
    )

    verdict, evaluation_results = engine.evaluate_all()

    # 4. Assertions on final eligibility and explanations
    assert verdict == "eligible"
    assert len(evaluation_results) == 2

    turnover_res = next(r for r in evaluation_results if r.requirement_id == "REQ-001")
    assert turnover_res.outcome == "PASS"
    assert turnover_res.found_value == 55000000.0
    assert "55000000.0" in turnover_res.explanation
    assert "tender_notice_1.pdf" in turnover_res.explanation

    pan_res = next(r for r in evaluation_results if r.requirement_id == "REQ-002")
    assert pan_res.outcome == "PASS"
    assert "PASS" in pan_res.explanation
