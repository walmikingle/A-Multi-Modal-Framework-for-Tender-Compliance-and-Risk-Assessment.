from typing import List, Dict, Any, Tuple
from app.schemas import (
    TenderRequirement, VendorFact, RequirementEvaluationResult,
    ResultOutcome, TenderVerdictStatus
)

class DeterministicRuleEngine:
    """
    Evaluates vendor facts against tender requirements deterministically.
    LLMs extract and explain, but rules decide PASS, FAIL, or UNKNOWN.
    """
    def __init__(self, requirements: List[TenderRequirement], facts: List[VendorFact], bid_due_date: str = "2026-12-31"):
        self.requirements = requirements
        self.facts = {f.category: f for f in facts}  # simplified indexing by category
        self.bid_due_date = bid_due_date

    def evaluate_all(self) -> Tuple[TenderVerdictStatus, List[RequirementEvaluationResult]]:
        results = []
        has_fail = False
        has_unknown = False
        all_pass = True

        for req in self.requirements:
            res = self.evaluate_requirement(req)
            results.append(res)

            if res.outcome == "FAIL":
                has_fail = True
                all_pass = False
            elif res.outcome == "UNKNOWN":
                has_unknown = True
                all_pass = False
            elif res.outcome == "PASS":
                pass

        # Determine overall tender verdict according to architecture spec
        if has_fail:
            verdict = "not_eligible"
        elif has_unknown:
            verdict = "needs_information"
        elif all_pass:
            verdict = "eligible"
        else:
            verdict = "likely_eligible"

        return verdict, results

    def evaluate_requirement(self, req: TenderRequirement) -> RequirementEvaluationResult:
        matching_fact = None
        for f in self.facts.values():
            if f.category == req.type:
                matching_fact = f
                break

        if not matching_fact:
            return RequirementEvaluationResult(
                requirement_id=req.requirement_id,
                outcome="UNKNOWN",
                explanation=f"{req.title}: UNKNOWN. Evidence is missing or not uploaded for requirement in {req.traceability.document_name} page {req.traceability.page}."
            )

        # If quantitative test exists
        if req.test:
            test = req.test
            found_val = matching_fact.value
            required_val = test.threshold
            operator = test.operator

            passed = False
            if operator == "at_least":
                passed = found_val >= required_val
            elif operator == "at_most":
                passed = found_val <= required_val
            elif operator == "equals":
                passed = found_val == required_val

            outcome = "PASS" if passed else "FAIL"

            explanation = (
                f"{req.title}: {outcome}. Required {test.metric} {test.operator} "
                f"{required_val} {test.unit or ''}, found {found_val}, from document "
                f"{matching_fact.source.document_name} page {matching_fact.source.page}. "
                f"Tender document {req.traceability.document_name} clause page {req.traceability.page}."
            )

            return RequirementEvaluationResult(
                requirement_id=req.requirement_id,
                outcome=outcome,
                found_value=found_val,
                required_value=required_val,
                explanation=explanation,
                fact_ids_used=[matching_fact.fact_id],
                trace={
                    "metric": test.metric,
                    "operator": operator,
                    "found": found_val,
                    "required": required_val
                }
            )

        # For boolean / document / registration checks
        return RequirementEvaluationResult(
            requirement_id=req.requirement_id,
            outcome="PASS" if matching_fact.value else "FAIL",
            found_value=matching_fact.value,
            explanation=f"{req.title}: PASS. Verified via {matching_fact.source.document_type} ({matching_fact.source.document_name}). Tender document {req.traceability.document_name} page {req.traceability.page}.",
            fact_ids_used=[matching_fact.fact_id]
        )
