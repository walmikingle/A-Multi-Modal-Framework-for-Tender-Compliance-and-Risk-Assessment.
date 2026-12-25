from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any

# ==========================================
# 1. TENDER REQUIREMENTS SCHEMA (Phase 0 & 1)
# ==========================================

RequirementType = Literal[
    "turnover",
    "net_worth",
    "experience",
    "certification",
    "registration",
    "document",
    "declaration",
    "other"
]

RequirementWeight = Literal["mandatory", "scored", "informational"]

EvaluabilityStatus = Literal["automatic", "needs_judgement", "manual_only"]

class TenderTest(BaseModel):
    metric: str = Field(..., description="e.g., annual turnover, net worth, similar work value")
    aggregate: Optional[str] = Field(None, description="e.g., average, sum, latest")
    window: Optional[str] = Field(None, description="e.g., last 3 financial years")
    operator: Literal["at_least", "at_most", "exactly", "contains", "equals", "not_equals", "in"] = Field(..., description="Comparison operator")
    threshold: Any = Field(..., description="Numeric value or string threshold, e.g. 50000000")
    unit: Optional[str] = Field(None, description="e.g., INR, USD, years, count, percentage")

class Traceability(BaseModel):
    clause_text: str = Field(..., description="Exact excerpt from the tender clause")
    document_name: str = Field(..., description="Source document filename")
    document_version: str = Field("1.0", description="Version of tender document or corrigendum")
    page: int = Field(..., description="Page number")
    bounding_box: Optional[List[float]] = Field(None, description="[ymin, xmin, ymax, xmax] normalized or absolute coordinates")

class TenderRequirement(BaseModel):
    requirement_id: str = Field(..., description="Unique ID for the requirement, e.g. REQ-001")
    type: RequirementType
    title: str = Field(..., description="Short summary of requirement")
    description: str = Field(..., description="Full requirement description")
    test: Optional[TenderTest] = Field(None, description="Structured test parameters if quantitative")
    logic_group: Optional[str] = Field(None, description="Group ID for AND/OR alternatives")
    weight: RequirementWeight = Field("mandatory", description="Mandatory, scored, or informational")
    traceability: Traceability
    evaluability: EvaluabilityStatus = Field("automatic", description="Automatic, needs_judgement, or manual_only")


# ==========================================
# 2. VENDOR FACTS SCHEMA (Phase 0 & 2)
# ==========================================

FactStatus = Literal["verified_at_source", "consistent_unverified", "self_declared", "mismatch", "expired", "unknown"]

class FactSource(BaseModel):
    document_name: str
    document_type: str = Field(..., description="e.g., GSTIN, PAN, Financials, ISO, Experience Certificate")
    page: int
    bounding_box: Optional[List[float]] = None
    verification_method: Literal["deterministic", "api_lookup", "icai_udin", "manual", "unverified"] = "unverified"

class VendorFact(BaseModel):
    fact_id: str
    vendor_id: str
    category: str = Field(..., description="e.g., turnover, net_worth, iso_certification, gst, pan, experience")
    key: str = Field(..., description="Specific metric or attribute name")
    value: Any = Field(..., description="Extracted value (numeric, string, bool, dict)")
    unit: Optional[str] = None
    validity_start: Optional[str] = Field(None, description="ISO date string")
    validity_end: Optional[str] = Field(None, description="ISO date string")
    verification_status: FactStatus = "self_declared"
    source: FactSource
    version: int = Field(1, description="Fact version; newer certificates increment version")
    supersedes_fact_id: Optional[str] = Field(None, description="ID of previous fact this replaces")


# ==========================================
# 3. RULE EVALUATION SCHEMA (Phase 3)
# ==========================================

ResultOutcome = Literal["PASS", "FAIL", "UNKNOWN"]
TenderVerdictStatus = Literal["eligible", "likely_eligible", "needs_information", "not_eligible"]

class RequirementEvaluationResult(BaseModel, extra="allow"):
    requirement_id: str
    outcome: ResultOutcome
    found_value: Any = None
    required_value: Any = None
    explanation: str
    fact_ids_used: List[str] = Field(default_factory=list)
    trace: Dict[str, Any] = Field(default_factory=dict)
