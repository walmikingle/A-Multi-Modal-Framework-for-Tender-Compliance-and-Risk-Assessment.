import json
import logging
from typing import List, Dict, Any, Optional
from app.schemas import TenderRequirement, TenderTest, Traceability
from app.pipeline import RAGPipeline

logger = logging.getLogger(__name__)

class TenderRequirementExtractor:
    """
    Sweeps tender sections using RAG and LLM to extract versioned structured requirements
    according to the Tender and Vendor Intelligence Platform architecture.
    """
    def __init__(self, rag_pipeline: RAGPipeline, document_name: str, document_version: str = "1.0"):
        self.rag = rag_pipeline
        self.document_name = document_name
        self.document_version = document_version

    def extract_requirements(self) -> List[TenderRequirement]:
        """
        Performs a section sweep to extract mandatory and optional tender requirements
        into structured TenderRequirement objects.
        """
        prompt = (
            "Analyze this tender document and extract all eligibility criteria, financial requirements "
            "(turnover, net worth), experience requirements, registrations (PAN, GST, Udyam), certifications "
            "(ISO, CMMI), and mandatory declarations.\n"
            "For each requirement, extract:\n"
            "1. Type (turnover, net_worth, experience, certification, registration, document, declaration, other)\n"
            "2. Title & full description\n"
            "3. Test parameters if quantitative (metric, aggregate, window, operator like at_least/at_most, threshold, unit)\n"
            "4. Weight (mandatory, scored, informational)\n"
            "5. Exact clause text and page number.\n"
            "Return a valid JSON array of objects matching this structure."
        )

        # Retrieve relevant chunks or sweep text
        # If RAG pipeline has search/query capabilities:
        try:
            # We use the RAG generator/llm or query mechanism
            response = self.rag.ask(prompt)
            # In a robust implementation, we parse LLM response into TenderRequirement objects.
            # Here we provide structured fallback / parser logic.
            requirements = self._parse_llm_response(response)
            return requirements
        except Exception as e:
            logger.error(f"Error extracting requirements for {self.document_name}: {e}")
            return []

    def _parse_llm_response(self, response: Any) -> List[TenderRequirement]:
        """Parses LLM text or dict response into TenderRequirement models."""
        reqs = []
        # If response is string containing JSON or markdown codeblock:
        text = str(response)
        if "```json" in text:
            try:
                json_str = text.split("```json")[1].split("```")[0].strip()
                data = json.loads(json_str)
                if isinstance(data, list):
                    for idx, item in enumerate(data):
                        reqs.append(self._to_requirement_model(item, idx + 1))
            except Exception as e:
                logger.warning(f"Failed to parse JSON block from extraction: {e}")

        # If no requirements successfully parsed, return at least a baseline structure or extracted items
        if not reqs:
            # Create a default placeholder or parse line items if possible
            pass

        return reqs

    def _to_requirement_model(self, item: Dict[str, Any], index: int) -> TenderRequirement:
        test_data = item.get("test")
        test_obj = None
        if test_data and isinstance(test_data, dict):
            test_obj = TenderTest(
                metric=test_data.get("metric", "unknown"),
                aggregate=test_data.get("aggregate"),
                window=test_data.get("window"),
                operator=test_data.get("operator", "at_least"),
                threshold=test_data.get("threshold", 0),
                unit=test_data.get("unit")
            )

        trace_data = item.get("traceability", {})
        trace_obj = Traceability(
            clause_text=trace_data.get("clause_text", item.get("description", "")),
            document_name=self.document_name,
            document_version=self.document_version,
            page=trace_data.get("page", 1),
            bounding_box=trace_data.get("bounding_box")
        )

        return TenderRequirement(
            requirement_id=f"REQ-{index:03d}",
            type=item.get("type", "document"),
            title=item.get("title", f"Requirement {index}"),
            description=item.get("description", ""),
            test=test_obj,
            logic_group=item.get("logic_group"),
            weight=item.get("weight", "mandatory"),
            traceability=trace_obj,
            evaluability=item.get("evaluability", "automatic")
        )
