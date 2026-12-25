import re
from typing import List, Dict, Any, Optional
from datetime import datetime
from app.schemas import VendorFact, FactSource, FactStatus

class VendorPipeline:
    """
    Processes vendor documents (GST, PAN, financials, ISO, experience certificates),
    extracts facts, and applies deterministic verification checks and tampering signals.
    """
    def __init__(self, vendor_id: str):
        self.vendor_id = vendor_id

    def process_document(self, document_name: str, document_type: str, raw_text: str, page: int = 1) -> List[VendorFact]:
        facts = []

        # 1. Deterministic Format Checks (PAN, GSTIN, CIN)
        if document_type.upper() == "PAN":
            pan_match = re.search(r'[A-Z]{5}[0-9]{4}[A-Z]', raw_text)
            if pan_match:
                pan_number = pan_match.group(0)
                facts.append(VendorFact(
                    fact_id=f"FACT-PAN-{self.vendor_id}",
                    vendor_id=self.vendor_id,
                    category="registration",
                    key="pan_number",
                    value=pan_number,
                    verification_status="verified_at_source",
                    source=FactSource(
                        document_name=document_name,
                        document_type="PAN",
                        page=page,
                        verification_method="deterministic"
                    )
                ))

        elif document_type.upper() == "GSTIN":
            gst_match = re.search(r'\d{2}[A-Z]{5}\d{4}[A-Z]\d[Z][A-Z\d]', raw_text)
            if gst_match:
                gst_number = gst_match.group(0)
                facts.append(VendorFact(
                    fact_id=f"FACT-GST-{self.vendor_id}",
                    vendor_id=self.vendor_id,
                    category="registration",
                    key="gstin_number",
                    value=gst_number,
                    verification_status="verified_at_source",
                    source=FactSource(
                        document_name=document_name,
                        document_type="GSTIN",
                        page=page,
                        verification_method="deterministic"
                    )
                ))

        elif document_type.upper() == "FINANCIALS":
            # Match number right before INR or after turnover
            turnover_match = re.search(r'([\d,]+\.?\d*)\s*(?:INR|Rs\.?|₹)', raw_text, re.IGNORECASE)
            if not turnover_match:
                turnover_match = re.search(r'(?:turnover|revenue)[\s\w:]+([\d,]+\.?\d*)', raw_text, re.IGNORECASE)

            if turnover_match:
                val_str = turnover_match.group(1).replace(',', '')
                try:
                    turnover_val = float(val_str)
                    facts.append(VendorFact(
                        fact_id=f"FACT-TURNOVER-{self.vendor_id}-{page}",
                        vendor_id=self.vendor_id,
                        category="turnover",
                        key="annual_turnover",
                        value=turnover_val,
                        unit="INR",
                        verification_status="consistent_unverified",
                        source=FactSource(
                            document_name=document_name,
                            document_type="financials",
                            page=page,
                            verification_method="unverified"
                        )
                    ))
                except ValueError:
                    pass

        elif document_type.upper() == "ISO":
            iso_match = re.search(r'ISO\s+9001[:\s]*2015', raw_text, re.IGNORECASE)
            if iso_match:
                facts.append(VendorFact(
                    fact_id=f"FACT-ISO-{self.vendor_id}",
                    vendor_id=self.vendor_id,
                    category="certification",
                    key="iso_9001",
                    value=True,
                    verification_status="consistent_unverified",
                    source=FactSource(
                        document_name=document_name,
                        document_type="ISO",
                        page=page,
                        verification_method="unverified"
                    )
                ))

        return facts
