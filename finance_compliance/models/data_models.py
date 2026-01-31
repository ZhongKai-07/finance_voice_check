from typing import List, Optional
from pydantic import BaseModel, Field

class DialogueTurn(BaseModel):
    speaker: str
    content: str
    timestamp: Optional[float] = None

class ComplianceCheckItem(BaseModel):
    category: str = Field(..., description="Category of the check, e.g., 'Identity Verification'")
    requirement: str = Field(..., description="Specific requirement from the template")
    status: str = Field(..., description="Status: 'Confirmed' (确实), 'Incomplete' (不完善), 'Missing' (缺失)")
    evidence: Optional[str] = Field(None, description="Quote from the dialogue supporting the status")
    analysis: Optional[str] = Field(None, description="Reasoning for the judgment")

class ComplianceReport(BaseModel):
    report_id: str
    product_type: str
    dialogue_summary: str
    checklist: List[ComplianceCheckItem] = []
    final_order_confirmed: bool = Field(..., description="Whether the client explicitly confirmed the order at the end")
    final_order_evidence: Optional[str] = None
    raw_dialogue: List[DialogueTurn]
