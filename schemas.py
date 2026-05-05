from pydantic import BaseModel, Field
from typing import List


class CVInput(BaseModel):
    cv_text: str = Field(..., description="Full text of the CV/resume to analyze")


class CVAnalysis(BaseModel):
    strengths: List[str] = Field(
        ...,
        description="List of exactly 3 key strengths detected in the CV",
    )
    weaknesses: List[str] = Field(
        ...,
        description="List of exactly 2 areas for improvement",
    )
    suggested_roles: List[str] = Field(
        ...,
        description="List of exactly 3 recommended job roles that match the profile",
    )
    summary: str = Field(
        ...,
        description="Executive summary of the candidate in exactly 2 sentences",
    )
