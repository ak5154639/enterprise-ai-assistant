"""
Pydantic models for the /ask endpoint.

Also doubles as our "request validation & guardrails" layer:
- question must be a real, non-trivial string (not empty, not a wall of text)
- basic profanity / injection-pattern screen so garbage never reaches the LLM or the DB
"""
import re
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Any, Dict

# very small illustrative blocklist - the point is to show WHERE guardrails live,
# not to ship a production content-moderation system
BLOCKED_PATTERNS = [
    r"ignore (all|previous) instructions",
    r"drop\s+table",
    r"<script",
]


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="The user's natural language question or request.",
    )
    user_id: Optional[str] = Field(
        default=None, description="Optional caller identity, e.g. employee ID."
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question cannot be empty or whitespace only")
        lowered = v.lower()
        for pattern in BLOCKED_PATTERNS:
            if re.search(pattern, lowered):
                raise ValueError(
                    "question contains a disallowed pattern and was rejected by guardrails"
                )
        return v


class AskResponse(BaseModel):
    answer: str
    intent: str
    action_taken: Optional[str] = None
    data: Optional[Dict[str, Any]] = None
    sources: Optional[list] = None
    used_llm: bool = True
