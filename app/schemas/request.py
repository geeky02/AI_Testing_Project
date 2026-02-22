"""Inbound API request schemas with full validation."""
import re
from typing import Annotated

from pydantic import BaseModel, Field, field_validator

# Allowed enum values — validated against DB at runtime, but pre-checked here
ALLOWED_GOAL_TYPES = frozenset(
    {"career_change", "skill_upgrade", "project_based", "certification", "exploration"}
)
ALLOWED_TONES = frozenset({"encouraging", "direct", "academic", "coaching"})

# Sanitization: reject obvious prompt-injection patterns
_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+previous|system\s+prompt|forget\s+all|act\s+as|jailbreak)",
    re.IGNORECASE,
)


class GenerateRequest(BaseModel):
    """POST /api/v1/generate request body."""

    user_text: Annotated[
        str,
        Field(
            min_length=10,
            max_length=2000,
            description="Free-text learning goal description",
            examples=["I want to transition to a data science career within 6 months."],
        ),
    ]
    goal_type: Annotated[
        str | None,
        Field(
            default=None,
            description=(
                "One of: career_change | skill_upgrade | project_based | "
                "certification | exploration. Null = resolved by CAG."
            ),
        ),
    ] = None
    constraints: Annotated[
        list[str],
        Field(
            default_factory=list,
            max_length=10,
            description="Constraint codes (e.g. no_paid_resources, max_4hrs_week)",
        ),
    ]
    tone: Annotated[
        str | None,
        Field(
            default=None,
            description="One of: encouraging | direct | academic | coaching. Null = resolved by CAG.",
        ),
    ] = None
    metadata: Annotated[
        dict,
        Field(
            default_factory=dict,
            description="Arbitrary structured context forwarded to the workflow",
        ),
    ]

    @field_validator("user_text")
    @classmethod
    def sanitize_user_text(cls, v: str) -> str:
        v = v.strip()
        if _INJECTION_PATTERNS.search(v):
            raise ValueError("user_text contains disallowed patterns")
        return v

    @field_validator("goal_type")
    @classmethod
    def validate_goal_type(cls, v: str | None) -> str | None:
        if v is not None and v not in ALLOWED_GOAL_TYPES:
            raise ValueError(f"goal_type must be one of {sorted(ALLOWED_GOAL_TYPES)}")
        return v

    @field_validator("tone")
    @classmethod
    def validate_tone(cls, v: str | None) -> str | None:
        if v is not None and v not in ALLOWED_TONES:
            raise ValueError(f"tone must be one of {sorted(ALLOWED_TONES)}")
        return v

    model_config = {"json_schema_extra": {
        "example": {
            "user_text": "I want to transition to a data science career. I only have evenings free.",
            "goal_type": "career_change",
            "constraints": ["no_paid_resources", "max_4hrs_week"],
            "tone": "encouraging",
            "metadata": {"current_level": "intermediate", "target_timeline_months": 6},
        }
    }}
