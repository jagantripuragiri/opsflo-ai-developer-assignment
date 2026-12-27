"""Data models and validation for the maintenance agent.

Every value that leaves the classifier passes through these Pydantic models, so the
rest of the application (JSON output, SQL storage) can rely on:
  * category  being exactly one of the 4 allowed categories
  * priority  being exactly one of the 3 allowed priority levels
"""

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, field_validator

MIN_COMPLAINT_LENGTH = 3
MAX_COMPLAINT_LENGTH = 2000


def normalize_complaint(text: str) -> str:
    """Collapse whitespace and enforce length limits. Raises ValueError on bad input."""
    if not isinstance(text, str):
        raise ValueError("complaint must be text")
    cleaned = " ".join(text.split())
    if len(cleaned) < MIN_COMPLAINT_LENGTH:
        raise ValueError("complaint is empty or too short to classify")
    if len(cleaned) > MAX_COMPLAINT_LENGTH:
        raise ValueError(f"complaint is longer than {MAX_COMPLAINT_LENGTH} characters")
    return cleaned


class Category(str, Enum):
    ELECTRICAL = "Electrical"
    MECHANICAL = "Mechanical"
    SENSOR = "Sensor"
    UNKNOWN = "Unknown"


class Priority(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class ClassificationMethod(str, Enum):
    LLM = "llm"              # classified by Gemini
    RULE_BASED = "rule_based"  # keyword fallback (no API key / API error / --rules-only)


class ClassificationResult(BaseModel):
    """Schema the LLM is forced to fill in (structured output).

    Because the fields are Enums, Gemini receives them as an enum constraint in the
    JSON schema, and Pydantic rejects anything outside the allowed values.
    """

    category: Category = Field(description="Exactly one of: Electrical, Mechanical, Sensor, Unknown.")
    priority: Priority = Field(description="Exactly one of: Low, Medium, High.")
    reason: str = Field(description="One short sentence justifying the category and priority.")


class ComplaintRecord(BaseModel):
    """The final structured JSON output, and the shape of one row in the database."""

    id: int | None = None
    complaint: str
    category: Category
    priority: Priority
    reason: str = ""
    method: ClassificationMethod
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc).replace(microsecond=0)
    )

    @field_validator("complaint", mode="before")
    @classmethod
    def validate_complaint(cls, value: str) -> str:
        return normalize_complaint(value)

    def to_output_dict(self) -> dict:
        """JSON-friendly dict with plain string values (used for printing and files)."""
        return self.model_dump(mode="json", exclude_none=True)
