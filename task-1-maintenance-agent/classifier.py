"""Complaint classification and priority assignment.

Two strategies share one interface (`classify(text) -> ClassificationResult`):

1. LLMClassifier   - Gemini via LangChain with *structured output*: the model must fill
                     the ClassificationResult schema, and Pydantic validates the enums.
2. RuleBasedClassifier - deterministic keyword scoring. Used as a baseline, for offline
                     runs (--rules-only), and as an automatic fallback when the LLM is
                     unavailable (missing key, network error, quota, invalid output).

`MaintenanceClassifier` wires them together so the application never crashes and never
stores an unvalidated label: every record states which method produced it.
"""

import logging
import re

from pydantic import ValidationError

import config
from models import (
    Category,
    ClassificationMethod,
    ClassificationResult,
    ComplaintRecord,
    Priority,
    normalize_complaint,
)
from prompt import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- rules
# Keyword -> weight. Patterns are regex fragments matched on word boundaries, so
# "wire" matches "wire"/"wires"/"wiring" via the explicit alternatives below.
CATEGORY_KEYWORDS: dict[Category, dict[str, int]] = {
    Category.ELECTRICAL: {
        r"wir(e|es|ing)": 3, r"cables?": 2, r"spark(s|ing)?": 3, r"short[- ]circuit": 3,
        r"breakers?": 3, r"fuses?": 3, r"voltage": 3, r"power( supply)?": 2, r"tripp(ed|ing)": 3,
        r"electric(al)?": 3, r"shock": 3, r"panel": 2, r"motor": 1,
        r"burning smell": 2, r"earth(ing)?|ground(ing)? fault": 3, r"insulation": 2,
    },
    Category.MECHANICAL: {
        r"belts?": 3, r"bearings?": 3, r"gear(s|box)?": 3, r"rollers?": 3, r"shafts?": 3,
        r"pump": 2, r"coupling": 3, r"leak(s|ing)?": 2, r"misalign(ed|ment)?": 3,
        r"vibrat(e|es|ing|ion)": 2, r"grind(ing)?": 2, r"squeal(ing)?|squeak(ing)?": 2,
        r"noise|noisy|rattl(e|ing)|knocking": 2, r"jam(med|ming|s)?": 3, r"lubricat(e|ion)|grease": 3,
        r"conveyor": 1, r"worn|wear": 2, r"hydraulic": 2, r"friction": 3,
    },
    Category.SENSOR: {
        r"sensors?": 4, r"readings?": 3, r"gauge": 3, r"probe": 3, r"calibrat(e|ion|ed)": 3,
        r"thermocouple": 4, r"transducer": 4, r"signal": 2, r"false alarm": 3,
        r"(not )?display(ing)?": 1, r"detect(ion|or)?": 2, r"measur(e|ement|ing)": 2,
    },
}

HIGH_PRIORITY_PATTERNS = [
    r"stopped", r"not working", r"won'?t start", r"does not start", r"shut ?down", r"broke(n)? down",
    r"fire", r"smoke|smoking", r"spark(s|ing)?", r"shock", r"burning", r"overheat(ing|ed)?",
    r"hazard|danger(ous)?|unsafe", r"emergency", r"injur(y|ed)", r"explo(de|sion)",
    r"damaged", r"major leak", r"seized", r"tripp(ed|ing)",
]
LOW_PRIORITY_PATTERNS = [
    r"minor", r"slight(ly)?", r"cosmetic", r"occasional(ly)?", r"routine", r"small",
    r"when (convenient|possible)", r"not urgent", r"paint", r"squeak(ing)?",
]


def _matches(pattern: str, text: str) -> bool:
    return re.search(rf"\b(?:{pattern})\b", text) is not None


class RuleBasedClassifier:
    """Keyword-scoring baseline. Transparent and free, but brittle to new wording."""

    method = ClassificationMethod.RULE_BASED

    def classify(self, complaint: str) -> ClassificationResult:
        text = complaint.lower()

        scores = {
            category: sum(weight for pattern, weight in keywords.items() if _matches(pattern, text))
            for category, keywords in CATEGORY_KEYWORDS.items()
        }
        best_category, best_score = max(scores.items(), key=lambda item: item[1])
        # A lone weak hint (e.g. only "motor" or "conveyor") is not enough evidence.
        category = best_category if best_score >= 2 else Category.UNKNOWN

        if any(_matches(p, text) for p in HIGH_PRIORITY_PATTERNS):
            priority = Priority.HIGH
        elif any(_matches(p, text) for p in LOW_PRIORITY_PATTERNS):
            priority = Priority.LOW
        else:
            priority = Priority.MEDIUM

        matched = [cat.value for cat, score in scores.items() if score > 0]
        reason = (
            f"Keyword scores {{{', '.join(f'{c.value}: {s}' for c, s in scores.items())}}}; "
            f"priority from severity keywords."
            if matched
            else "No known fault keywords found; priority from severity keywords."
        )
        return ClassificationResult(category=category, priority=priority, reason=reason)


# --------------------------------------------------------------------------- LLM
class LLMClassifier:
    """Gemini classifier using LangChain structured output."""

    method = ClassificationMethod.LLM

    def __init__(self, api_key: str, model: str):
        # Imported lazily so --rules-only works even if the LLM package is missing.
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=model,
            api_key=api_key,
            timeout=config.LLM_TIMEOUT_SECONDS,
            max_retries=config.LLM_MAX_RETRIES,
        )
        prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_PROMPT), ("human", USER_PROMPT_TEMPLATE)]
        )
        # with_structured_output sends ClassificationResult's JSON schema to Gemini and
        # parses + validates the reply into a ClassificationResult instance.
        self._chain = prompt | llm.with_structured_output(ClassificationResult)

    def classify(self, complaint: str) -> ClassificationResult:
        result = self._chain.invoke({"complaint": complaint})
        if not isinstance(result, ClassificationResult):  # defensive: None / dict replies
            raise ValueError(f"LLM returned an unexpected structure: {result!r}")
        return result


# --------------------------------------------------------------------------- facade
class MaintenanceClassifier:
    """Tries the LLM first and falls back to rules, always returning a validated record."""

    def __init__(self, use_llm: bool = True):
        self.rules = RuleBasedClassifier()
        self.llm: LLMClassifier | None = None

        if not use_llm:
            logger.info("LLM disabled - using rule-based classification only.")
        elif not config.GEMINI_API_KEY:
            logger.warning("GEMINI_API_KEY is not set - falling back to rule-based classification.")
        else:
            try:
                self.llm = LLMClassifier(config.GEMINI_API_KEY, config.GEMINI_MODEL)
            except Exception as exc:  # e.g. package not installed / bad config
                logger.warning("Could not initialise the LLM (%s) - using rules.", exc)

    @property
    def active_method(self) -> ClassificationMethod:
        return ClassificationMethod.LLM if self.llm else ClassificationMethod.RULE_BASED

    def classify(self, complaint: str) -> ComplaintRecord:
        # Validate the raw input first (whitespace, length) - raises ValueError.
        cleaned = normalize_complaint(complaint)

        result, method = None, ClassificationMethod.RULE_BASED
        if self.llm is not None:
            try:
                result, method = self.llm.classify(cleaned), ClassificationMethod.LLM
            except (ValidationError, ValueError) as exc:
                logger.warning("LLM output failed validation (%s) - using rules.", exc)
            except Exception as exc:  # network, quota, timeout, auth ...
                logger.warning("LLM call failed (%s: %s) - using rules.", type(exc).__name__, exc)

        if result is None:
            result = self.rules.classify(cleaned)

        return ComplaintRecord(
            complaint=cleaned,
            category=result.category,
            priority=result.priority,
            reason=result.reason,
            method=method,
        )
