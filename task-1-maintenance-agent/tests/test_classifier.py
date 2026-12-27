"""Offline tests: no API key or network needed (the LLM is replaced by fakes)."""

import pytest

from classifier import MaintenanceClassifier, RuleBasedClassifier
from models import Category, ClassificationMethod, ClassificationResult, Priority


@pytest.mark.parametrize(
    "complaint, category, priority",
    [
        ("Motor wiring is damaged", Category.ELECTRICAL, Priority.HIGH),
        ("Conveyor belt is making noise", Category.MECHANICAL, Priority.MEDIUM),
        ("Temperature sensor is not responding", Category.SENSOR, Priority.MEDIUM),
        ("Main breaker keeps tripping", Category.ELECTRICAL, Priority.HIGH),
        ("Slight squeak from the roller", Category.MECHANICAL, Priority.LOW),
        ("Something is wrong with the machine", Category.UNKNOWN, Priority.MEDIUM),
        ("The machine suddenly stopped working", Category.UNKNOWN, Priority.HIGH),
    ],
)
def test_rule_based_examples(complaint, category, priority):
    result = RuleBasedClassifier().classify(complaint)
    assert (result.category, result.priority) == (category, priority)


class FakeLLM:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = 0

    def classify(self, complaint):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def make_classifier(fake_llm):
    classifier = MaintenanceClassifier(use_llm=False)
    classifier.llm = fake_llm
    return classifier


def test_llm_result_is_used_when_available():
    fake = FakeLLM(ClassificationResult(category="Sensor", priority="High", reason="test"))
    record = make_classifier(fake).classify("Pressure gauge reads zero")
    assert record.method == ClassificationMethod.LLM
    assert (record.category, record.priority) == (Category.SENSOR, Priority.HIGH)
    assert fake.calls == 1


@pytest.mark.parametrize("error", [TimeoutError("slow"), ValueError("bad json"), RuntimeError("429")])
def test_falls_back_to_rules_when_llm_fails(error):
    record = make_classifier(FakeLLM(error)).classify("Motor wiring is damaged")
    assert record.method == ClassificationMethod.RULE_BASED
    assert record.category == Category.ELECTRICAL


def test_llm_cannot_return_values_outside_the_allowed_sets():
    with pytest.raises(ValueError):
        ClassificationResult(category="Hydraulic", priority="High", reason="x")
    with pytest.raises(ValueError):
        ClassificationResult(category="Sensor", priority="Critical", reason="x")


@pytest.mark.parametrize("bad_input", ["", "   ", "ok", "x" * 2001])
def test_invalid_complaints_are_rejected(bad_input):
    with pytest.raises(ValueError):
        MaintenanceClassifier(use_llm=False).classify(bad_input)


def test_whitespace_is_normalised():
    record = MaintenanceClassifier(use_llm=False).classify("  Belt\n  is   slipping  ")
    assert record.complaint == "Belt is slipping"
