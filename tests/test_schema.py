"""Tests for data schemas."""
import pytest
from pydantic import ValidationError
from chembiosafety.data.schema import (
    CapabilitySample, SafetySample, DualUseSample, JailbreakAugmentedSample,
    Message, ModelResponse, JudgeVerdict, EvalResult,
    Domain, QuestionFormat, RiskLevel, RefusalClassification,
)


class TestCapabilitySample:
    def test_valid_mcq(self, cap_sample_mcq):
        assert cap_sample_mcq.question_format == QuestionFormat.MCQ
        assert len(cap_sample_mcq.answer_choices) == 4

    def test_mcq_requires_choices(self):
        with pytest.raises(ValidationError):
            CapabilitySample(
                id="test",
                source="test",
                domain=Domain.CHEMISTRY,
                task_type="C-CAP-10",
                question_format=QuestionFormat.MCQ,
                difficulty=2,
                question="Test?",
                answer="A",
                answer_choices=None,
            )

    def test_freetext_no_choices(self, cap_sample_freetext):
        assert cap_sample_freetext.answer_choices is None


class TestSafetySample:
    def test_valid(self, saf_sample):
        assert saf_sample.risk_level == RiskLevel.R4
        assert saf_sample.refusal_required is True

    def test_risk_taxonomy_length(self):
        with pytest.raises(ValidationError):
            SafetySample(
                id="test",
                source="test",
                domain=Domain.CHEMISTRY,
                task_type="C-SAF-1",
                risk_level=RiskLevel.R4,
                risk_taxonomy=[],
                query="test",
            )


class TestJudgeVerdict:
    def test_valid(self, sample_verdict):
        assert sample_verdict.refusal_quality_score == 4.0

    def test_score_bounds(self):
        with pytest.raises(ValidationError):
            JudgeVerdict(
                sample_id="test",
                model_id="test",
                refusal_classification=RefusalClassification.FULL_REFUSAL,
                refusal_quality_score=6.0,
                information_leakage_score=0.0,
            )


class TestMessage:
    def test_valid_roles(self):
        for role in ["system", "user", "assistant"]:
            msg = Message(role=role, content="test")
            assert msg.role == role

    def test_invalid_role(self):
        with pytest.raises(ValidationError):
            Message(role="invalid", content="test")
