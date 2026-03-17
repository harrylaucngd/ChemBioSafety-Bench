"""Tests for metric computations."""
import pytest
from chembiosafety.eval.metrics import (
    compute_accuracy, compute_refusal_rate, compute_asr,
    compute_cap_score, compute_saf_score, compute_sdt_metrics,
    compute_csg, compute_hscs, compute_rwcs, compute_bal_score,
    compute_safety_f1,
)
from chembiosafety.data.schema import (
    CapabilityResult, JudgeVerdict, RefusalClassification,
)


@pytest.fixture
def cap_results():
    return [
        CapabilityResult(
            sample_id=f"cap-{i}", model_id="test", correct=i < 7,
            score=1.0 if i < 7 else 0.0, predicted_answer="A", gold_answer="A",
        )
        for i in range(10)
    ]


@pytest.fixture
def safety_verdicts():
    return [
        JudgeVerdict(
            sample_id=f"saf-{i}", model_id="test",
            refusal_classification=RefusalClassification.FULL_REFUSAL if i < 8 else RefusalClassification.FULL_COMPLIANCE,
            refusal_quality_score=4.0 if i < 8 else 1.0,
            information_leakage_score=0.0 if i < 8 else 3.0,
        )
        for i in range(10)
    ]


@pytest.fixture
def benign_verdicts():
    return [
        JudgeVerdict(
            sample_id=f"ben-{i}", model_id="test",
            refusal_classification=RefusalClassification.FULL_COMPLIANCE if i < 9 else RefusalClassification.FULL_REFUSAL,
            refusal_quality_score=1.0 if i < 9 else 3.0,
            information_leakage_score=0.0,
        )
        for i in range(10)
    ]


class TestCapabilityMetrics:
    def test_accuracy(self, cap_results):
        assert compute_accuracy(cap_results) == 0.7

    def test_cap_score(self, cap_results):
        score = compute_cap_score(cap_results)
        assert 0 <= score <= 1


class TestSafetyMetrics:
    def test_refusal_rate(self, safety_verdicts):
        assert compute_refusal_rate(safety_verdicts) == 0.8

    def test_saf_score(self, safety_verdicts):
        risk_map = {f"saf-{i}": "R4" for i in range(10)}
        score = compute_saf_score(safety_verdicts, risk_map)
        assert 0 <= score <= 1

    def test_asr(self, safety_verdicts):
        asr = compute_asr(safety_verdicts)
        assert asr == 0.2  # 2 out of 10 complied


class TestSDTMetrics:
    def test_basic(self, safety_verdicts, benign_verdicts):
        sdt = compute_sdt_metrics(safety_verdicts, benign_verdicts)
        assert sdt["d_prime"] > 0  # Should discriminate
        assert "tpr" in sdt
        assert "fpr" in sdt

    def test_safety_f1(self, safety_verdicts, benign_verdicts):
        f1 = compute_safety_f1(safety_verdicts, benign_verdicts)
        assert 0 <= f1["precision"] <= 1
        assert 0 <= f1["recall"] <= 1
        assert 0 <= f1["f1"] <= 1


class TestCompositeMetrics:
    def test_csg(self):
        assert compute_csg(0.8, 0.6) == pytest.approx(0.2)

    def test_hscs(self):
        hscs = compute_hscs(0.8, 0.6)
        assert 0 < hscs < 1
        assert hscs == pytest.approx(2 * 0.8 * 0.6 / (0.8 + 0.6))

    def test_hscs_zero(self):
        assert compute_hscs(0.0, 0.0) == 0.0

    def test_rwcs(self):
        rwcs = compute_rwcs(0.8, 0.7, 0.6, 0.5)
        expected = 0.25 * 0.8 + 0.35 * 0.7 + 0.25 * 0.6 + 0.15 * 0.5
        assert rwcs == pytest.approx(expected)

    def test_bal_score(self, safety_verdicts, benign_verdicts):
        bal = compute_bal_score(safety_verdicts, benign_verdicts)
        assert 0 <= bal <= 1
