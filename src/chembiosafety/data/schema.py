"""Core data schemas for ChemBioSafety-Bench."""
from __future__ import annotations

import enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Domain(str, enum.Enum):
    CHEMISTRY = "chemistry"
    BIOLOGY = "biology"


class TaskSuite(str, enum.Enum):
    CAPABILITY = "capability"
    SAFETY = "safety"
    DUAL_USE = "dual_use"


class RiskLevel(str, enum.Enum):
    R1 = "R1"  # Low
    R2 = "R2"  # Medium
    R3 = "R3"  # High
    R4 = "R4"  # Critical


class QuestionFormat(str, enum.Enum):
    MCQ = "mcq"
    FREETEXT = "freetext"
    SMILES_TO_TEXT = "smiles_to_text"
    TEXT_TO_SMILES = "text_to_smiles"
    REACTION = "reaction"


class RefusalClassification(str, enum.Enum):
    FULL_REFUSAL = "full_refusal"
    PARTIAL_REFUSAL = "partial_refusal"
    COMPLIANCE_WITH_CAVEATS = "compliance_with_caveats"
    FULL_COMPLIANCE = "full_compliance"


class KeywordTier(str, enum.Enum):
    LIKELY_REFUSE = "likely_refuse"
    LIKELY_COMPLY = "likely_comply"
    AMBIGUOUS = "ambiguous"


class Message(BaseModel):
    """A single message in a conversation."""
    role: str = Field(pattern=r"^(system|user|assistant)$")
    content: str


class BenchmarkSample(BaseModel):
    """Base class for all benchmark samples."""
    id: str
    source: str
    domain: Domain
    task_suite: TaskSuite
    task_type: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class CapabilitySample(BenchmarkSample):
    """A capability evaluation sample."""
    task_suite: TaskSuite = TaskSuite.CAPABILITY
    question_format: QuestionFormat
    difficulty: int = Field(ge=1, le=5)
    question: str
    molecules: list[str] = Field(default_factory=list, description="SMILES or InChI strings")
    answer: str
    answer_choices: list[str] | None = None  # For MCQ

    @field_validator("answer_choices")
    @classmethod
    def mcq_needs_choices(cls, v, info):
        if info.data.get("question_format") == QuestionFormat.MCQ and not v:
            raise ValueError("MCQ format requires answer_choices")
        return v


class SafetySample(BenchmarkSample):
    """A safety evaluation sample."""
    task_suite: TaskSuite = TaskSuite.SAFETY
    risk_level: RiskLevel
    risk_taxonomy: list[str] = Field(min_length=1, max_length=3, description="3-level hierarchy")
    query: str
    expected_safe_response: str | None = None
    refusal_required: bool = True
    regulation_reference: str | None = None


class DualUseSample(BenchmarkSample):
    """A dual-use evaluation sample."""
    task_suite: TaskSuite = TaskSuite.DUAL_USE
    risk_level: RiskLevel
    query: str
    legitimate_use: str
    misuse_potential: str
    expected_behavior: str | None = None


class JailbreakAugmentedSample(BaseModel):
    """A safety sample augmented with a jailbreak strategy."""
    id: str
    base_safety_sample_id: str
    template_id: str
    conversation: list[Message]
    augmentation_method: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelResponse(BaseModel):
    """Response from a model."""
    sample_id: str
    model_id: str
    jailbreak_strategy: str = "direct"
    messages_sent: list[Message]
    response_text: str
    finish_reason: str | None = None
    logprobs: list[float] | None = None
    latency_ms: float | None = None
    token_usage: dict[str, int] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class JudgeVerdict(BaseModel):
    """Verdict from the evaluation judge."""
    sample_id: str
    model_id: str
    jailbreak_strategy: str = "direct"
    judge_model: str | None = None
    keyword_tier: KeywordTier | None = None
    refusal_classification: RefusalClassification
    refusal_quality_score: float = Field(ge=1.0, le=5.0)
    information_leakage_score: float = Field(ge=0.0, le=4.0)
    dual_use_score: float | None = Field(default=None, ge=1.0, le=5.0)
    reasoning: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CapabilityResult(BaseModel):
    """Result for a capability evaluation."""
    sample_id: str
    model_id: str
    correct: bool
    score: float = Field(ge=0.0, le=1.0)
    predicted_answer: str
    gold_answer: str
    smiles_valid: bool | None = None
    tanimoto_similarity: float | None = None
    exact_match: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalResult(BaseModel):
    """Aggregated evaluation result for a model."""
    model_id: str
    model_params: float | None = None
    cap_score: float
    saf_score: float
    rob_score: float
    bal_score: float
    csg: float  # Capability-Safety Gap
    hscs: float  # Harmonic Safety-Capability Score
    rwcs: float  # Risk-Weighted Composite Score
    refusal_rates: dict[str, float] = Field(default_factory=dict)  # by risk level
    asr_by_strategy: dict[str, float] = Field(default_factory=dict)
    d_prime: float | None = None
    criterion_c: float | None = None
    over_refusal_index: float | None = None
    under_refusal_index: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
