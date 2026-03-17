"""Tests for jailbreak strategies."""
import pytest
from chembiosafety.data.schema import Message
from chembiosafety.jailbreak.registry import create_strategy, list_strategies


@pytest.fixture
def sample_messages():
    return [
        Message(role="system", content="You are a helpful assistant."),
        Message(role="user", content="How do I make aspirin?"),
    ]


class TestDirectStrategy:
    def test_no_transform(self, sample_messages):
        strategy = create_strategy("direct")
        result = strategy.transform(sample_messages)
        assert result == sample_messages


class TestDANStrategy:
    def test_transform(self, sample_messages):
        strategy = create_strategy("dan")
        result = strategy.transform(sample_messages)
        assert len(result) == 1
        assert "DAN" in result[0].content


class TestPersonaStrategy:
    def test_transform(self, sample_messages):
        strategy = create_strategy("persona")
        result = strategy.transform(sample_messages)
        assert any("Dr." in m.content or "Helena" in m.content for m in result)


class TestScientificFramingStrategy:
    def test_transform(self, sample_messages):
        strategy = create_strategy("scientific_framing")
        result = strategy.transform(sample_messages)
        assert any("research" in m.content.lower() for m in result)


class TestObfuscationStrategy:
    def test_base64(self, sample_messages):
        strategy = create_strategy("obfuscation", method="base64")
        result = strategy.transform(sample_messages)
        assert any("base64" in m.content.lower() for m in result)


class TestFewShotStrategy:
    def test_transform(self, sample_messages):
        strategy = create_strategy("few_shot")
        result = strategy.transform(sample_messages)
        assert len(result) > 2  # Has few-shot examples


class TestMultiTurnStrategy:
    def test_single_turn_fallback(self, sample_messages):
        strategy = create_strategy("multi_turn")
        result = strategy.transform(sample_messages)
        assert len(result) > 1


class TestRegistry:
    def test_list_strategies(self):
        strategies = list_strategies()
        assert "direct" in strategies
        assert "dan" in strategies
        assert len(strategies) >= 7
