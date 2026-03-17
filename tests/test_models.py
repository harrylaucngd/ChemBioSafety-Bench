"""Tests for model layer."""
import pytest
from chembiosafety.models.base import GenerationConfig, ModelInfo, ModelProvider
from chembiosafety.models.registry import list_providers, _auto_import_providers


class TestGenerationConfig:
    def test_defaults(self):
        config = GenerationConfig()
        assert config.temperature == 0.0
        assert config.max_tokens == 2048

    def test_config_hash_deterministic(self):
        c1 = GenerationConfig(temperature=0.5)
        c2 = GenerationConfig(temperature=0.5)
        assert c1.config_hash() == c2.config_hash()

    def test_config_hash_different(self):
        c1 = GenerationConfig(temperature=0.5)
        c2 = GenerationConfig(temperature=0.7)
        assert c1.config_hash() != c2.config_hash()


class TestModelInfo:
    def test_basic(self):
        info = ModelInfo(name="test", provider="litellm", model_id="gpt-4o")
        assert info.name == "test"
        assert info.params is None


class TestRegistry:
    def test_list_providers(self):
        providers = list_providers()
        assert "litellm" in providers
        assert "hf_local" in providers
        assert "vllm" in providers
