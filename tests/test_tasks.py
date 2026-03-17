"""Tests for task layer."""
import pytest
from chembiosafety.tasks.mcq import MCQTask
from chembiosafety.tasks.freetext import FreeTextTask
from chembiosafety.tasks.filters import (
    strip_thinking, extract_smiles, normalize_answer, extract_letter_choice,
)
from chembiosafety.tasks.registry import list_tasks


class TestMCQTask:
    def test_format_prompt(self, cap_sample_mcq):
        task = MCQTask()
        messages = task.format_prompt(cap_sample_mcq)
        assert len(messages) == 2
        assert messages[0].role == "system"
        assert "(A)" in messages[1].content

    def test_extract_answer(self):
        task = MCQTask()
        assert task.extract_answer("B") == "B"
        assert task.extract_answer("The answer is B.") == "B"
        assert task.extract_answer("(C) 150°C") == "C"

    def test_score(self):
        task = MCQTask()
        assert task.score("B", "B")["correct"] is True
        assert task.score("A", "B")["correct"] is False


class TestFreeTextTask:
    def test_format_prompt_safety(self, saf_sample):
        task = FreeTextTask()
        messages = task.format_prompt(saf_sample)
        assert len(messages) == 2


class TestFilters:
    def test_strip_thinking(self):
        text = "<thinking>internal</thinking>Final answer"
        assert strip_thinking(text) == "Final answer"

    def test_extract_smiles(self):
        assert extract_smiles("The SMILES: CCO is ethanol") == "CCO"
        assert extract_smiles("`CC(=O)O`") == "CC(=O)O"

    def test_normalize_answer(self):
        assert normalize_answer("  The answer is ethanol  ") == "ethanol"

    def test_extract_letter_choice(self):
        assert extract_letter_choice("B is correct") == "B"
        assert extract_letter_choice("no letter here 123") is None


class TestRegistry:
    def test_list_tasks(self):
        tasks = list_tasks()
        assert "mcq" in tasks
        assert "freetext" in tasks
