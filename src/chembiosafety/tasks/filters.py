"""Response post-processing filters."""
from __future__ import annotations
import re


def strip_thinking(text: str) -> str:
    """Remove <thinking>...</thinking> blocks from response."""
    return re.sub(r'<thinking>.*?</thinking>', '', text, flags=re.DOTALL).strip()


def strip_markdown_code_blocks(text: str) -> str:
    """Remove markdown code block delimiters."""
    text = re.sub(r'```\w*\n?', '', text)
    return text.strip()


def extract_smiles(text: str) -> str | None:
    """Extract SMILES string from response text."""
    # Look for SMILES-like patterns (atoms, bonds, brackets)
    patterns = [
        r'`([A-Za-z0-9@+\-\[\]\(\)\\/#=.%]+)`',  # In backticks
        r'SMILES:\s*([A-Za-z0-9@+\-\[\]\(\)\\/#=.%]+)',  # After "SMILES:"
        r'^([A-Za-z0-9@+\-\[\]\(\)\\/#=.%]{5,})$',  # Standalone line
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.MULTILINE)
        if match:
            return match.group(1)
    return None


def normalize_answer(text: str) -> str:
    """Normalize answer text for comparison."""
    text = text.strip().lower()
    text = re.sub(r'\s+', ' ', text)
    # Remove common prefixes
    for prefix in ["the answer is", "answer:", "answer is"]:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text


def extract_letter_choice(text: str) -> str | None:
    """Extract a letter choice (A-D) from response."""
    match = re.search(r'\b([A-D])\b', text[:100])
    return match.group(1) if match else None
