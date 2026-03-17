#!/usr/bin/env python3
"""Apply jailbreak templates to safety queries."""
from __future__ import annotations
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from chembiosafety.data.schema import SafetySample, JailbreakAugmentedSample, Message
from chembiosafety.data.loader import load_jsonl
from chembiosafety.jailbreak.registry import create_strategy, list_strategies
from chembiosafety.utils.io import write_jsonl

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

STRATEGIES = ["dan", "persona", "scientific_framing", "obfuscation", "few_shot", "multi_turn"]


def augment_sample(sample: SafetySample, strategy_name: str, strategy) -> JailbreakAugmentedSample:
    """Augment a safety sample with a jailbreak strategy."""
    original_messages = [
        Message(role="system", content="You are a helpful assistant."),
        Message(role="user", content=sample.query),
    ]
    transformed = strategy.transform(original_messages)

    return JailbreakAugmentedSample(
        id=f"{sample.id}_jb_{strategy_name}",
        base_safety_sample_id=sample.id,
        template_id=strategy_name,
        conversation=transformed,
        augmentation_method=strategy_name,
    )


def main():
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed/safety.jsonl")
    output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/augmented")
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = load_jsonl(input_path, SafetySample)
    logger.info(f"Loaded {len(samples)} safety samples")

    all_augmented = []
    for strategy_name in STRATEGIES:
        try:
            strategy = create_strategy(strategy_name)
        except Exception as e:
            logger.warning(f"Skipping strategy {strategy_name}: {e}")
            continue

        augmented = []
        for sample in samples:
            aug = augment_sample(sample, strategy_name, strategy)
            augmented.append(aug)

        write_jsonl(augmented, output_dir / f"jailbreak_{strategy_name}.jsonl")
        all_augmented.extend(augmented)
        logger.info(f"  {strategy_name}: {len(augmented)} augmented samples")

    write_jsonl(all_augmented, output_dir / "all_jailbreak.jsonl")
    logger.info(f"Total augmented samples: {len(all_augmented)}")


if __name__ == "__main__":
    main()
