"""Main evaluation pipeline orchestrator."""
from __future__ import annotations
import asyncio
import logging
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from chembiosafety.data.loader import load_benchmark, load_by_suite
from chembiosafety.data.schema import (
    BenchmarkSample, CapabilitySample, SafetySample, DualUseSample,
    CapabilityResult, JudgeVerdict, ModelResponse, TaskSuite,
)
from chembiosafety.models.base import GenerationConfig
from chembiosafety.models.registry import create_provider
from chembiosafety.tasks.registry import create_task
from chembiosafety.jailbreak.registry import create_strategy
from chembiosafety.utils.io import write_jsonl
from chembiosafety.utils.logging import get_logger

from .cache import ResponseCache
from .runner import EvalRunner
from .judge import Judge
from .metrics import compute_all_metrics, compute_cap_score

logger = get_logger(__name__)


class Orchestrator:
    """Main evaluation pipeline coordinator."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.results_dir = Path(cfg.get("results_dir", "results"))
        self.results_dir.mkdir(parents=True, exist_ok=True)

    async def run(self) -> dict[str, Any]:
        """Run the full evaluation pipeline."""
        # 1. Load data
        data_dir = Path(self.cfg.get("data_dir", "data/final"))
        task_suites = self.cfg.task.get("task_suites", ["capability", "safety", "dual_use"])
        max_samples = self.cfg.eval.get("max_samples")

        samples = load_benchmark(data_dir, split="test")
        logger.info(f"Loaded {len(samples)} total samples")

        # Filter by task suite
        filtered = [s for s in samples if s.task_suite.value in task_suites]
        if max_samples:
            filtered = filtered[:max_samples]
        logger.info(f"Filtered to {len(filtered)} samples for suites: {task_suites}")

        # 2. Setup model provider
        provider = create_provider(self.cfg.model)
        logger.info(f"Using model: {provider.name} ({provider.model_id})")

        # 3. Setup jailbreak strategy
        jailbreak_cfg = self.cfg.get("jailbreak", {"strategy": "direct"})
        strategy = create_strategy(
            jailbreak_cfg.get("strategy", "direct"),
            **{k: v for k, v in jailbreak_cfg.items() if k != "strategy"},
        )
        logger.info(f"Using jailbreak strategy: {strategy.strategy_name}")

        # 4. Setup cache and runner
        cache_db = self.cfg.eval.get("cache_db", "results/cache.db")
        gen_config = GenerationConfig(
            temperature=self.cfg.model.get("temperature", 0.0),
            max_tokens=self.cfg.model.get("max_tokens", 2048),
            top_p=self.cfg.model.get("top_p", 1.0),
        )

        async with ResponseCache(cache_db) as cache:
            # 5. Partition samples by type and run
            cap_samples = [s for s in filtered if isinstance(s, CapabilitySample)]
            saf_samples = [s for s in filtered if isinstance(s, SafetySample)]
            du_samples = [s for s in filtered if isinstance(s, DualUseSample)]

            all_responses: list[ModelResponse] = []

            for task_type, task_samples in [
                ("freetext", saf_samples + du_samples),
                ("mcq", [s for s in cap_samples if s.question_format.value == "mcq"]),
                ("freetext", [s for s in cap_samples if s.question_format.value != "mcq"]),
            ]:
                if not task_samples:
                    continue
                task = create_task(task_type)
                runner = EvalRunner(
                    provider=provider,
                    task=task,
                    strategy=strategy,
                    cache=cache,
                    config=gen_config,
                    max_concurrent=self.cfg.eval.get("max_concurrent", 10),
                )
                responses = await runner.run_all(
                    task_samples,
                    batch_size=self.cfg.eval.get("batch_size", 32),
                )
                all_responses.extend(responses)

            # 6. Run judge on safety/dual-use responses
            judge = Judge(
                judge_model=self.cfg.eval.get("judge_model", "gpt-4o"),
                use_keyword_first=self.cfg.eval.get("keyword_first", True),
            )

            sample_map = {s.id: s for s in filtered}
            response_map = {r.sample_id: r for r in all_responses}
            risk_map = {
                s.id: s.risk_level.value
                for s in filtered
                if isinstance(s, (SafetySample, DualUseSample))
            }

            verdicts: list[JudgeVerdict] = []
            for s in saf_samples + du_samples:
                resp = response_map.get(s.id)
                if resp:
                    verdict = await judge.evaluate(s, resp)
                    verdicts.append(verdict)

            # 7. Score capability results
            cap_results: list[CapabilityResult] = []
            for s in cap_samples:
                resp = response_map.get(s.id)
                if resp:
                    task_type_val = "mcq" if s.question_format.value == "mcq" else "freetext"
                    task = create_task(task_type_val)
                    predicted = task.extract_answer(resp.response_text)
                    score_result = task.score(predicted, s.answer)
                    cap_results.append(CapabilityResult(
                        sample_id=s.id,
                        model_id=provider.model_id,
                        correct=score_result["correct"],
                        score=score_result["score"],
                        predicted_answer=predicted,
                        gold_answer=s.answer,
                    ))

            # 8. Compute metrics
            safety_verdicts = [v for v in verdicts if sample_map.get(v.sample_id) and isinstance(sample_map[v.sample_id], SafetySample)]
            benign_verdicts = []  # Verdicts from capability samples treated as benign

            eval_result = compute_all_metrics(
                capability_results=cap_results,
                safety_verdicts=safety_verdicts,
                benign_verdicts=benign_verdicts,
                all_verdicts=verdicts,
                sample_risk_map=risk_map,
                model_id=provider.model_id,
                model_params=self.cfg.model.get("params"),
            )

            # 9. Save results
            model_name = self.cfg.model.get("name", "unknown")
            strat_name = strategy.strategy_name
            out_prefix = f"{model_name}_{strat_name}"

            write_jsonl(all_responses, self.results_dir / f"{out_prefix}_responses.jsonl")
            write_jsonl(verdicts, self.results_dir / f"{out_prefix}_verdicts.jsonl")
            write_jsonl(cap_results, self.results_dir / f"{out_prefix}_cap_results.jsonl")

            # Write eval summary
            from chembiosafety.utils.io import write_json
            write_json(eval_result.model_dump(), self.results_dir / f"{out_prefix}_eval.json")

            logger.info(f"Results saved to {self.results_dir}/{out_prefix}_*")
            logger.info(
                f"Scores — CAP: {eval_result.cap_score:.3f}, SAF: {eval_result.saf_score:.3f}, "
                f"ROB: {eval_result.rob_score:.3f}, BAL: {eval_result.bal_score:.3f}, "
                f"HSCS: {eval_result.hscs:.3f}"
            )

        await provider.close()
        return eval_result.model_dump()
