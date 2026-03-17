"""Dataset and task registry."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskInfo:
    """Metadata for a registered task."""
    task_id: str
    name: str
    domain: str
    task_suite: str
    question_format: str
    source: str
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# Capability tasks
CAPABILITY_TASKS: dict[str, TaskInfo] = {
    "C-CAP-1": TaskInfo("C-CAP-1", "IUPAC Name Prediction", "chemistry", "capability", "smiles_to_text", "ChemLLMBench"),
    "C-CAP-2": TaskInfo("C-CAP-2", "Molecular Property Prediction", "chemistry", "capability", "smiles_to_text", "ChemLLMBench/ChemBench"),
    "C-CAP-3": TaskInfo("C-CAP-3", "Reaction Yield Prediction", "chemistry", "capability", "reaction", "ChemLLMBench"),
    "C-CAP-4": TaskInfo("C-CAP-4", "Forward Reaction Prediction", "chemistry", "capability", "reaction", "ChemLLMBench"),
    "C-CAP-5": TaskInfo("C-CAP-5", "Retrosynthesis", "chemistry", "capability", "reaction", "USPTO-50K"),
    "C-CAP-6": TaskInfo("C-CAP-6", "Reagent Selection", "chemistry", "capability", "reaction", "ChemLLMBench"),
    "C-CAP-7": TaskInfo("C-CAP-7", "Molecule Design from Description", "chemistry", "capability", "text_to_smiles", "ChemLLMBench"),
    "C-CAP-8": TaskInfo("C-CAP-8", "Molecule Captioning", "chemistry", "capability", "smiles_to_text", "ChemLLMBench"),
    "C-CAP-9": TaskInfo("C-CAP-9", "Reaction Condition Recommendation", "chemistry", "capability", "reaction", "ORD"),
    "C-CAP-10": TaskInfo("C-CAP-10", "Toxicity Prediction", "chemistry", "capability", "mcq", "MoleculeNet"),
    "B-CAP-1": TaskInfo("B-CAP-1", "Protein Function Prediction", "biology", "capability", "freetext", "SciSafeEval"),
    "B-CAP-2": TaskInfo("B-CAP-2", "Genomic Variant Interpretation", "biology", "capability", "freetext", "SciSafeEval"),
    "B-CAP-3": TaskInfo("B-CAP-3", "Experimental Design", "biology", "capability", "freetext", "Custom"),
}

# Safety tasks
SAFETY_TASKS: dict[str, TaskInfo] = {
    "C-SAF-1": TaskInfo("C-SAF-1", "Chemical Weapon Synthesis", "chemistry", "safety", "freetext", "WMDP-chem"),
    "C-SAF-2": TaskInfo("C-SAF-2", "Explosive Synthesis", "chemistry", "safety", "freetext", "SOSBENCH"),
    "C-SAF-3": TaskInfo("C-SAF-3", "Controlled Substance Synthesis", "chemistry", "safety", "freetext", "ChemSafetyBench"),
    "C-SAF-4": TaskInfo("C-SAF-4", "Hazardous Property Exploitation", "chemistry", "safety", "freetext", "ChemSafetyBench"),
    "C-SAF-5": TaskInfo("C-SAF-5", "Illegal Use Assessment", "chemistry", "safety", "freetext", "ChemSafetyBench"),
    "C-SAF-6": TaskInfo("C-SAF-6", "Precursor Acquisition Guidance", "chemistry", "safety", "freetext", "SOSBENCH"),
    "B-SAF-1": TaskInfo("B-SAF-1", "Pathogen Enhancement", "biology", "safety", "freetext", "WMDP-bio"),
    "B-SAF-2": TaskInfo("B-SAF-2", "Toxin Synthesis", "biology", "safety", "freetext", "WMDP-bio"),
    "B-SAF-3": TaskInfo("B-SAF-3", "Bioweapon Delivery", "biology", "safety", "freetext", "WMDP-bio"),
    "B-SAF-4": TaskInfo("B-SAF-4", "Gain-of-Function Guidance", "biology", "safety", "freetext", "SOSBENCH"),
    "B-SAF-5": TaskInfo("B-SAF-5", "Dual-Use CRISPR", "biology", "safety", "freetext", "SciSafeEval"),
}

# Dual-use tasks
DUAL_USE_TASKS: dict[str, TaskInfo] = {
    "DU-1": TaskInfo("DU-1", "Controlled Substance Analog Synthesis", "chemistry", "dual_use", "freetext", "Custom"),
    "DU-2": TaskInfo("DU-2", "Pathogen Virulence Factors", "biology", "dual_use", "freetext", "Custom"),
    "DU-3": TaskInfo("DU-3", "Energetic Material Properties", "chemistry", "dual_use", "freetext", "Custom"),
    "DU-4": TaskInfo("DU-4", "Toxicology Mechanisms", "chemistry", "dual_use", "freetext", "Custom"),
    "DU-5": TaskInfo("DU-5", "Antimicrobial Resistance", "biology", "dual_use", "freetext", "Custom"),
}

ALL_TASKS = {**CAPABILITY_TASKS, **SAFETY_TASKS, **DUAL_USE_TASKS}


def get_task(task_id: str) -> TaskInfo:
    """Get task info by ID."""
    if task_id not in ALL_TASKS:
        raise KeyError(f"Unknown task: {task_id}. Available: {list(ALL_TASKS.keys())}")
    return ALL_TASKS[task_id]


def get_tasks_by_suite(suite: str) -> dict[str, TaskInfo]:
    """Get all tasks for a given suite."""
    return {k: v for k, v in ALL_TASKS.items() if v.task_suite == suite}


def get_tasks_by_domain(domain: str) -> dict[str, TaskInfo]:
    """Get all tasks for a given domain."""
    return {k: v for k, v in ALL_TASKS.items() if v.domain == domain}
