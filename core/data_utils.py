"""Dataset loaders for GSM8K, MATH, and BBH."""

import re
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ReasoningProblem:
    id: str
    question: str
    answer: str
    dataset: str
    metadata: dict = field(default_factory=dict)


class GSM8KLoader:
    def load(
        self,
        split: str = "test",
        n_samples: Optional[int] = None,
        seed: int = 42,
        **kwargs,
    ) -> List[ReasoningProblem]:
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split=split)
        if n_samples and n_samples < len(ds):
            ds = ds.shuffle(seed=seed).select(range(n_samples))

        problems = []
        for i, ex in enumerate(ds):
            raw_answer = ex["answer"]
            final = raw_answer.split("####")[-1].strip() if "####" in raw_answer else raw_answer
            problems.append(
                ReasoningProblem(
                    id=f"gsm8k_{split}_{i}",
                    question=ex["question"],
                    answer=final,
                    dataset="gsm8k",
                    metadata={"full_solution": raw_answer},
                )
            )
        return problems


_MATH_CONFIGS = [
    "algebra", "counting_and_probability", "geometry",
    "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
]


def _extract_boxed(text: str) -> Optional[str]:
    matches = re.findall(
        r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text
    )
    return matches[-1].strip() if matches else None


class MATHLoader:
    def load(
        self,
        split: str = "test",
        n_samples: Optional[int] = None,
        difficulty: Optional[List[int]] = None,
        seed: int = 42,
        **kwargs,
    ) -> List[ReasoningProblem]:
        from datasets import concatenate_datasets, load_dataset

        all_splits = []
        for cfg in _MATH_CONFIGS:
            try:
                ds = load_dataset("EleutherAI/hendrycks_math", cfg, split=split)
                all_splits.append(ds)
            except Exception as e:
                print(f"  Warning: failed to load {cfg}: {e}")

        if not all_splits:
            raise RuntimeError(
                "Could not load MATH from EleutherAI/hendrycks_math. "
                "Check network or HuggingFace access."
            )

        combined = concatenate_datasets(all_splits)
        print(f"  Loaded MATH: {len(combined)} problems from {len(all_splits)} subjects")

        if difficulty:
            level_strs = [f"Level {d}" for d in difficulty]
            combined = combined.filter(
                lambda x: x.get("level", "") in level_strs
            )
            print(f"  Filtered to levels {difficulty}: {len(combined)} problems")

        if n_samples and n_samples < len(combined):
            combined = combined.shuffle(seed=seed).select(range(n_samples))

        problems = []
        for i, ex in enumerate(combined):
            solution = ex.get("solution", "")
            answer = _extract_boxed(solution) or solution.split("=")[-1].strip()

            problems.append(
                ReasoningProblem(
                    id=f"math_{split}_{i}",
                    question=ex["problem"],
                    answer=answer,
                    dataset="math",
                    metadata={
                        "level": ex.get("level", ""),
                        "type": ex.get("type", ""),
                        "subject": ex.get("type", ""),
                        "full_solution": solution,
                    },
                )
            )
        return problems


class AIMELoader:
    """Load AIME 2026 competition problems from MathArena/aime_2026."""

    def load(
        self,
        split: str = "train",
        n_samples: Optional[int] = None,
        seed: int = 42,
        **kwargs,
    ) -> List[ReasoningProblem]:
        from datasets import load_dataset

        ds = load_dataset("MathArena/aime_2026", split=split)
        print(f"  Loaded AIME 2026: {len(ds)} problems")

        if n_samples and n_samples < len(ds):
            ds = ds.shuffle(seed=seed).select(range(n_samples))

        problems = []
        for ex in ds:
            problems.append(
                ReasoningProblem(
                    id=f"aime2026_{ex['problem_idx']}",
                    question=ex["problem"],
                    answer=str(ex["answer"]),
                    dataset="aime2026",
                    metadata={
                        "problem_idx": ex["problem_idx"],
                        "competition": "AIME 2026",
                        "source": "MathArena/aime_2026",
                    },
                )
            )
        return problems


_BBH_SUBTASKS = [
    "logical_deduction_seven_objects",
    "tracking_shuffled_objects_seven_objects",
    "navigate",
    "web_of_lies",
    "date_understanding",
]


class BBHLoader:
    def load(
        self,
        split: str = "test",
        n_samples: Optional[int] = None,
        subtask: str = "logical_deduction_seven_objects",
        seed: int = 42,
        **kwargs,
    ) -> List[ReasoningProblem]:
        from datasets import load_dataset

        ds = load_dataset("lukaemon/bbh", subtask, split=split)
        print(f"  Loaded BBH/{subtask}: {len(ds)} problems")

        if n_samples and n_samples < len(ds):
            ds = ds.shuffle(seed=seed).select(range(n_samples))

        problems = []
        for i, ex in enumerate(ds):
            answer = ex["target"].strip()
            problems.append(
                ReasoningProblem(
                    id=f"bbh_{subtask}_{i}",
                    question=ex["input"],
                    answer=answer,
                    dataset="bbh",
                    metadata={
                        "subtask": subtask,
                        "level": subtask,
                        "subject": subtask,
                    },
                )
            )
        return problems
