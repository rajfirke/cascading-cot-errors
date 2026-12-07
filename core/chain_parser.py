"""Parse LLM reasoning responses into step-level chains."""

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ReasoningChain:
    problem_id: str
    question: str
    response: str
    model_answer: Optional[str]
    gold_answer: Optional[str]
    model_name: str
    steps: List[str] = field(default_factory=list)
    n_steps: int = 0
    metadata: dict = field(default_factory=dict)


_STEP_PATTERNS = [
    re.compile(r"(?:^|\n)\s*(?:Step\s+)?(\d+)[.):\s]", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*\*\*(?:Step\s+)?(\d+)", re.IGNORECASE),
]


class ChainParser:
    """Split an LLM response into numbered reasoning steps."""

    @staticmethod
    def _strip_think_tags(text: str) -> str:
        """Remove <think>...</think> blocks entirely (DeepSeek-R1 internal reasoning).

        If the model also produces solution steps outside the think block,
        we keep only those.  If nothing remains outside think blocks,
        fall back to keeping the think content so the chain isn't empty.
        """
        stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        if stripped:
            return stripped
        return re.sub(r"</?think>", "", text).strip()

    def parse(
        self,
        problem_id: str,
        question: str,
        response: str,
        model_answer: Optional[str] = None,
        gold_answer: Optional[str] = None,
        model_name: str = "",
    ) -> ReasoningChain:
        clean_response = self._strip_think_tags(response)
        steps = self._split_steps(clean_response)
        return ReasoningChain(
            problem_id=problem_id,
            question=question,
            response=response,
            model_answer=model_answer,
            gold_answer=gold_answer,
            model_name=model_name,
            steps=steps,
            n_steps=len(steps),
        )

    def _split_steps(self, text: str) -> List[str]:
        positions = []
        for pat in _STEP_PATTERNS:
            for m in pat.finditer(text):
                positions.append(m.start())

        if len(positions) >= 3:
            positions = sorted(set(positions))
            steps = []
            for i, pos in enumerate(positions):
                end = positions[i + 1] if i + 1 < len(positions) else len(text)
                chunk = text[pos:end].strip()
                if chunk:
                    steps.append(chunk)
            return steps

        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if len(lines) >= 3:
            return lines

        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s for s in sentences if len(s) > 10]
