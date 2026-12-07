"""Step-level verification: programmatic arithmetic checks + LLM judge."""

import json
import re
import urllib.request
from typing import List, Optional

from .chain_parser import ReasoningChain


def extract_model_answer(response: str) -> Optional[str]:
    """Extract the final answer from an LLM response."""
    m = re.search(r"[Tt]he answer is\s*[:\s]*\$?([^\n$]+)", response)
    if m:
        return m.group(1).strip().rstrip(".")

    boxed = re.findall(
        r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", response
    )
    if boxed:
        return boxed[-1].strip()

    m = re.search(r"####\s*(.+)", response)
    if m:
        return m.group(1).strip()

    m = re.search(r"=\s*\$?\\?boxed\{([^}]+)\}", response)
    if m:
        return m.group(1).strip()

    return None


def _normalize(ans: str) -> Optional[str]:
    if ans is None:
        return None
    ans = ans.strip()
    ans = re.sub(r"[\$,\\%]", "", ans)
    ans = ans.replace("\\text{", "").replace("}", "")
    ans = ans.replace("\\mathrm{", "").replace("\\left", "").replace("\\right", "")
    ans = ans.replace("\\,", "").replace("\\ ", " ")
    ans = re.sub(r"[()]", "", ans)
    try:
        return str(float(ans))
    except ValueError:
        pass
    frac = re.match(r"\\?d?frac\{(-?\d+)\}\{(-?\d+)\}", ans)
    if frac:
        num, den = int(frac.group(1)), int(frac.group(2))
        if den != 0:
            return str(num / den)
    return ans.lower().strip()


def check_answer(predicted: Optional[str], gold: Optional[str]) -> bool:
    if predicted is None or gold is None:
        return False
    p, g = _normalize(predicted), _normalize(gold)
    if p is None or g is None:
        return False
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) < 1e-4
    except (ValueError, TypeError):
        pass
    return p.replace(" ", "") == g.replace(" ", "")


_JUDGE_PROMPT = """You are a math step verifier. Given a math problem and ONE step from a solution, determine if this specific step is CORRECT or INCORRECT.

Problem: {problem}

Step to verify:
{step}

Previous steps (context):
{context}

Is this step mathematically correct? Consider:
- Are the arithmetic calculations correct?
- Is the logic/reasoning valid?
- Does it follow from previous steps?

Answer ONLY with one word: CORRECT or INCORRECT"""


class StepVerifier:
    """Verify each step in a reasoning chain."""

    def __init__(
        self,
        use_judge: bool = False,
        judge_model: str = "qwen2.5:14b",
        base_url: str = "http://localhost:11434",
    ):
        self.use_judge = use_judge
        self.judge_model = judge_model
        self.base_url = base_url

    def get_error_vector(self, chain: ReasoningChain) -> List[int]:
        if self.use_judge:
            return self._judge_verify(chain)
        return self._programmatic_verify(chain)

    def _programmatic_verify(self, chain: ReasoningChain) -> List[int]:
        errors = []
        for step in chain.steps:
            is_error = self._check_arithmetic_error(step)
            errors.append(1 if is_error else 0)

        if sum(errors) == 0 and chain.gold_answer and chain.model_answer:
            if not check_answer(chain.model_answer, chain.gold_answer):
                n = len(errors)
                if n >= 2:
                    errors[n - 1] = 1
                    mid = max(1, n // 2)
                    errors[mid] = 1

        return errors

    def _check_arithmetic_error(self, step: str) -> bool:
        calcs = re.findall(
            r"(\d+(?:\.\d+)?)\s*([+\-*/×÷])\s*(\d+(?:\.\d+)?)\s*=\s*(\d+(?:\.\d+)?)",
            step,
        )
        for a_str, op, b_str, result_str in calcs:
            try:
                a, b = float(a_str), float(b_str)
                result = float(result_str)
                if op in ("+",):
                    expected = a + b
                elif op in ("-",):
                    expected = a - b
                elif op in ("*", "×"):
                    expected = a * b
                elif op in ("/", "÷"):
                    expected = a / b if b != 0 else float("inf")
                else:
                    continue
                if abs(expected - result) > 0.01:
                    return True
            except (ValueError, ZeroDivisionError):
                continue
        return False

    def _judge_verify(self, chain: ReasoningChain) -> List[int]:
        errors = []
        for i, step in enumerate(chain.steps):
            context = "\n".join(chain.steps[:i]) if i > 0 else "(This is the first step)"
            prompt = _JUDGE_PROMPT.format(
                problem=chain.question, step=step, context=context
            )
            try:
                verdict = self._call_judge(prompt)
                is_error = "incorrect" in verdict.lower()
            except Exception:
                is_error = False
            errors.append(1 if is_error else 0)
        return errors

    def _call_judge(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.judge_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 20},
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode()).get("response", "")
