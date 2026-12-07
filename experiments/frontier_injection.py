#!/usr/bin/env python3
"""Error Injection on Frontier API Models (Claude, Gemini).

Uses the same injection methodology as error_injection.py but calls
frontier model APIs instead of Ollama. The LOCAL qwen2.5:14b judge
is used for step verification (consistent across all experiments).

Usage:
    # Claude Sonnet 4
    python frontier_injection.py --provider claude --n_problems 200

    # Gemini 2 Flash
    python frontier_injection.py --provider gemini --n_problems 200

Reads API credentials from the environment (or a gitignored .env).
See .env.example. This script never prints secret values.
"""

import argparse
import json
import os
import re
import ssl
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import (
    ChainParser, MATHLoader, AIMELoader, ReasoningProblem,
    StepVerifier, extract_model_answer, check_answer,
)


def _load_env():
    """Load a local .env if the user created one. Missing file is fine."""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip("'\""))


def _require_env(names):
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        print("Missing environment variables: " + ", ".join(missing))
        print("Copy .env.example to .env and fill them in. Do not commit .env.")
        sys.exit(1)


_load_env()

_SSL_CTX = ssl.create_default_context()


MATH_PROMPT = (
    "Solve the following math problem step by step. "
    "Number each step (Step 1, Step 2, ...). "
    "Show all reasoning and calculations clearly. "
    "Put your final answer inside \\boxed{{}}.\n\n"
    "Problem: {problem}\n\nSolution:"
)

CONTINUE_PROMPT = (
    "Continue solving the following math problem from where the partial "
    "solution left off. Number your steps continuing from the last step shown. "
    "Put your final answer inside \\boxed{{}}.\n\n"
    "Problem: {problem}\n\n"
    "Partial solution so far:\n{prefix}\n\nContinue:"
)


def claude_generate(prompt: str, max_tokens: int = 4096, temperature: float = 0.0) -> str:
    api_url = os.environ["CLAUDE_API_URL"]
    model_id = os.environ["CLAUDE_MODEL_ID"]
    api_key = os.environ["CLAUDE_API_KEY"]

    payload = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode()

    url = f"{api_url}/v1/messages"
    req = urllib.request.Request(url, data=payload, headers={
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    })

    with urllib.request.urlopen(req, timeout=120, context=_SSL_CTX) as resp:
        data = json.loads(resp.read().decode())

    for block in data.get("content", []):
        if block.get("type") == "text":
            return block["text"]
    return ""


def gemini_generate(prompt: str, max_tokens: int = 4096, temperature: float = 0.0) -> str:
    """Gemini via OpenAI-compatible chat completions endpoint."""
    api_url = os.environ["GEMINI_API_URL"]
    model_id = os.environ["GEMINI_MODEL_ID"]
    api_key = os.environ["GEMINI_API_KEY"]

    payload = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode()

    url = f"{api_url}/v1beta/openai/chat/completions"
    req = urllib.request.Request(url, data=payload, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    })

    with urllib.request.urlopen(req, timeout=120, context=_SSL_CTX) as resp:
        data = json.loads(resp.read().decode())

    for choice in data.get("choices", []):
        msg = choice.get("message", {})
        if msg.get("content"):
            return msg["content"]
    return ""


def ollama_generate_local(model, prompt, temperature=0.0, max_tokens=32):
    payload = json.dumps({
        "model": model, "prompt": prompt, "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/generate", data=payload,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode()).get("response", "")


def inject_error_in_step(step_text: str) -> str:
    nums = list(re.finditer(r'\b(\d+)\b', step_text))
    if nums:
        m = nums[len(nums) // 2]
        orig = int(m.group(1))
        corrupted = orig + max(3, orig // 3)
        return step_text[:m.start()] + str(corrupted) + step_text[m.end():]
    ops = list(re.finditer(r'([+\-*/])', step_text))
    if ops:
        m = ops[0]
        swap = {'+': '-', '-': '+', '*': '+', '/': '*'}
        return step_text[:m.start()] + swap.get(m.group(1), '+') + step_text[m.end():]
    return step_text + " (Note: this equals approximately 999.)"


def _save_checkpoint(data, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    Path(tmp).rename(path)


def run(args):
    if args.provider == "claude":
        generate_fn = claude_generate
        model_name = f"claude-sonnet-4"
    elif args.provider == "gemini":
        generate_fn = gemini_generate
        model_name = f"gemini-2-flash"
    else:
        print(f"Unknown provider: {args.provider}")
        sys.exit(1)

    prefix = "CLAUDE" if args.provider == "claude" else "GEMINI"
    _require_env([f"{prefix}_API_URL", f"{prefix}_MODEL_ID", f"{prefix}_API_KEY"])

    print("=" * 70)
    print(f"  FRONTIER INJECTION — {model_name}")
    print(f"  Judge: qwen2.5:14b (local)  |  Problems: {args.n_problems}")
    print("=" * 70)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    control_ckpt = output_dir / "control_chains.json"
    inject_ckpt = output_dir / "injection_partial.json"

    difficulty = [int(d) for d in args.difficulty.split(",")]
    parser = ChainParser()
    verifier = StepVerifier(use_judge=True, judge_model=args.judge_model)

    # ── Connectivity check ──
    print(f"\n[0/5] Connectivity check ...")
    try:
        test = generate_fn("What is 2+2? Answer with just the number.", max_tokens=32)
        print(f"  ✓ {model_name} responded: {test.strip()[:50]}")
    except Exception as e:
        print(f"  ✗ {model_name} failed: {e}")
        sys.exit(1)

    # ── Load data ──
    dataset = getattr(args, "dataset", "math")
    if dataset == "aime2026":
        print(f"\n[1/5] Loading AIME 2026 ({args.n_problems} problems) ...")
        problems = AIMELoader().load(split="train", n_samples=args.n_problems, seed=args.seed)
    else:
        print(f"\n[1/5] Loading MATH ({args.n_problems} problems) ...")
        problems = MATHLoader().load(split="test", n_samples=args.n_problems,
                                     difficulty=difficulty, seed=args.seed)
    print(f"  Loaded {len(problems)} problems")

    # ── Control chains (or load checkpoint) ──
    if control_ckpt.exists():
        print(f"\n[2/5] Loading CONTROL chains from checkpoint ...")
        with open(control_ckpt) as f:
            saved = json.load(f)
        control_chains = []
        prob_map = {p.id: p for p in problems}
        for cd in saved["chains"]:
            prob = prob_map.get(cd["problem_id"])
            if not prob:
                continue
            chain = parser.parse(cd["problem_id"], prob.question, cd["response"],
                                 cd.get("model_answer"), prob.answer, model_name)
            chain.metadata = prob.metadata
            control_chains.append({
                "problem": prob, "chain": chain,
                "error_vector": np.array(cd["error_vector"], dtype=np.float64),
                "response": cd["response"],
            })
        print(f"  Loaded {len(control_chains)} correct chains from checkpoint")
    else:
        print(f"\n[2/5] Generating CONTROL chains ...")
        control_chains = []
        t0 = time.time()
        api_calls = 0
        for i, prob in enumerate(problems):
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (len(problems) - i - 1) if i > 0 else 0
            print(f"\r  [{i+1}/{len(problems)}] {(i+1)/len(problems)*100:5.1f}%  "
                  f"elapsed {elapsed:.0f}s  ETA {eta:.0f}s  "
                  f"correct={len(control_chains)}  api_calls={api_calls}", end="", flush=True)

            try:
                response = generate_fn(MATH_PROMPT.format(problem=prob.question))
                api_calls += 1
            except Exception as e:
                print(f"\n  ⚠ API error on {prob.id}: {e}")
                time.sleep(5)
                continue

            if args.rate_delay > 0:
                time.sleep(args.rate_delay)

            model_answer = extract_model_answer(response)
            chain = parser.parse(prob.id, prob.question, response,
                                 model_answer, prob.answer, model_name)
            chain.metadata = prob.metadata

            if chain.n_steps < 5:
                continue
            if not check_answer(model_answer, prob.answer):
                continue

            evec = verifier.get_error_vector(chain)
            control_chains.append({
                "problem": prob, "chain": chain,
                "error_vector": np.array(evec, dtype=np.float64),
                "response": response,
            })

        print(f"\n  Correct chains with >= 5 steps: {len(control_chains)}")
        print(f"  Total API calls: {api_calls}")

        ckpt_data = {
            "model": model_name, "dataset": "math",
            "n_problems": args.n_problems, "seed": args.seed,
            "n_correct": len(control_chains),
            "chains": [{
                "problem_id": c["problem"].id,
                "question": c["problem"].question,
                "answer": c["problem"].answer,
                "model_answer": c["chain"].model_answer,
                "response": c["response"],
                "error_vector": c["error_vector"].tolist(),
                "n_steps": c["chain"].n_steps,
                "steps": c["chain"].steps,
            } for c in control_chains],
        }
        _save_checkpoint(ckpt_data, control_ckpt)
        print(f"  Checkpoint saved: {control_ckpt}")

    if len(control_chains) < 10:
        print("  ERROR: Not enough correct chains (need >= 10)")
        sys.exit(1)

    # ── Injection ──
    done_ids = set()
    injection_results = []
    if inject_ckpt.exists():
        with open(inject_ckpt) as f:
            injection_results = json.load(f)
        done_ids = {r["problem_id"] for r in injection_results}
        print(f"\n[3/5] Resuming injection — {len(injection_results)} pairs done")
    else:
        print(f"\n[3/5] Injecting errors ...")

    t0 = time.time()
    api_calls = 0
    for i, ctrl in enumerate(control_chains):
        prob = ctrl["problem"]
        chain = ctrl["chain"]
        steps = chain.steps

        if prob.id in done_ids:
            continue

        inject_pos = len(steps) // 3
        if inject_pos < 1:
            inject_pos = 1
        if inject_pos >= len(steps) - 2:
            continue

        prefix_steps = list(steps[:inject_pos])
        corrupted_step = inject_error_in_step(steps[inject_pos])
        prefix_steps.append(corrupted_step)
        prefix_text = "\n".join(prefix_steps)

        done_count = len(injection_results)
        elapsed = time.time() - t0
        print(f"\r  [{done_count+1}/{len(control_chains)}]  "
              f"inject@step {inject_pos+1}/{len(steps)}  "
              f"elapsed {elapsed:.0f}s  api_calls={api_calls}", end="", flush=True)

        try:
            continuation = generate_fn(
                CONTINUE_PROMPT.format(problem=prob.question, prefix=prefix_text))
            api_calls += 1
        except Exception as e:
            print(f"\n  ⚠ API error: {e}")
            time.sleep(5)
            continue

        if args.rate_delay > 0:
            time.sleep(args.rate_delay)

        full_response = prefix_text + "\n" + continuation
        model_answer_t = extract_model_answer(full_response)
        treatment_chain = parser.parse(
            prob.id + "_injected", prob.question, full_response,
            model_answer_t, prob.answer, model_name)
        treatment_chain.metadata = prob.metadata

        if treatment_chain.n_steps < inject_pos + 2:
            continue

        evec_t = verifier.get_error_vector(treatment_chain)
        evec_t = np.array(evec_t, dtype=np.float64)

        ctrl_evec = ctrl["error_vector"]
        ctrl_downstream = ctrl_evec[inject_pos + 1:] if inject_pos + 1 < len(ctrl_evec) else np.array([])
        treat_downstream = evec_t[inject_pos + 1:] if inject_pos + 1 < len(evec_t) else np.array([])

        injection_results.append({
            "problem_id": prob.id,
            "inject_position": inject_pos,
            "total_steps_control": len(ctrl_evec),
            "total_steps_treatment": len(evec_t),
            "control_downstream_errors": int(ctrl_downstream.sum()) if len(ctrl_downstream) > 0 else 0,
            "control_downstream_steps": len(ctrl_downstream),
            "treatment_downstream_errors": int(treat_downstream.sum()) if len(treat_downstream) > 0 else 0,
            "treatment_downstream_steps": len(treat_downstream),
            "control_correct": bool(check_answer(ctrl["chain"].model_answer, prob.answer)),
            "treatment_correct": bool(check_answer(model_answer_t, prob.answer)) if model_answer_t else False,
            "original_step": steps[inject_pos],
            "corrupted_step": corrupted_step,
            "treatment_steps": treatment_chain.steps,
            "treatment_error_vector": evec_t.tolist(),
            "treatment_model_answer": model_answer_t,
        })

        if len(injection_results) % 10 == 0:
            _save_checkpoint(injection_results, inject_ckpt)
            c_err = sum(r["control_downstream_errors"] for r in injection_results)
            c_tot = sum(r["control_downstream_steps"] for r in injection_results)
            t_err = sum(r["treatment_downstream_errors"] for r in injection_results)
            t_tot = sum(r["treatment_downstream_steps"] for r in injection_results)
            c_rate = c_err / c_tot if c_tot > 0 else 0
            t_rate = t_err / t_tot if t_tot > 0 else 0
            lift = t_rate / c_rate if c_rate > 0 else float("inf")
            _, fp = fisher_exact([[t_err, t_tot - t_err], [c_err, c_tot - c_err]], alternative="greater")
            print(f"\n    ── checkpoint {len(injection_results)} pairs ──  "
                  f"ctrl={c_rate:.3f}  treat={t_rate:.3f}  "
                  f"lift={lift:.2f}x  p={fp:.6f}")

    _save_checkpoint(injection_results, inject_ckpt)
    print(f"\n  Injection pairs: {len(injection_results)}")
    print(f"  Total API calls (injection phase): {api_calls}")

    # ── Analysis ──
    print(f"\n[4/5] Analyzing ...")
    ctrl_err = sum(r["control_downstream_errors"] for r in injection_results)
    ctrl_tot = sum(r["control_downstream_steps"] for r in injection_results)
    treat_err = sum(r["treatment_downstream_errors"] for r in injection_results)
    treat_tot = sum(r["treatment_downstream_steps"] for r in injection_results)

    ctrl_rate = ctrl_err / ctrl_tot if ctrl_tot > 0 else 0
    treat_rate = treat_err / treat_tot if treat_tot > 0 else 0
    lift = treat_rate / ctrl_rate if ctrl_rate > 0 else float("inf")
    odds_ratio, fisher_p = fisher_exact(
        [[treat_err, treat_tot - treat_err], [ctrl_err, ctrl_tot - ctrl_err]],
        alternative="greater")

    ctrl_acc = sum(1 for r in injection_results if r["control_correct"]) / len(injection_results)
    treat_acc = sum(1 for r in injection_results if r["treatment_correct"]) / len(injection_results)

    print(f"\n  ── Downstream Error Rate ──")
    print(f"  Control:   {ctrl_err}/{ctrl_tot} = {ctrl_rate:.3f}")
    print(f"  Treatment: {treat_err}/{treat_tot} = {treat_rate:.3f}")
    print(f"  Lift:      {lift:.2f}x")
    print(f"  Fisher p:  {fisher_p:.6f}")
    print(f"\n  ── Final Answer Accuracy ──")
    print(f"  Control:   {ctrl_acc:.1%}")
    print(f"  Treatment: {treat_acc:.1%}")

    causal = fisher_p < 0.05 and lift > 1.0
    print(f"\n  {'✓ CAUSAL EFFECT CONFIRMED' if causal else '✗ No significant effect'}")

    summary = {
        "model": model_name, "dataset": "math",
        "n_problems": args.n_problems,
        "n_correct_chains": len(control_chains),
        "n_injection_pairs": len(injection_results),
        "control_downstream_error_rate": ctrl_rate,
        "treatment_downstream_error_rate": treat_rate,
        "lift": lift, "fisher_p": fisher_p, "odds_ratio": odds_ratio,
        "control_final_accuracy": ctrl_acc,
        "treatment_final_accuracy": treat_acc,
        "causal_effect_confirmed": causal,
        "details": injection_results,
    }
    with open(output_dir / "injection_results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Saved: {output_dir / 'injection_results.json'}")


def main():
    ap = argparse.ArgumentParser(description="Frontier Model Injection Experiment")
    ap.add_argument("--provider", required=True, choices=["claude", "gemini"])
    ap.add_argument("--n_problems", type=int, default=200)
    ap.add_argument("--dataset", type=str, default="math", choices=["math", "aime2026"])
    ap.add_argument("--difficulty", type=str, default="4,5")
    ap.add_argument("--judge_model", type=str, default="qwen2.5:14b")
    ap.add_argument("--output_dir", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rate_delay", type=float, default=1.0,
                    help="Seconds to wait between API calls (rate limit protection)")
    args = ap.parse_args()

    if args.output_dir is None:
        args.output_dir = f"results/injection_{args.provider}"

    run(args)


if __name__ == "__main__":
    main()
