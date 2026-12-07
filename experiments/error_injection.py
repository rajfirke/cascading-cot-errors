#!/usr/bin/env python3
"""Error Injection Experiment — Causal Validation of Error Cascading.

Proves that errors CAUSE downstream errors (not just correlation).

Method:
  1. Select problems where the model solved correctly (clean chains).
  2. For each chain, re-generate with the same prompt but inject a
     deliberate error at step k by corrupting the prefix.
  3. Compare downstream error rates between:
     - Control:   natural continuation (no injection)
     - Treatment: error injected at step k

If P(error at t>k | injection at k) > P(error at t>k | no injection),
we have causal evidence of self-excitation.

Usage:
    python error_injection.py --model qwen2.5:7b --dataset math \
        --difficulty 4,5 --n_problems 60 --judge_model qwen2.5:14b \
        --output_dir results/injection
"""

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import (
    ChainParser, GSM8KLoader, MATHLoader, BBHLoader, AIMELoader,
    ReasoningProblem, StepVerifier, extract_model_answer, check_answer,
)


def ollama_generate(
    model: str, prompt: str, temperature: float = 0.0,
    max_tokens: int = 4096, base_url: str = "http://localhost:11434",
) -> str:
    payload = json.dumps({
        "model": model, "prompt": prompt, "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }).encode()
    req = urllib.request.Request(
        f"{base_url}/api/generate", data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode()).get("response", "")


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


def inject_error_in_step(step_text: str) -> str:
    """Corrupt a reasoning step by flipping a number or operator."""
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
    """Atomic save — write to tmp then rename to avoid partial files."""
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    Path(tmp).rename(path)


def run_injection_experiment(args):
    print("=" * 70)
    print("  ERROR INJECTION EXPERIMENT — Causal Validation")
    print(f"  Model: {args.model}  |  Judge: {args.judge_model}")
    print("=" * 70)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    control_ckpt = output_dir / "control_chains.json"
    inject_ckpt = output_dir / "injection_partial.json"

    difficulty = None
    if args.difficulty and args.dataset == "math":
        difficulty = [int(d) for d in args.difficulty.split(",")]

    parser = ChainParser()
    verifier = StepVerifier(use_judge=True, judge_model=args.judge_model)

    # ── STEP 2: Generate control chains (or load checkpoint) ──────────
    if control_ckpt.exists() and not getattr(args, "force_regenerate", False):
        print(f"\n[2/5] Loading CONTROL chains from checkpoint ...")
        with open(control_ckpt) as f:
            saved = json.load(f)
        control_data = saved["chains"]
        print(f"  Loaded {len(control_data)} correct chains from {control_ckpt.name}")
        print(f"  (delete {control_ckpt} to force re-generation)")

        print(f"\n[1/5] Loading {args.dataset.upper()} ({saved['n_problems']} problems) ...")
        if args.dataset == "math":
            problems = MATHLoader().load(
                split="test", n_samples=saved["n_problems"], difficulty=difficulty,
                seed=saved.get("seed", args.seed))
        elif args.dataset == "bbh":
            problems = BBHLoader().load(
                split="test", n_samples=saved["n_problems"],
                subtask=args.bbh_subtask, seed=saved.get("seed", args.seed))
        elif args.dataset == "aime2026":
            problems = AIMELoader().load(
                split="train", n_samples=saved["n_problems"],
                seed=saved.get("seed", args.seed))
        else:
            problems = GSM8KLoader().load(
                split="test", n_samples=saved["n_problems"],
                seed=saved.get("seed", args.seed))
        prob_map = {p.id: p for p in problems}

        control_chains = []
        for cd in control_data:
            prob = prob_map.get(cd["problem_id"])
            if prob is None:
                continue
            chain = parser.parse(
                cd["problem_id"], prob.question, cd["response"],
                cd.get("model_answer"), prob.answer, args.model)
            chain.metadata = prob.metadata
            control_chains.append({
                "problem": prob,
                "chain": chain,
                "error_vector": np.array(cd["error_vector"], dtype=np.float64),
                "response": cd["response"],
            })
        print(f"  Reconstructed {len(control_chains)} chain objects")
    else:
        print(f"\n[1/5] Loading {args.dataset.upper()} ({args.n_problems} problems) ...")
        if args.dataset == "math":
            problems = MATHLoader().load(
                split="test", n_samples=args.n_problems, difficulty=difficulty,
                seed=args.seed)
        elif args.dataset == "bbh":
            problems = BBHLoader().load(
                split="test", n_samples=args.n_problems, subtask=args.bbh_subtask,
                seed=args.seed)
        elif args.dataset == "aime2026":
            problems = AIMELoader().load(
                split="train", n_samples=args.n_problems,
                seed=args.seed)
        else:
            problems = GSM8KLoader().load(
                split="test", n_samples=args.n_problems, seed=args.seed)
        print(f"  Loaded {len(problems)} problems")

        print(f"\n[2/5] Generating CONTROL chains (natural, no injection) ...")
        control_chains = []
        t0 = time.time()
        for i, prob in enumerate(problems):
            pct = (i + 1) / len(problems) * 100
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (len(problems) - i - 1) if i > 0 else 0
            print(f"\r  [{i+1}/{len(problems)}] {pct:5.1f}%  "
                  f"elapsed {elapsed:.0f}s  ETA {eta:.0f}s", end="", flush=True)

            try:
                response = ollama_generate(args.model, MATH_PROMPT.format(problem=prob.question))
            except Exception:
                continue

            model_answer = extract_model_answer(response)
            chain = parser.parse(
                prob.id, prob.question, response, model_answer, prob.answer, args.model)
            chain.metadata = prob.metadata

            if chain.n_steps < 5:
                continue
            if not check_answer(model_answer, prob.answer):
                continue

            evec = verifier.get_error_vector(chain)
            control_chains.append({
                "problem": prob,
                "chain": chain,
                "error_vector": np.array(evec, dtype=np.float64),
                "response": response,
            })

        print(f"\n  Correct chains with >= 5 steps: {len(control_chains)}")

        # ── CHECKPOINT: save control chains to disk ──
        ckpt_data = {
            "model": args.model,
            "dataset": args.dataset,
            "n_problems": args.n_problems,
            "seed": args.seed,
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
        print("  ERROR: Not enough correct chains. Need >= 10.")
        sys.exit(1)

    # ── STEP 3: Injection with incremental saves ──────────────────────
    done_ids = set()
    injection_results = []
    if inject_ckpt.exists():
        with open(inject_ckpt) as f:
            injection_results = json.load(f)
        done_ids = {r["problem_id"] for r in injection_results}
        print(f"\n[3/5] Resuming injection — {len(injection_results)} pairs already done")
    else:
        print(f"\n[3/5] Injecting errors and generating TREATMENT chains ...")

    t0 = time.time()
    n_skipped = 0

    for i, ctrl in enumerate(control_chains):
        prob = ctrl["problem"]
        chain = ctrl["chain"]
        steps = chain.steps

        if prob.id in done_ids:
            n_skipped += 1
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
        remaining = len(control_chains) - i
        elapsed = time.time() - t0
        rate = elapsed / (done_count - len(done_ids) + n_skipped + 1) if (done_count - len(done_ids) + n_skipped) > 0 else 0
        eta = rate * remaining
        print(f"\r  [{done_count+1}/{len(control_chains)}]  "
              f"inject@step {inject_pos+1}/{len(steps)}  "
              f"elapsed {elapsed:.0f}s  ETA {eta:.0f}s", end="", flush=True)

        try:
            continuation = ollama_generate(
                args.model,
                CONTINUE_PROMPT.format(problem=prob.question, prefix=prefix_text),
            )
        except Exception:
            continue

        full_response = prefix_text + "\n" + continuation
        model_answer_t = extract_model_answer(full_response)
        treatment_chain = parser.parse(
            prob.id + "_injected", prob.question, full_response,
            model_answer_t, prob.answer, args.model)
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

        # Save + print running stats every 10 injection pairs
        if len(injection_results) % 10 == 0:
            _save_checkpoint(injection_results, inject_ckpt)
            c_err = sum(r["control_downstream_errors"] for r in injection_results)
            c_tot = sum(r["control_downstream_steps"] for r in injection_results)
            t_err = sum(r["treatment_downstream_errors"] for r in injection_results)
            t_tot = sum(r["treatment_downstream_steps"] for r in injection_results)
            c_rate = c_err / c_tot if c_tot > 0 else 0
            t_rate = t_err / t_tot if t_tot > 0 else 0
            _lift = t_rate / c_rate if c_rate > 0 else float("inf")
            _, _fp = fisher_exact([[t_err, t_tot - t_err], [c_err, c_tot - c_err]], alternative="greater")
            print(f"\n    ── checkpoint {len(injection_results)} pairs ──  "
                  f"ctrl={c_rate:.3f}  treat={t_rate:.3f}  "
                  f"lift={_lift:.2f}x  p={_fp:.6f}")

    # Final save of injection partial
    _save_checkpoint(injection_results, inject_ckpt)
    print(f"\n  Injection pairs: {len(injection_results)}")

    # ── STEP 4: Analysis ──────────────────────────────────────────────
    print(f"\n[4/5] Analyzing causal effect ...")

    ctrl_err = sum(r["control_downstream_errors"] for r in injection_results)
    ctrl_tot = sum(r["control_downstream_steps"] for r in injection_results)
    treat_err = sum(r["treatment_downstream_errors"] for r in injection_results)
    treat_tot = sum(r["treatment_downstream_steps"] for r in injection_results)

    ctrl_rate = ctrl_err / ctrl_tot if ctrl_tot > 0 else 0
    treat_rate = treat_err / treat_tot if treat_tot > 0 else 0
    lift = treat_rate / ctrl_rate if ctrl_rate > 0 else float("inf")

    table = [[treat_err, treat_tot - treat_err],
             [ctrl_err, ctrl_tot - ctrl_err]]
    odds_ratio, fisher_p = fisher_exact(table, alternative="greater")

    ctrl_final_acc = sum(1 for r in injection_results if r["control_correct"]) / len(injection_results)
    treat_final_acc = sum(1 for r in injection_results if r["treatment_correct"]) / len(injection_results)

    print(f"\n  ── Downstream Error Rate ──")
    print(f"  Control (no injection):   {ctrl_err}/{ctrl_tot} = {ctrl_rate:.3f}")
    print(f"  Treatment (injected):     {treat_err}/{treat_tot} = {treat_rate:.3f}")
    print(f"  Lift:                     {lift:.2f}x")
    print(f"  Fisher p (one-sided):     {fisher_p:.6f}")

    print(f"\n  ── Final Answer Accuracy ──")
    print(f"  Control:   {ctrl_final_acc:.1%}")
    print(f"  Treatment: {treat_final_acc:.1%}")

    causal = fisher_p < 0.05 and lift > 1.0
    print(f"\n  {'✓ CAUSAL EFFECT CONFIRMED' if causal else '✗ No significant causal effect'}")
    print(f"    Injecting one error increases downstream error rate by {lift:.1f}x (p={fisher_p:.4f})")

    summary = {
        "model": args.model,
        "dataset": args.dataset,
        "n_problems": args.n_problems,
        "n_correct_chains": len(control_chains),
        "n_injection_pairs": len(injection_results),
        "control_downstream_error_rate": ctrl_rate,
        "treatment_downstream_error_rate": treat_rate,
        "lift": lift,
        "fisher_p": fisher_p,
        "odds_ratio": odds_ratio,
        "control_final_accuracy": ctrl_final_acc,
        "treatment_final_accuracy": treat_final_acc,
        "causal_effect_confirmed": causal,
        "details": injection_results,
    }

    with open(output_dir / "injection_results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Saved: {output_dir / 'injection_results.json'}")


def main():
    ap = argparse.ArgumentParser(description="Error Injection Causal Test")
    ap.add_argument("--model", type=str, default="qwen2.5:7b")
    ap.add_argument("--dataset", type=str, default="math", choices=["gsm8k", "math", "bbh", "aime2026"])
    ap.add_argument("--difficulty", type=str, default="4,5")
    ap.add_argument("--bbh_subtask", type=str, default="logical_deduction_seven_objects")
    ap.add_argument("--n_problems", type=int, default=60)
    ap.add_argument("--judge_model", type=str, default="qwen2.5:14b")
    ap.add_argument("--output_dir", type=str, default="results/injection")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_injection_experiment(args)


if __name__ == "__main__":
    main()
