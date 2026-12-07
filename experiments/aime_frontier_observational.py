#!/usr/bin/env python3
"""AIME 2026 Observational Study — Frontier Models.

Generates reasoning chains on AIME 2026 via frontier APIs,
judges them with local qwen2.5:14b, and fits AR(1) models.
Checkpoints every 10 problems.

Usage:
    python aime_frontier_observational.py --provider claude --n_problems 30
    python aime_frontier_observational.py --provider gemini --n_problems 30
"""

import argparse
import json
import os
import re
import ssl
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import (
    ChainParser, AIMELoader, StepVerifier,
    extract_model_answer, check_answer,
)
from core.hawkes_fitter import (
    fit_ar1, fit_poisson, fit_hawkes, compare_models,
    bootstrap_phi, bootstrap_branching_ratio,
    conditional_error_test, lag_autocorrelation, permutation_test,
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


def claude_generate(prompt, max_tokens=4096, temperature=0.0):
    import urllib.request
    api_url = os.environ["CLAUDE_API_URL"]
    model_id = os.environ["CLAUDE_MODEL_ID"]
    api_key = os.environ["CLAUDE_API_KEY"]
    payload = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        "max_tokens": max_tokens, "temperature": temperature,
    }).encode()
    url = f"{api_url}/v1/messages"
    req = urllib.request.Request(url, data=payload, headers={
        "Content-Type": "application/json", "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    })
    with urllib.request.urlopen(req, timeout=120, context=_SSL_CTX) as resp:
        data = json.loads(resp.read().decode())
    for block in data.get("content", []):
        if block.get("type") == "text":
            return block["text"]
    return ""


def gemini_generate(prompt, max_tokens=4096, temperature=0.0):
    import urllib.request
    api_url = os.environ["GEMINI_API_URL"]
    model_id = os.environ["GEMINI_MODEL_ID"]
    api_key = os.environ["GEMINI_API_KEY"]
    payload = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": temperature,
    }).encode()
    url = f"{api_url}/v1beta/openai/chat/completions"
    req = urllib.request.Request(url, data=payload, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {api_key}",
    })
    with urllib.request.urlopen(req, timeout=120, context=_SSL_CTX) as resp:
        data = json.loads(resp.read().decode())
    for choice in data.get("choices", []):
        msg = choice.get("message", {})
        if msg.get("content"):
            return msg["content"]
    return ""


def _save(data, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    Path(tmp).rename(path)


def run(args):
    if args.provider == "claude":
        generate_fn = claude_generate
        model_name = "claude-sonnet-4"
    else:
        generate_fn = gemini_generate
        model_name = "gemini-2-flash"

    prefix = "CLAUDE" if args.provider == "claude" else "GEMINI"
    _require_env([f"{prefix}_API_URL", f"{prefix}_MODEL_ID", f"{prefix}_API_KEY"])

    print("=" * 70)
    print(f"  AIME 2026 OBSERVATIONAL — {model_name}")
    print("=" * 70)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt = output_dir / "chains_partial.json"
    done_file = output_dir / "chains_complete.json"

    # Connectivity check
    print(f"\n[0] Connectivity check ...")
    try:
        test = generate_fn("What is 2+2? Answer with just the number.", max_tokens=32)
        print(f"  OK: {test.strip()[:50]}")
    except Exception as e:
        print(f"  FAIL: {e}")
        sys.exit(1)

    # Load AIME
    print(f"\n[1] Loading AIME 2026 ...")
    problems = AIMELoader().load(split="train", n_samples=args.n_problems, seed=args.seed)
    print(f"  {len(problems)} problems")

    parser = ChainParser()
    verifier = StepVerifier(use_judge=True, judge_model=args.judge_model)

    # Resume from checkpoint
    results = []
    done_ids = set()
    if ckpt.exists():
        results = json.load(open(ckpt))
        done_ids = {r["problem_id"] for r in results}
        print(f"\n[2] Resuming — {len(results)} chains already done")
    else:
        print(f"\n[2] Generating chains ...")

    t0 = time.time()
    api_calls = 0
    for i, prob in enumerate(problems):
        if prob.id in done_ids:
            continue

        elapsed = time.time() - t0
        eta = elapsed / max(api_calls, 1) * (len(problems) - i - 1) if api_calls > 0 else 0
        print(f"\r  [{i+1}/{len(problems)}] chains={len(results)} "
              f"elapsed={elapsed:.0f}s ETA={eta:.0f}s", end="", flush=True)

        try:
            response = generate_fn(MATH_PROMPT.format(problem=prob.question))
            api_calls += 1
        except Exception as e:
            print(f"\n  API error: {e}")
            time.sleep(5)
            continue

        if args.rate_delay > 0:
            time.sleep(args.rate_delay)

        model_answer = extract_model_answer(response)
        chain = parser.parse(prob.id, prob.question, response,
                             model_answer, prob.answer, model_name)
        chain.metadata = prob.metadata

        if chain.n_steps < 3:
            continue

        evec = verifier.get_error_vector(chain)
        correct = bool(check_answer(model_answer, prob.answer)) if model_answer else False

        results.append({
            "problem_id": prob.id,
            "question": prob.question[:200],
            "gold_answer": prob.answer,
            "model_answer": model_answer,
            "correct": correct,
            "n_steps": chain.n_steps,
            "steps": chain.steps,
            "error_vector": [int(e) for e in evec],
            "n_errors": sum(evec),
            "response": response,
        })

        if len(results) % 10 == 0:
            _save(results, ckpt)
            n_correct = sum(1 for r in results if r["correct"])
            n_err = sum(r["n_errors"] for r in results)
            n_steps = sum(r["n_steps"] for r in results)
            print(f"\n    checkpoint {len(results)}: "
                  f"acc={n_correct}/{len(results)} "
                  f"step_err={n_err}/{n_steps}={n_err/n_steps:.3f}")

    _save(results, ckpt)
    print(f"\n  Total chains: {len(results)}")

    # Analysis
    print(f"\n[3] Fitting AR(1) ...")
    seqs = [np.array(r["error_vector"], dtype=np.float64) for r in results if r["n_steps"] >= 5]

    n_correct = sum(1 for r in results if r["correct"])
    n_total_steps = sum(r["n_steps"] for r in results)
    n_total_errors = sum(r["n_errors"] for r in results)

    summary = {
        "model": model_name,
        "dataset": "aime2026",
        "n_chains": len(results),
        "n_valid_chains": len(seqs),
        "accuracy": n_correct / len(results) if results else 0,
        "total_steps": n_total_steps,
        "total_errors": n_total_errors,
        "step_error_rate": n_total_errors / n_total_steps if n_total_steps else 0,
    }

    if len(seqs) >= 5 and sum(s.sum() for s in seqs) >= 5:
        cond = conditional_error_test(seqs)
        summary["cond_ratio"] = cond["ratio"]
        summary["cond_fisher_p"] = cond["fisher_p_value"]
        summary["p_error_given_error"] = cond["p_error_given_prev_error"]
        summary["p_error_given_correct"] = cond["p_error_given_prev_correct"]

        ar1 = fit_ar1(seqs, n_restarts=10, seed=args.seed)
        if ar1:
            summary["ar1_phi"] = ar1.phi
            summary["ar1_mu"] = ar1.mu
            summary["ar1_aic"] = ar1.aic

            poisson = fit_poisson(seqs)
            if poisson:
                summary["ar1_delta_aic"] = poisson.aic - ar1.aic

            phi_lo, phi_hi, _ = bootstrap_phi(seqs, n_bootstrap=500, seed=args.seed)
            summary["ar1_phi_ci"] = [phi_lo, phi_hi]

        perm = permutation_test(seqs, n_permutations=5000, seed=args.seed)
        if perm["p_value"] is not None:
            summary["perm_p_value"] = perm["p_value"]

        autocorr = lag_autocorrelation(seqs, max_lag=5)
        summary["autocorrelation"] = autocorr

    print(f"\n  Results:")
    print(f"    Accuracy: {summary.get('accuracy', 0):.1%}")
    print(f"    Step error rate: {summary.get('step_error_rate', 0):.3f}")
    if "cond_ratio" in summary:
        print(f"    Self-excitation ratio: {summary['cond_ratio']:.2f}x "
              f"(Fisher p={summary['cond_fisher_p']:.4f})")
    if "ar1_phi" in summary:
        print(f"    AR(1) phi: {summary['ar1_phi']:.3f}")
    if "perm_p_value" in summary:
        print(f"    Permutation p: {summary['perm_p_value']:.4f}")

    _save(summary, output_dir / "summary.json")
    _save(results, done_file)
    print(f"\n  Saved to {output_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=["claude", "gemini"])
    ap.add_argument("--n_problems", type=int, default=30)
    ap.add_argument("--judge_model", type=str, default="qwen2.5:14b")
    ap.add_argument("--output_dir", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rate_delay", type=float, default=1.5)
    args = ap.parse_args()
    if args.output_dir is None:
        args.output_dir = f"results/aime2026/observational_{args.provider}"
    run(args)


if __name__ == "__main__":
    main()
