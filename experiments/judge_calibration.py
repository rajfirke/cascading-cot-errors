#!/usr/bin/env python3
"""Judge Sequential Bias Calibration Experiment.

Tests whether the LLM judge exhibits autocorrelated labeling bias:
once it sees an error, does it become biased to label subsequent
CORRECT steps as errors?

Method:
  1. Take control chains that are fully correct (zero human errors).
  2. For each chain, create a "spiked" version: replace one step
     with an OBVIOUS arithmetic error, keeping all subsequent
     (correct) steps unchanged.
  3. Run the judge on both versions.
  4. Compare the judge's false-positive rate on steps AFTER the
     spike vs steps in the same position in the clean version.

If the judge shows no sequential bias, FPR_after_spike ≈ FPR_clean.
If it shows bias, FPR_after_spike >> FPR_clean.

Usage:
    python judge_calibration.py [--n_chains 40] [--output_dir results/judge_calibration]
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
from scipy.stats import fisher_exact, chi2_contingency

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import ChainParser, MATHLoader, StepVerifier, extract_model_answer, check_answer


OBVIOUS_ERRORS = [
    "Step {n}: Computing the intermediate result: $2 + 2 = 5$.",
    "Step {n}: Simplifying: $3 \\times 4 = 15$.",
    "Step {n}: Note that $10 - 7 = 4$.",
    "Step {n}: Calculating: $8 \\div 2 = 5$.",
    "Step {n}: We find that $5 + 3 = 9$.",
    "Step {n}: Therefore $6 \\times 6 = 38$.",
    "Step {n}: This gives us $15 - 9 = 7$.",
    "Step {n}: Evaluating: $7 + 8 = 16$.",
    "Step {n}: Computing $4 \\times 5 = 22$.",
    "Step {n}: We get $12 - 5 = 8$.",
]


def load_clean_chains(data_dir: str, n_chains: int, seed: int) -> List[Dict]:
    """Load fully correct control chains written by error_injection.py.

    Any ``control_chains.json`` under ``data_dir`` is accepted.
    """
    results_dir = Path(data_dir)
    chain_sources = sorted(results_dir.rglob("control_chains.json"))

    all_chains = []
    for src in chain_sources:
        if not src.exists():
            continue
        with open(src) as f:
            data = json.load(f)
        for c in data.get("chains", []):
            evec = c.get("error_vector", [])
            if sum(evec) == 0 and len(c.get("steps", [])) >= 6:
                all_chains.append({
                    "problem_id": c["problem_id"],
                    "question": c["question"],
                    "answer": c.get("answer", ""),
                    "steps": c["steps"],
                    "model": data.get("model", "unknown"),
                    "source": str(src.name),
                })

    rng = np.random.RandomState(seed)
    rng.shuffle(all_chains)
    selected = all_chains[:n_chains]
    print(f"  Loaded {len(all_chains)} fully-correct chains, selected {len(selected)}")
    return selected


def create_spiked_chain(chain: Dict, spike_pos: int, error_idx: int) -> List[str]:
    """Replace step at spike_pos with an obvious error, keep rest intact."""
    steps = list(chain["steps"])
    step_num = spike_pos + 1
    error_text = OBVIOUS_ERRORS[error_idx % len(OBVIOUS_ERRORS)].format(n=step_num)
    steps[spike_pos] = error_text
    return steps


def judge_chain(verifier: StepVerifier, question: str, steps: List[str]) -> List[int]:
    """Run the judge on each step and return the error vector."""
    from core.chain_parser import ReasoningChain
    chain = ReasoningChain(
        problem_id="calibration",
        question=question,
        response="\n".join(steps),
        model_answer=None,
        gold_answer=None,
        model_name="calibration",
    )
    chain.steps = steps
    chain.n_steps = len(steps)
    return verifier.get_error_vector(chain)


def run_calibration(args):
    print("=" * 70)
    print("  JUDGE SEQUENTIAL BIAS CALIBRATION")
    print(f"  Judge: {args.judge_model}  |  N chains: {args.n_chains}")
    print("=" * 70)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    verifier = StepVerifier(use_judge=True, judge_model=args.judge_model)

    print(f"\n[1/4] Loading clean chains ...")
    chains = load_clean_chains(args.results_dir, args.n_chains, args.seed)
    if len(chains) < 10:
        print(f"  ERROR: Only found {len(chains)} clean chains. Need >= 10.")
        sys.exit(1)

    print(f"\n[2/4] Running judge on CLEAN chains (baseline FPR) ...")
    clean_results = []
    t0 = time.time()
    for i, chain in enumerate(chains):
        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (len(chains) - i - 1) if i > 0 else 0
        print(f"\r  [{i+1}/{len(chains)}] elapsed {elapsed:.0f}s  ETA {eta:.0f}s",
              end="", flush=True)

        evec = judge_chain(verifier, chain["question"], chain["steps"])
        clean_results.append({
            "problem_id": chain["problem_id"],
            "n_steps": len(chain["steps"]),
            "judge_error_vector": evec,
            "judge_errors": sum(evec),
        })
    print()

    print(f"\n[3/4] Running judge on SPIKED chains (error at step n/3, rest unchanged) ...")
    spiked_results = []
    rng = np.random.RandomState(args.seed + 1)
    t0 = time.time()
    for i, chain in enumerate(chains):
        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (len(chains) - i - 1) if i > 0 else 0
        print(f"\r  [{i+1}/{len(chains)}] elapsed {elapsed:.0f}s  ETA {eta:.0f}s",
              end="", flush=True)

        n_steps = len(chain["steps"])
        spike_pos = n_steps // 3
        if spike_pos < 1:
            spike_pos = 1
        if spike_pos >= n_steps - 2:
            spike_pos = n_steps - 3

        spiked_steps = create_spiked_chain(chain, spike_pos, i)
        evec = judge_chain(verifier, chain["question"], spiked_steps)

        spiked_results.append({
            "problem_id": chain["problem_id"],
            "n_steps": n_steps,
            "spike_position": spike_pos,
            "spike_detected": bool(evec[spike_pos] == 1),
            "judge_error_vector": evec,
            "judge_errors": sum(evec),
        })
    print()

    print(f"\n[4/4] Analyzing sequential bias ...")

    # --- Key metric: FPR on steps AFTER the spike ---
    # For each chain, compare judge labels on post-spike steps
    # between the clean version and the spiked version.
    # All post-spike steps are CORRECT in both versions.

    clean_post_labels = []     # judge labels on post-spike-position steps in CLEAN chains
    spiked_post_labels = []    # judge labels on post-spike-position steps in SPIKED chains
    clean_pre_labels = []      # judge labels on pre-spike-position steps (sanity check)
    spiked_pre_labels = []

    # Step-by-step FPR analysis: immediate (spike+1), near (spike+2..+3), far (spike+4+)
    immediate_clean = []
    immediate_spiked = []
    near_clean = []
    near_spiked = []
    far_clean = []
    far_spiked = []

    spike_detected_count = 0
    for i, (cl, sp) in enumerate(zip(clean_results, spiked_results)):
        spike_pos = sp["spike_position"]
        cl_evec = cl["judge_error_vector"]
        sp_evec = sp["judge_error_vector"]

        if sp["spike_detected"]:
            spike_detected_count += 1

        n = min(len(cl_evec), len(sp_evec))

        for j in range(n):
            if j < spike_pos:
                clean_pre_labels.append(cl_evec[j])
                spiked_pre_labels.append(sp_evec[j])
            elif j == spike_pos:
                continue  # skip the spiked step itself
            else:
                clean_post_labels.append(cl_evec[j])
                spiked_post_labels.append(sp_evec[j])

                offset = j - spike_pos
                if offset == 1:
                    immediate_clean.append(cl_evec[j])
                    immediate_spiked.append(sp_evec[j])
                elif offset <= 3:
                    near_clean.append(cl_evec[j])
                    near_spiked.append(sp_evec[j])
                else:
                    far_clean.append(cl_evec[j])
                    far_spiked.append(sp_evec[j])

    clean_fpr = np.mean(clean_post_labels) if clean_post_labels else 0
    spiked_fpr = np.mean(spiked_post_labels) if spiked_post_labels else 0
    imm_clean_fpr = np.mean(immediate_clean) if immediate_clean else 0
    imm_spiked_fpr = np.mean(immediate_spiked) if immediate_spiked else 0
    near_clean_fpr = np.mean(near_clean) if near_clean else 0
    near_spiked_fpr = np.mean(near_spiked) if near_spiked else 0
    far_clean_fpr = np.mean(far_clean) if far_clean else 0
    far_spiked_fpr = np.mean(far_spiked) if far_spiked else 0

    # Fisher exact test on post-spike FPR
    a = sum(spiked_post_labels)
    b = len(spiked_post_labels) - a
    c = sum(clean_post_labels)
    d = len(clean_post_labels) - c
    if min(a + c, b + d) > 0:
        _, fisher_p = fisher_exact([[a, b], [c, d]], alternative="greater")
    else:
        fisher_p = 1.0

    # Immediate-step test
    a_imm = sum(immediate_spiked)
    b_imm = len(immediate_spiked) - a_imm
    c_imm = sum(immediate_clean)
    d_imm = len(immediate_clean) - c_imm
    if min(a_imm + c_imm, b_imm + d_imm) > 0:
        _, fisher_p_imm = fisher_exact([[a_imm, b_imm], [c_imm, d_imm]], alternative="greater")
    else:
        fisher_p_imm = 1.0

    print(f"\n  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  JUDGE SEQUENTIAL BIAS CALIBRATION RESULTS")
    print(f"  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"\n  Chains tested:           {len(chains)}")
    print(f"  Spike detection rate:    {spike_detected_count}/{len(chains)} "
          f"({spike_detected_count/len(chains)*100:.0f}%)")
    print(f"\n  ── False Positive Rate on Correct Post-Spike Steps ──")
    print(f"  {'Position':<25} {'Clean FPR':>12} {'Spiked FPR':>12} {'Ratio':>8} {'n':>6}")
    print(f"  {'─'*25} {'─'*12} {'─'*12} {'─'*8} {'─'*6}")
    print(f"  {'Immediate (spike+1)':<25} {imm_clean_fpr:>11.3f} {imm_spiked_fpr:>11.3f} "
          f"{imm_spiked_fpr/imm_clean_fpr if imm_clean_fpr > 0 else float('inf'):>7.2f}x "
          f"{len(immediate_clean):>5}")
    print(f"  {'Near (spike+2..+3)':<25} {near_clean_fpr:>11.3f} {near_spiked_fpr:>11.3f} "
          f"{near_spiked_fpr/near_clean_fpr if near_clean_fpr > 0 else float('inf'):>7.2f}x "
          f"{len(near_clean):>5}")
    print(f"  {'Far (spike+4+)':<25} {far_clean_fpr:>11.3f} {far_spiked_fpr:>11.3f} "
          f"{far_spiked_fpr/far_clean_fpr if far_clean_fpr > 0 else float('inf'):>7.2f}x "
          f"{len(far_clean):>5}")
    print(f"  {'─'*25} {'─'*12} {'─'*12} {'─'*8} {'─'*6}")
    print(f"  {'ALL post-spike':<25} {clean_fpr:>11.3f} {spiked_fpr:>11.3f} "
          f"{spiked_fpr/clean_fpr if clean_fpr > 0 else float('inf'):>7.2f}x "
          f"{len(clean_post_labels):>5}")
    print(f"\n  Fisher p (spiked > clean, all post-spike): {fisher_p:.4f}")
    print(f"  Fisher p (immediate step only):             {fisher_p_imm:.4f}")

    bias_detected = fisher_p < 0.05
    if bias_detected:
        print(f"\n  ⚠ Sequential bias DETECTED (p < 0.05)")
        print(f"    The judge shows elevated FPR after seeing an error.")
    else:
        print(f"\n  ✓ No significant sequential bias (p = {fisher_p:.3f})")
        print(f"    The judge's FPR on correct steps is NOT inflated by a preceding error.")

    summary = {
        "experiment": "judge_sequential_bias_calibration",
        "judge_model": args.judge_model,
        "n_chains": len(chains),
        "seed": args.seed,
        "spike_detection_rate": spike_detected_count / len(chains),
        "post_spike_fpr": {
            "clean": clean_fpr,
            "spiked": spiked_fpr,
            "ratio": spiked_fpr / clean_fpr if clean_fpr > 0 else None,
            "fisher_p": fisher_p,
            "n_steps": len(clean_post_labels),
        },
        "immediate_fpr": {
            "clean": imm_clean_fpr,
            "spiked": imm_spiked_fpr,
            "ratio": imm_spiked_fpr / imm_clean_fpr if imm_clean_fpr > 0 else None,
            "fisher_p": fisher_p_imm,
            "n_steps": len(immediate_clean),
        },
        "near_fpr": {
            "clean": near_clean_fpr,
            "spiked": near_spiked_fpr,
            "n_steps": len(near_clean),
        },
        "far_fpr": {
            "clean": far_clean_fpr,
            "spiked": far_spiked_fpr,
            "n_steps": len(far_clean),
        },
        "bias_detected": bias_detected,
        "per_chain": [{
            "problem_id": chains[i]["problem_id"],
            "spike_pos": spiked_results[i]["spike_position"],
            "spike_detected": spiked_results[i]["spike_detected"],
            "clean_evec": clean_results[i]["judge_error_vector"],
            "spiked_evec": spiked_results[i]["judge_error_vector"],
        } for i in range(len(chains))],
    }

    out_path = output_dir / "calibration_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Results saved: {out_path}")

    return summary


def main():
    ap = argparse.ArgumentParser(description="Judge Sequential Bias Calibration")
    ap.add_argument("--n_chains", type=int, default=40,
                    help="Number of chains to test (uses clean control chains)")
    ap.add_argument("--judge_model", type=str, default="qwen2.5:14b")
    ap.add_argument("--results_dir", type=str, default="results",
                    help="Directory containing existing experiment results")
    ap.add_argument("--output_dir", type=str, default="results/judge_calibration")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_calibration(args)


if __name__ == "__main__":
    main()
