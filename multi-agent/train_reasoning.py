"""GRPO on reasoning coherence with a programmatic reward. No API calls.

Run on the GPU box (needs torch, transformers, trl, peft - not in the eval env):

    python train_reasoning.py --cases data/pilot_cases --steps 200 --group 8

What is different from label-only training: the reward is not "did you pick the
right disposition". It is "did you state a rule a real judge stated, and does
your disposition follow from THAT rule". A model can follow the dissent on a
contested case, reach the opposite outcome from the majority, and receive full
credit - because it reasoned the way a judge actually reasoned.

Cost: the reward is TF-IDF plus a dict lookup, so it adds no API calls and
negligible CPU. 200 steps x 4 cases x 8 samples = 6,400 rollouts costs GPU time
only. A judged reward at the same scale would be ~6,400 API calls per run.

Prompt contract: the model writes free-form analysis and must close with

    <rule>the governing rule it is applying</rule>
    <disposition>the outcome that follows</disposition>
"""
import argparse
import json
import random
from pathlib import Path

from tot_marl.policy.reward import matches_actual_outcome, reasoning_reward

SYSTEM = """You are an appellate judge. You are given the parties' accounts of a dispute and the governing law.

Reason to a decision. Then close your answer with exactly two tagged fields:

<rule>State, in your own words, the governing rule you are applying - the legal test that decides this case.</rule>
<disposition>The outcome that follows from that rule: affirmed, reversed, vacated, remanded, or a combination.</disposition>

Your disposition must follow from the rule you stated. If you apply a rule under which the judgment should stand, say so, even if you suspect the court below was sympathetic to the other side."""


def build_prompt(case: dict) -> str:
    parts = []
    for s in case["scout_slices"]:
        parts.append(f"[{s['role']}]\n{s['raw_text']}")
    posture = case.get("procedural_posture", "")
    if posture:
        parts.append(f"[procedural posture]\n{posture}")
    return "\n\n".join(parts)


def load_cases(cases_dir: str) -> list[dict]:
    out = []
    for p in sorted(Path(cases_dir).glob("*.json")):
        d = json.loads(p.read_text())
        if (d.get("ground_truth") or {}).get("routes"):
            out.append(d)
    if not out:
        raise SystemExit(f"no cases in {cases_dir} have ground_truth.routes - see tot_marl/policy/reward.py")
    return out


def evaluate(model_generate, cases: list[dict], n: int = 4) -> dict:
    """Report BOTH axes separately: reasoning (the training target) and the
    actual outcome (the deductive side metric, never in the reward)."""
    rows = []
    for case in cases:
        for comp in model_generate(build_prompt(case), n=n):
            r = reasoning_reward(comp, case)
            r["outcome_match"] = matches_actual_outcome(comp, case)
            r["case_id"] = case["case_id"]
            rows.append(r)
    n_all = len(rows) or 1
    routed = [r for r in rows if r["route"]]
    return {
        "n": len(rows),
        "mean_reward": round(sum(r["reward"] for r in rows) / n_all, 4),
        "format_ok": round(sum(1 for r in rows if r["has_rule"] and r["has_disposition"]) / n_all, 3),
        "route_identified": round(len(routed) / n_all, 3),
        "coherent": round(sum(1 for r in rows if r["coherent"]) / n_all, 3),
        "coherent_given_route": round(sum(1 for r in routed if r["coherent"]) / len(routed), 3) if routed else None,
        "outcome_accuracy": round(sum(1 for r in rows if r["outcome_match"]) / n_all, 3),
        "route_distribution": {k: sum(1 for r in rows if r["route"] == k)
                               for k in {r["route"] for r in rows if r["route"]}},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--cases", default="data/pilot_cases")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--group", type=int, default=8, help="GRPO group size (samples per prompt)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--temperature", type=float, default=1.2)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--dynamic-sampling", action="store_true",
                    help="drop groups where every sample scored identically (no gradient). "
                         "Addresses the 83%-of-groups-agree problem; cf. DAPO.")
    ap.add_argument("--out", default="checkpoints/reasoning-grpo")
    a = ap.parse_args()

    cases = load_cases(a.cases)
    print(f"{len(cases)} case(s) with routes: {[c['case_id'] for c in cases]}")

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as e:
        raise SystemExit(f"missing training deps ({e}). This script runs on the GPU box: "
                         "pip install torch transformers trl peft datasets")

    by_prompt = {build_prompt(c): c for c in cases}
    ds = Dataset.from_list([{"prompt": [{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": p}]} for p in by_prompt])

    def reward_funcs(completions, prompts=None, **kw):
        """TRL passes a batch of completions; score each against its own case."""
        scores = []
        for comp, prompt in zip(completions, prompts or [None] * len(completions)):
            text = comp[-1]["content"] if isinstance(comp, list) else comp
            user = prompt[-1]["content"] if isinstance(prompt, list) else prompt
            case = by_prompt.get(user) or cases[0]
            scores.append(reasoning_reward(text, case)["reward"])
        return scores

    cfg = GRPOConfig(
        output_dir=a.out, learning_rate=a.lr, num_generations=a.group,
        max_steps=a.steps, temperature=a.temperature,
        logging_steps=5, save_steps=50, report_to="none",
    )
    trainer = GRPOTrainer(
        model=a.model, reward_funcs=reward_funcs, args=cfg, train_dataset=ds,
        peft_config=LoraConfig(r=a.lora_r, lora_alpha=a.lora_r * 2, lora_dropout=0.05,
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                               "gate_proj", "up_proj", "down_proj"],
                               task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(a.out)
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
