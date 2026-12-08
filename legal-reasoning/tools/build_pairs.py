"""Turn sampled completions into Phase-2 training data: SFT targets and DPO pairs.

Input: an arm file written by eval/legalbench_baseline.py with --n > 1, e.g.

    python -m eval.legalbench_baseline --arm p1_samples --backend hf \
        --model checkpoints/label-grpo --data data/legalbench/train.jsonl --n 8 --temperature 1.0

Output:
    data/phase2/sft.jsonl     {"prompt", "completion"}         sound completions only
    data/phase2/pairs.jsonl   {"prompt", "chosen", "rejected"}  sound vs unsound, same instance

PAIR POLICY (this is where the method lives - read before changing):
  1. Both members come from the SAME instance, so the contrast is about the
     reasoning path, not the facts.
  2. chosen is SOUND (all elements = gold AND verdict follows). Not merely
     "better" - verified. This is what makes DPO approximate "move mass toward
     what the verifier accepts" rather than "prefer A to B".
  3. rejected is UNSOUND. Preference order for picking it:
        a. same verdict as chosen, different elements   <- minimal pair: the
           lesson is "which element was misread", not "which verdict"
        b. any unsound completion with element tags present
        c. (never) a no_premise completion - teaching "emit tags" is SFT's job
  4. Only instances with >=1 sound AND >=1 unsound produce pairs. An instance
     the policy always gets right teaches nothing; one it never gets right has
     no chosen.
  5. One pair per instance per round by default (--pairs-per-instance), to
     keep instances balanced in the batch.

Regenerate from the CURRENT policy every round (iterative DPO). Pairs built
from an old checkpoint teach lessons the model may already have learned.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from legal_reasoning.policy.rules import build_prompt


def load_arm(path: str) -> list[dict]:
    d = json.loads(Path(path).read_text())
    return d["records"]


def load_instances(path: str) -> dict:
    return {r["id"]: r for r in (json.loads(l) for l in open(path))}


def pick_rejected(chosen: dict, unsound: list[dict], rng: random.Random) -> dict | None:
    with_tags = [r for r in unsound if r["category"] != "no_premise"]
    if not with_tags:
        return None
    same_verdict = [r for r in with_tags if r["disposition"] == chosen["disposition"]
                    and r["elements"] != chosen["elements"]]
    pool = same_verdict or with_tags
    return rng.choice(pool)


def build(records: list[dict], instances: dict, pairs_per_instance: int, seed: int) -> tuple[list, list, dict]:
    rng = random.Random(seed)
    by_id = {}
    for r in records:
        by_id.setdefault(r["id"], []).append(r)

    sft, pairs = [], []
    stats = Counter()
    for iid, comps in by_id.items():
        inst = instances.get(iid)
        if inst is None:
            stats["missing_instance"] += 1
            continue
        prompt = build_prompt(inst)
        sound = [c for c in comps if c["sound"]]
        unsound = [c for c in comps if not c["sound"]]

        # dedupe sound completions by text so SFT does not overweight repeats
        seen = set()
        for c in sound:
            if c["completion"] not in seen:
                seen.add(c["completion"])
                sft.append({"prompt": prompt, "completion": c["completion"], "id": iid, "task": inst["task"]})

        if not sound:
            stats["no_sound"] += 1
            continue
        if not unsound:
            stats["all_sound"] += 1
            continue
        made = 0
        for ch in rng.sample(sound, min(len(sound), pairs_per_instance)):
            rj = pick_rejected(ch, unsound, rng)
            if rj is None:
                stats["no_tagged_unsound"] += 1
                break
            pairs.append({"prompt": prompt, "chosen": ch["completion"], "rejected": rj["completion"],
                          "id": iid, "task": inst["task"],
                          "minimal": rj["disposition"] == ch["disposition"],
                          "rejected_category": rj["category"]})
            made += 1
        stats["instances_with_pairs"] += made > 0
    return sft, pairs, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="eval/history/legalbench/<arm>.json produced with --n > 1")
    ap.add_argument("--instances", default="data/legalbench/train.jsonl")
    ap.add_argument("--out", default="data/phase2")
    ap.add_argument("--pairs-per-instance", type=int, default=1)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    records = load_arm(a.arm)
    instances = load_instances(a.instances)
    sft, pairs, stats = build(records, instances, a.pairs_per_instance, a.seed)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sft", sft), ("pairs", pairs)):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_inst = len({r["id"] for r in records})
    print(f"instances sampled      {n_inst}   completions {len(records)}")
    print(f"SFT targets (sound)    {len(sft)}")
    print(f"DPO pairs              {len(pairs)}   minimal (same verdict) {sum(p['minimal'] for p in pairs)}")
    print(f"rejected categories    {dict(Counter(p['rejected_category'] for p in pairs))}")
    print(f"skipped: no sound {stats['no_sound']}, all sound {stats['all_sound']}, "
          f"no tagged unsound {stats['no_tagged_unsound']}, missing instance {stats['missing_instance']}")
    if stats["all_sound"] > 0.5 * n_inst:
        print("NOTE: policy already sound on most instances - pairs are scarce. Use a harder subset or more samples.")
    if stats["no_sound"] > 0.5 * n_inst:
        print("NOTE: policy rarely sound - few SFT targets. Consider sampling from a stronger model for the SFT round only.")
    print(f"\n-> {out}/sft.jsonl, {out}/pairs.jsonl")


if __name__ == "__main__":
    main()
