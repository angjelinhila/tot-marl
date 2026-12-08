"""Assemble the hearsay-targeted SFT set.

Three sources, all verified by the same scorer before they enter:

  --teacher   an eval file (any arm) whose records carry a `sound` flag: keep sound hearsay completions.
              Typically Claude sampled N times on the hearsay TRAINING instances.
  --handwritten  jsonl of {"id", "completion"}: authored completions for the slices no model gets right.
              Scored here against gold before admission; an unsound hand-written row is rejected loudly.
  --replay    the previous SFT set; a random subset of its diversity rows is mixed in so the model
              does not forget the task it already does well.

Output: data/phase3/sft.jsonl in the trainer's {"prompt","completion","id","task"} format, plus a count by slice.

    python -m tools.hearsay_sft --teacher eval/history/legalbench/claude_hearsay_train.json \
        --handwritten data/hearsay_handwritten.jsonl --replay data/phase2/sft.jsonl --replay-n 600
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from legal_reasoning.policy.rules import build_prompt, score


def load_jsonl(p: str) -> list[dict]:
    return [json.loads(l) for l in open(p) if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/legalbench/train.jsonl")
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--handwritten", default=None)
    ap.add_argument("--replay", default=None)
    ap.add_argument("--replay-n", type=int, default=600)
    ap.add_argument("--out", default="data/phase3/sft.jsonl")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    random.seed(a.seed)

    train = load_jsonl(a.train)
    inst = {r["id"]: r for r in train}                       # ids can collide across LegalBench's original splits
    by_text = {r["text"].strip(): r for r in train}           # text is unique; preferred key for hand-written rows
    rows, seen = [], set()
    by_slice = Counter()

    def admit(iid: str, completion: str, source: str, text: str | None = None) -> bool:
        r = by_text.get(text.strip()) if text else inst.get(iid)
        if r is None:
            print(f"  skip {iid or text[:40]}: not a training instance"); return False
        iid = r["id"]
        sc = score(completion, r, r["task"])
        if not sc.sound:
            print(f"  REJECT {iid} [{source}]: category={sc.category} elements={sc.elements} gold={sc.gold}")
            return False
        key = (iid, completion.strip())
        if key in seen: return False
        seen.add(key)
        rows.append({"prompt": build_prompt(r), "completion": completion, "id": iid, "task": "hearsay", "source": source})
        by_slice[r.get("slice")] += 1
        return True

    if a.teacher:
        d = json.loads(Path(a.teacher).read_text())
        recs = [r for r in d["records"] if r["task"] == "hearsay"]
        n_in = sum(admit(r["id"], r["completion"], "teacher") for r in recs if r.get("sound"))
        print(f"teacher: {len(recs)} hearsay completions, {sum(r.get('sound', False) for r in recs)} sound, {n_in} admitted")

    if a.handwritten:
        hw = load_jsonl(a.handwritten)
        n_in = sum(admit(r.get("id", ""), r["completion"], "handwritten", text=r.get("text")) for r in hw)
        print(f"handwritten: {len(hw)} rows, {n_in} admitted (unsound ones are listed above)")

    print("\nhearsay SFT rows by slice:")
    for k, v in sorted(by_slice.items()): print(f"  {k:<36} {v}")
    n_hearsay = len(rows)

    if a.replay:
        rep = [r for r in load_jsonl(a.replay) if r.get("task") != "hearsay"]
        random.shuffle(rep)
        for r in rep[: a.replay_n]:
            rows.append({**r, "source": "replay"})
        print(f"replay: {min(a.replay_n, len(rep))} diversity rows mixed in")

    random.shuffle(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n-> {a.out}: {len(rows)} rows ({n_hearsay} hearsay, {len(rows)-n_hearsay} replay)")
    if n_hearsay < 60:
        print("NOTE: fewer than 60 hearsay rows. Sample the teacher more (--n 16) or add hand-written rows.")


if __name__ == "__main__":
    main()
