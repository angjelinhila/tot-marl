"""Load LegalBench rule-application tasks and write them as training instances.

    python -m tools.legalbench_loader --tasks hearsay diversity_1 diversity_2 --out data/legalbench
    python -m tools.legalbench_loader --tasks hearsay --inspect     # print fields and 2 rows, no write

Pools the chosen tasks, derives gold element labels with legal_reasoning.policy.rules,
and writes a JSONL per split. LegalBench ships a handful of train rows per task;
its authors invite resplitting, so --train-frac resplits the pool (default 0.7)
with a fixed seed. The original split is kept in `orig_split` so you can still
report on the official test set alone.

Everything that cannot be scored is counted, not dropped silently:
  - hearsay rows whose slice does not map to elements
  - diversity rows whose template does not parse
The parse rate is printed. If it is low, the template regex in rules.py needs
adjusting to the real data - do not train until it is high.

Public data: https://huggingface.co/datasets/nguha/legalbench  (CC-BY-4.0 for
hearsay and diversity; check each task's licence).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from legal_reasoning.policy.rules import rule_for

RULE_APPLICATION_TASKS = ["hearsay", "diversity_1", "diversity_2", "diversity_3",
                          "diversity_4", "diversity_5", "diversity_6"]


def load_task(task: str) -> list[dict]:
    from datasets import load_dataset
    rows = []
    for split in ("train", "test"):
        try:
            ds = load_dataset("nguha/legalbench", task, split=split)
        except Exception as e:                      # some configs lack a split
            print(f"  {task}/{split}: {type(e).__name__}: {str(e)[:60]}")
            continue
        for r in ds:
            r = dict(r)
            r["task"] = task
            r["orig_split"] = split
            rows.append(r)
    return rows


def to_instance(row: dict) -> dict | None:
    rule = rule_for(row["task"])
    gold = rule.gold_elements(row)
    if gold is None:
        return None
    return {
        "id": f"{row['task']}-{row['orig_split']}-{row.get('index', '')}",   # split in the id: LegalBench's train and test both start at index 0
        "task": row["task"],
        "rule": rule.task,
        "orig_split": row["orig_split"],
        "text": row["text"],
        "answer": str(row["answer"]).strip().capitalize(),
        "slice": row.get("slice"),
        "gold_elements": gold,
        "gold_source": "shipped_fields" if all(k in row for k in ("parties_are_diverse", "aic_is_met"))
                       else ("slice" if row.get("slice") else "text_parse"),
        "elements": rule.elements,
        "element_questions": rule.descriptions,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=RULE_APPLICATION_TASKS)
    ap.add_argument("--out", default="data/legalbench")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--inspect", action="store_true", help="print fields and two rows per task, write nothing")
    a = ap.parse_args()

    all_inst, unscoreable = [], Counter()
    for task in a.tasks:
        rows = load_task(task)
        if a.inspect:
            print(f"\n=== {task}: {len(rows)} rows; fields = {sorted(rows[0].keys()) if rows else '?'}")
            for r in rows[:2]:
                print("  ", {k: (str(v)[:90] + "..." if len(str(v)) > 90 else v) for k, v in r.items()})
            continue
        ok = 0
        for r in rows:
            inst = to_instance(r)
            if inst is None:
                unscoreable[task] += 1
            else:
                all_inst.append(inst); ok += 1
        print(f"  {task:<12} rows={len(rows):>4}  scoreable={ok:>4}  ({ok/len(rows):.0%})" if rows else f"  {task}: no rows")

    if a.inspect:
        return
    if not all_inst:
        raise SystemExit("nothing scoreable - inspect the fields with --inspect and fix rules.py")

    rng = random.Random(a.seed)
    rng.shuffle(all_inst)
    cut = int(len(all_inst) * a.train_frac)
    splits = {"train": all_inst[:cut], "test": all_inst[cut:]}

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    labels = Counter(r["answer"] for r in all_inst)
    print(f"\ntotal scoreable {len(all_inst)}  ->  train {len(splits['train'])}, test {len(splits['test'])}")
    print(f"label mix {dict(labels)}  majority-class baseline {max(labels.values())/len(all_inst):.1%}")
    if unscoreable:
        print(f"unscoreable (template/slice did not map): {dict(unscoreable)}  <- fix rules.py if large")
    by_task = Counter(r["task"] for r in all_inst)
    print(f"per task {dict(by_task)}")
    print(f"\n-> {out}/train.jsonl, {out}/test.jsonl")


if __name__ == "__main__":
    main()
