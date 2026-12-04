"""Precision / recall / F1 for every arm, from the saved eval files. No GPU.

    python -m eval.classification_metrics                 # all arms in eval/history/legalbench/
    python -m eval.classification_metrics --arms p0_qwen p2a_sft --by-task

VERDICT (Track V): binary Yes/No. Positive class = Yes. A completion with no
parseable <disposition> is an abstention: it counts as a false negative for
the gold class and never as a false positive. Macro-F1 averages the Yes and No
F1s, which matters because the label mix is 55/45 and a model that drifts
toward No gets a flattering accuracy.

ELEMENTS (Track N): each element is its own binary classifier (model says
yes/no, gold says true/false). Per-element precision and recall localise HOW
an element fails, not just that it does:
    low precision on for_truth=True  ->  model says "for truth" when it isn't
                                         (the over-application we read in prose)
    low recall    on for_truth=True  ->  model misses genuine for-truth cases
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

HIST = Path("eval/history/legalbench")


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def verdict_metrics(records: list[dict]) -> dict:
    c = defaultdict(int)
    for r in records:
        g, p = r["gold"], r["disposition"] or "ABSTAIN"
        c[(g, p)] += 1
    out = {"n": len(records), "abstained": sum(v for (g, p), v in c.items() if p == "ABSTAIN")}
    f1s = []
    for cls in ("Yes", "No"):
        tp = c[(cls, cls)]
        fp = sum(v for (g, p), v in c.items() if p == cls and g != cls)
        fn = sum(v for (g, p), v in c.items() if g == cls and p != cls)
        p_, r_, f_ = prf(tp, fp, fn)
        out[cls] = {"precision": round(p_, 3), "recall": round(r_, 3), "f1": round(f_, 3), "support": tp + fn}
        f1s.append(f_)
    out["accuracy"] = round(sum(v for (g, p), v in c.items() if g == p) / len(records), 3)
    out["macro_f1"] = round(sum(f1s) / 2, 3)
    return out


def element_metrics(records: list[dict]) -> dict:
    """Per element: treat 'element is True' as the positive class."""
    c = defaultdict(lambda: defaultdict(int))
    for r in records:
        if not r.get("gold_elements"):
            continue                              # no gold -> cannot score this row at all
        for e, g in r["gold_elements"].items():
            m = (r.get("elements") or {}).get(e)  # no tag -> abstention, counted below
            if m is None:
                c[e]["abstain"] += 1
                c[e]["fn" if g else "tn_abstain"] += 1
                continue
            if g and m:      c[e]["tp"] += 1
            elif g and not m: c[e]["fn"] += 1
            elif not g and m: c[e]["fp"] += 1
            else:             c[e]["tn"] += 1
    out = {}
    for e, k in c.items():
        p_, r_, f_ = prf(k["tp"], k["fp"], k["fn"])
        n = k["tp"] + k["fp"] + k["fn"] + k["tn"] + k.get("tn_abstain", 0)
        out[e] = {"precision": round(p_, 3), "recall": round(r_, 3), "f1": round(f_, 3),
                  "accuracy": round((k["tp"] + k["tn"]) / n, 3) if n else None,
                  "pos_support": k["tp"] + k["fn"], "fp": k["fp"], "fn": k["fn"]}
    return out


def load(arm: str) -> list[dict]:
    return json.loads((HIST / f"{arm}.json").read_text())["records"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--by-task", action="store_true", help="also split hearsay vs diversity")
    ap.add_argument("--json", default=None, help="write all numbers here")
    a = ap.parse_args()

    arms = a.arms or sorted(p.stem for p in HIST.glob("*.json") if not p.stem.endswith(".partial") and "samples" not in p.stem)
    allout = {}

    print(f"\nVERDICT  (positive class = Yes)")
    print(f"{'arm':<22} {'n':>4} {'abst':>5} {'acc':>6} {'macroF1':>8} | {'Yes P':>6} {'Yes R':>6} {'Yes F1':>7} | {'No P':>6} {'No R':>6} {'No F1':>6}")
    print("-" * 100)
    for arm in arms:
        rec = load(arm)
        v = verdict_metrics(rec)
        allout[arm] = {"verdict": v, "elements": element_metrics(rec)}
        y, n = v["Yes"], v["No"]
        print(f"{arm:<22} {v['n']:>4} {v['abstained']:>5} {v['accuracy']:>6.3f} {v['macro_f1']:>8.3f} | "
              f"{y['precision']:>6.3f} {y['recall']:>6.3f} {y['f1']:>7.3f} | {n['precision']:>6.3f} {n['recall']:>6.3f} {n['f1']:>6.3f}")
        if a.by_task:
            for task_group, pred in (("  hearsay", lambda r: r["task"] == "hearsay"), ("  diversity", lambda r: r["task"] != "hearsay")):
                sub = [r for r in rec if pred(r)]
                if not sub:
                    continue
                vs = verdict_metrics(sub); ys, ns = vs["Yes"], vs["No"]
                print(f"{task_group:<22} {vs['n']:>4} {vs['abstained']:>5} {vs['accuracy']:>6.3f} {vs['macro_f1']:>8.3f} | "
                      f"{ys['precision']:>6.3f} {ys['recall']:>6.3f} {ys['f1']:>7.3f} | {ns['precision']:>6.3f} {ns['recall']:>6.3f} {ns['f1']:>6.3f}")
                allout[arm][task_group.strip()] = vs

    print(f"\nELEMENTS  (positive class = element TRUE)   P = of the times the model said yes, how often right;  R = of true cases, how many caught")
    elements = ["complete_diversity", "amount_in_controversy", "statement", "out_of_court", "for_truth"]
    print(f"{'arm':<22} " + " ".join(f"{e[:14]:>22}" for e in elements))
    print(f"{'':<22} " + " ".join(f"{'P / R / F1':>22}" for _ in elements))
    print("-" * 140)
    for arm in arms:
        em = allout[arm]["elements"]
        cells = []
        for e in elements:
            if e in em:
                cells.append(f"{em[e]['precision']:.2f} / {em[e]['recall']:.2f} / {em[e]['f1']:.2f}".rjust(22))
            else:
                cells.append("—".rjust(22))
        print(f"{arm:<22} " + " ".join(cells))

    if a.json:
        Path(a.json).write_text(json.dumps(allout, indent=2))
        print(f"\nsaved -> {a.json}")


if __name__ == "__main__":
    main()
