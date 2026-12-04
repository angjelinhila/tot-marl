"""Did label-RL teach the model to REASON, or only to pick the right label?

A model trained on R = 1[disposition correct] optimises the label. It may or
may not have improved the reasoning that should produce the label. Accuracy
alone cannot tell the two apart: a model that guesses "reversed" more often
scores better without reasoning better.

This scores reasoning quality CONDITIONAL on the disposition being right -
the subset where the label gives no information - using the per-case
checklists. The four outcomes:

    gate PASS, checklist HIGH   right for the right reasons
    gate PASS, checklist LOW    right by label only  <- the result that
                                motivates training on reasoning
    gate FAIL, checklist HIGH   sound reasoning, wrong conclusion (rare,
                                and interesting when it happens)
    gate FAIL, checklist LOW    wrong throughout

Works on any memo text, so the same scorer compares a base checkpoint, a
LoRA+GRPO checkpoint, and our pipeline on identical cases.

    # score memos produced elsewhere (one JSON file, see --help for the shape)
    python -m eval.conditional_scorer --memos memos.json

    # or score what is already in the episode history
    python -m eval.conditional_scorer --from-history --mode single_agent

Input file format: [{"case_id": ..., "label": "base|lora|...", "memo": "..."}]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def _load_cases(cases_dir: str) -> dict:
    out = {}
    for p in Path(cases_dir).glob("*.json"):
        d = json.loads(p.read_text())
        out[d["case_id"]] = d
    return out


def score_memo(memo: str, case: dict, judge=None) -> dict:
    """Gate + checklist for one memo. judge is injectable for tests."""
    if judge is None:
        from . import judge as judge
    gt = case.get("ground_truth") or {}
    ctx = f"{case.get('jurisdiction','')}. {case.get('procedural_posture','')}"
    out = {"case_id": case["case_id"]}

    if gt.get("deductive"):
        d = judge.deductive_check(memo, gt["deductive"], ctx)
        out["gate_pass"] = d["gate_pass"]
        out["predicted_disposition"] = d["predicted_disposition"]
        out["posture_framed_as_appeal"] = d["posture_framed_as_appeal"]
    checklist = (gt.get("inductive") or {}).get("checklist")
    if checklist:
        c = judge.checklist_match(memo, checklist)
        out["checklist_score"] = c["checklist_score"]
        out["contradicted"] = c["contradicted"]
        out["items"] = {k: v["status"] for k, v in c["items"].items()}
    return out


def summarize(rows: list[dict]) -> None:
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)

    print(f"\n{'label':<14} {'n':>3} {'gate pass':>10} {'checklist (all)':>16} {'checklist | GATE PASS':>23}")
    print("-" * 72)
    for label, rs in sorted(by_label.items()):
        gated = [r for r in rs if r.get("gate_pass")]
        def mean(xs, key):
            vals = [x[key] for x in xs if x.get(key) is not None]
            return sum(vals) / len(vals) if vals else None
        gp = mean(rs, "gate_pass")
        all_c = mean(rs, "checklist_score")
        cond_c = mean(gated, "checklist_score")
        f = lambda v, p=2: f"{v:.{p}f}" if isinstance(v, (int, float)) else "-"
        print(f"{label:<14} {len(rs):>3} {f(gp):>10} {f(all_c):>16} "
              f"{f(cond_c):>16} (n={len(gated)})")

    print("""
How to read the last column - it is the one that matters:
  It scores reasoning ONLY on memos that got the disposition right, where the
  label carries no information. If a trained checkpoint's gate pass rate rises
  while this column stays flat, the training improved label-picking and not
  reasoning - which is the motivating result for training on a reasoning
  reward instead.""")

    # which checklist items each label systematically misses
    item_stats = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for iid, status in (r.get("items") or {}).items():
            item_stats[(r["case_id"], iid)][r["label"]].append(status == "present")
    if item_stats:
        print("\nChecklist item presence by label (fraction PRESENT):")
        last = None
        for (cid, iid), labels in sorted(item_stats.items()):
            if cid != last:
                print(f"  {cid}"); last = cid
            cells = "  ".join(f"{lab}={sum(v)/len(v):.0%}" for lab, v in sorted(labels.items()))
            print(f"    {iid:<5} {cells}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memos", help='JSON: [{"case_id":..., "label":..., "memo":...}]')
    ap.add_argument("--from-history", action="store_true", help="score memos already in episodes.jsonl")
    ap.add_argument("--mode", default=None, help="with --from-history: filter by ablation mode")
    ap.add_argument("--cases", default="data/pilot_cases")
    a = ap.parse_args()

    cases = _load_cases(a.cases)
    records = []
    if a.memos:
        records = json.loads(Path(a.memos).read_text())
    elif a.from_history:
        from .history import load_history
        for e in load_history():
            if a.mode and e.get("mode") != a.mode:
                continue
            if e.get("final_answer") and e["case_id"] in cases:
                records.append({"case_id": e["case_id"], "label": e.get("mode", "baseline"),
                                "memo": e["final_answer"]})
    else:
        raise SystemExit("give --memos FILE or --from-history")

    records = [r for r in records if r["case_id"] in cases]
    if not records:
        raise SystemExit("no records matched a case in " + a.cases)

    print(f"Scoring {len(records)} memo(s) across {len({r['case_id'] for r in records})} case(s)... "
          f"~{len(records) * 2} judge calls")
    rows = []
    for r in records:
        s = score_memo(r["memo"], cases[r["case_id"]])
        s["label"] = r["label"]
        rows.append(s)
        print(f"  {r['label']:<12} {r['case_id'][:26]:<28} gate={'PASS' if s.get('gate_pass') else 'FAIL'}"
              f"  checklist={s.get('checklist_score')}"
              f"  contradicted={s.get('contradicted') or 'none'}")

    summarize(rows)
    out = Path("eval/history/conditional_scores.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
