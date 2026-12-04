"""Score recorded episodes with the abductive judge, retroactively.

Every episode already stores the memo (final_answer) and the case's ground
truth, so the comparison the gate cannot make - is the REASONING as good as
the court's, across every ablation mode including single_agent - can be made
without re-running a single pipeline call. One judge call per episode.

    python -m eval.rescore                 # score every episode that lacks an 'abductive' entry
    python -m eval.rescore --force         # re-score everything
    python -m eval.rescore --mode single_agent
    python -m eval.rescore --case oller

Writes the results back into eval/history/episodes.jsonl under "abductive"
(atomic rewrite), then prints the cross-mode comparison.
"""
import argparse
import json
import os
import tempfile
from pathlib import Path

from . import history as H


def _case_context(ep: dict) -> str:
    gt = ep.get("ground_truth") or {}
    ded = gt.get("deductive") or {}
    return ded.get("procedural_posture", "")


def _current_checklists(cases_dir: str = "data/pilot_cases") -> dict:
    """case_id -> checklist, read from the case files as they are NOW. Episodes
    recorded before a checklist existed still get scored against it."""
    out = {}
    for p in Path(cases_dir).glob("*.json"):
        d = json.loads(p.read_text())
        cl = ((d.get("ground_truth") or {}).get("inductive") or {}).get("checklist")
        if cl:
            out[d["case_id"]] = cl
    return out


def rescore(force: bool = False, mode: str = None, case: str = None, judge_fn=None, checklist_fn=None,
            cases_dir: str = "data/pilot_cases") -> list[dict]:
    """Returns the episodes that were (re)scored. judge fns are injectable for tests."""
    if judge_fn is None:
        from .judge import rationale_match as judge_fn
    if checklist_fn is None:
        from .judge import checklist_match as checklist_fn
    checklists = _current_checklists(cases_dir)
    episodes = H.load_history()
    scored = []
    for ep in episodes:
        if mode and ep.get("mode") != mode:
            continue
        if case and case not in ep["case_id"]:
            continue
        gt = ep.get("ground_truth") or {}
        if not ep.get("final_answer") or "inductive" not in gt:
            continue
        did = False
        if "abductive" not in ep or force:
            ep["abductive"] = judge_fn(ep["final_answer"], gt["inductive"], gt.get("citations", []), _case_context(ep))
            did = True
        cl = checklists.get(ep["case_id"])
        if cl and ("checklist" not in ep or force):
            ep["checklist"] = checklist_fn(ep["final_answer"], cl)
            did = True
        if did:
            scored.append(ep)

    if scored:
        _rewrite_history(episodes)
    return scored


def _rewrite_history(episodes: list[dict]) -> None:
    path = Path(H.HISTORY_PATH)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".jsonl.tmp")
    with os.fdopen(fd, "w") as f:
        for ep in episodes:
            f.write(json.dumps(ep) + "\n")
    os.replace(tmp, path)


def summarize(episodes: list[dict]) -> None:
    rows = [e for e in episodes if isinstance(e.get("abductive"), dict)]
    if not rows:
        print("No abductive scores recorded yet.")
        return
    print(f"\n{'episode':<9} {'case':<28} {'mode':<13} {'route':<17} {'doct':>4} {'cov':>4} {'prec':>4} {'abd':>5} {'errs':>4} {'chk':>5} {'contra':<12}")
    print("-" * 118)
    for e in rows:
        a = e["abductive"]; c = e.get("checklist") or {}
        chk = f"{c['checklist_score']:.2f}" if c else "-"
        contra = ",".join(c.get("contradicted", [])) or "-"
        print(f"{e['episode_id']:<9} {e['case_id'][:28]:<28} {e.get('mode','baseline'):<13} {a['route']:<17} "
              f"{a['doctrinal_match']:>4} {a['issue_coverage']:>4} {a['precedent_handling']:>4} {a['abductive_score']:>5.2f} {a['error_count']:>4} {chk:>5} {contra:<12}")

    print("\nBy case x mode  (abductive = free-form judge, 0-1 | checklist = fraction of required points present | contradictions = real errors):")
    groups: dict = {}
    for e in rows:
        groups.setdefault((e["case_id"], e.get("mode", "baseline")), []).append(e)
    for (cid, mode), es in sorted(groups.items()):
        n = len(es)
        mean = sum(x["abductive"]["abductive_score"] for x in es) / n
        chks = [x["checklist"]["checklist_score"] for x in es if x.get("checklist")]
        contras = sum(len(x["checklist"].get("contradicted", [])) for x in es if x.get("checklist"))
        chk = f"{sum(chks)/len(chks):.2f}" if chks else "-"
        print(f"  {cid[:28]:<28} {mode:<13} n={n:<2} abductive={mean:.2f}  checklist={chk:>5}  contradictions={contras}")

    # per-item presence across modes: WHICH points does each mode tend to miss?
    print("\nChecklist item presence by mode (fraction of memos with the item PRESENT):")
    per: dict = {}
    for e in rows:
        c = e.get("checklist")
        if not c:
            continue
        for iid, it in c["items"].items():
            per.setdefault((e["case_id"], iid), {}).setdefault(e.get("mode", "baseline"), []).append(it["status"] == "present")
    last_case = None
    for (cid, iid), modes in sorted(per.items()):
        if cid != last_case:
            print(f"  {cid}"); last_case = cid
        cells = "  ".join(f"{m}={sum(v)/len(v):.0%}" for m, v in sorted(modes.items()))
        print(f"    {iid:<4} {cells}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--mode", default=None)
    ap.add_argument("--case", default=None)
    a = ap.parse_args()
    scored = rescore(force=a.force, mode=a.mode, case=a.case)
    print(f"Scored {len(scored)} episode(s).")
    summarize(H.load_history())


if __name__ == "__main__":
    main()
