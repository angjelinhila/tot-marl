"""Run every case in data/pilot_cases/ and record an episode for each.

    python -m eval.run_all                              # baseline, no judge
    python -m eval.run_all --judge                      # + coordination score, theory count, deductive gate (3 extra calls/case)
    python -m eval.run_all --mode single_agent --judge  # the redundancy test
    python -m eval.run_all --mode auto_advance
    python -m eval.run_all --skip-synthetic             # only cases with ground truth

Modes are the ablations in eval/ablations.py. Every run records its mode, so
`python -m eval.report` can line baseline and ablations up per case.
"""
import argparse
import json
import traceback
from pathlib import Path

from .ablations import MODES, run_case
from .history import record_episode
from .run_pilot import _config_snapshot, _load_ground_truth, load_case

DEFAULT_DIR = "data/pilot_cases"


def _judge_all(result: dict, ground_truth, case_meta: dict) -> dict:
    """Three judge calls. Imported lazily so a run without --judge never touches it."""
    from . import judge as J
    extra: dict = {}
    episode_view = {"shared_facts": result["shared_facts"], "branches": result["branches"], "rollout_log": result["rollout_log"]}
    if result["branches"]:  # single_agent has none; coordination is undefined for it
        extra["coordination"] = J.coordination_score(episode_view)
        extra["theories"] = J.distinct_theories(result["branches"])
    ctx = f"{case_meta.get('jurisdiction', '')}. {case_meta.get('procedural_posture', '')}"
    if ground_truth and "deductive" in ground_truth:
        extra["deductive"] = J.deductive_check(result["final_answer"], ground_truth["deductive"], ctx)
    if ground_truth and "inductive" in ground_truth:
        extra["abductive"] = J.rationale_match(result["final_answer"], ground_truth["inductive"], ground_truth.get("citations", []), ctx)
        if ground_truth["inductive"].get("checklist"):
            extra["checklist"] = J.checklist_match(result["final_answer"], ground_truth["inductive"]["checklist"])
    return extra


def main(cases_dir: str = DEFAULT_DIR, mode: str = "baseline", judge: bool = False, skip_synthetic: bool = False, repeat: int = 1) -> list[dict]:
    case_paths = sorted(Path(cases_dir).glob("*.json"))
    if skip_synthetic:
        case_paths = [p for p in case_paths if _load_ground_truth(str(p)) is not None]
    if not case_paths:
        print(f"No case files found in {cases_dir}")
        return []

    config = _config_snapshot()
    results = []
    print(f"Running {len(case_paths)} case(s) from {cases_dir}  |  mode={mode}  judge={'on' if judge else 'off'}  repeat={repeat}\n")

    for path in case_paths * repeat:
        print(f"--- {path.name} ---")
        case_meta = json.loads(path.read_text())
        try:
            result = run_case(load_case(str(path)), mode=mode)
            gt = _load_ground_truth(str(path))
            extra = _judge_all(result, gt, case_meta) if judge else {}
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            print(traceback.format_exc())
            results.append({"case_path": str(path), "error": str(e)})
            continue

        episode = record_episode(case_id=result["case_id"], result=result, config=config, mode=mode, ground_truth=gt, extra_metrics=extra)
        rs, cm = episode["run_stats"], episode["cooperation_metrics"]
        print(f"  episode:   {episode['episode_id']}   mode={mode}")
        print(f"  calls:     {rs['llm_call_count']}   pruned/final: {rs['num_branches_pruned']}/{rs['num_branches_final']}")
        print(f"  gini:      {cm['branch_support_gini']:.2f}   self_bleu: {cm['self_bleu']:.2f}   distinct_2: {cm['distinct_2']:.2f}")
        if "coordination" in extra:
            c = extra["coordination"]
            print(f"  coord:     comm {c['communication_score']}/5  plan {c['planning_score']}/5  -> {c['coordination_score']}")
        if "theories" in extra:
            t = extra["theories"]
            print(f"  theories:  {t['distinct_theories']} distinct of {t['n_branches']} branches  groups={t['theory_groups']}")
        if "abductive" in extra:
            a_ = extra["abductive"]
            print(f"  abductive: route={a_['route']}  doct {a_['doctrinal_match']}/5  cov {a_['issue_coverage']}/5  prec {a_['precedent_handling']}/5  -> {a_['abductive_score']:.2f}  errors={a_['error_count']}")
        if "checklist" in extra:
            c_ = extra["checklist"]
            print(f"  checklist: {c_['satisfied_slots']}/{c_['required_slots']} required points present -> {c_['checklist_score']:.2f}  contradicted={c_['contradicted'] or 'none'}")
        if "deductive" in extra:
            d = extra["deductive"]
            print(f"  gate:      disposition {d['predicted_disposition']} vs {d['gt_disposition']} ({'OK' if d['disposition_match'] else 'MISS'})"
                  f"  party {d['predicted_party']} vs {d['gt_party']} ({'OK' if d['party_match'] else 'MISS'})"
                  f"  appeal-framed={d['posture_framed_as_appeal']}  -> gate {'PASS' if d['gate_pass'] else 'FAIL'}")
        print(f"  answer:    {result['final_answer'][:140]}{'...' if len(result['final_answer']) > 140 else ''}\n")
        results.append(episode)

    ok = [r for r in results if "error" not in r]
    print(f"Done: {len(ok)} succeeded, {len(results) - len(ok)} failed out of {len(case_paths) * repeat} run(s).  Run `python -m eval.report` for the table.")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=DEFAULT_DIR)
    ap.add_argument("--mode", default="baseline", choices=MODES)
    ap.add_argument("--judge", action="store_true", help="also run the LLM-judge metrics (3 extra calls per case)")
    ap.add_argument("--skip-synthetic", action="store_true", help="only cases with ground truth")
    ap.add_argument("--repeat", type=int, default=1, help="run each case N times (for variance; n=1 is anecdote)")
    a = ap.parse_args()
    main(a.cases, a.mode, a.judge, a.skip_synthetic, a.repeat)
