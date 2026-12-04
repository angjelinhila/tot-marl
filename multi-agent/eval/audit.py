"""Tools for evaluating the judge itself.

    python -m eval.audit sheet 726425c0 cac5c7e2      # everything needed to verify a score, one screen per episode
    python -m eval.audit consistency 726425c0 --n 3    # re-judge the same memo N times; report agreement (no humans)

The sheet prints, for each episode: the court's rationale (and dissent), the
memo, and the judge's sub-scores, route, and error list - so every listed
error can be checked as a two-part claim ("the memo says X" / "the court said
Y") without opening three files.

The consistency check is the cheapest test of judge noise: same memo, same
reference, N independent judgements. Route agreement below ~2/3 or sub-score
spread above ~1 point means the judge is noisy and single scores should not
be trusted - average over N instead.
"""
import argparse
import statistics
from collections import Counter

from . import history as H


def _find(eids: list[str]) -> list[dict]:
    want = set(eids)
    return [e for e in H.load_history() if e["episode_id"] in want]


def sheet(eids: list[str]) -> None:
    for e in _find(eids):
        gt = e.get("ground_truth") or {}
        ind = gt.get("inductive") or {}
        a = e.get("abductive")
        print("=" * 100)
        print(f"{e['episode_id']}  {e['case_id']}  mode={e.get('mode')}  calls={e['run_stats']['llm_call_count']}")
        print("=" * 100)
        print("\n--- THE COURT'S REASONING (majority) ---\n" + ind.get("holding_rationale", "(none)"))
        if ind.get("contested"):
            print("\n--- DISSENT ---\n" + ind.get("contested_note", ""))
        print("\n--- MEMO ---\n" + (e.get("final_answer") or "(none)"))
        if a:
            print(f"\n--- JUDGE ---\nroute={a['route']}  doctrinal={a['doctrinal_match']}  coverage={a['issue_coverage']}  "
                  f"precedent={a['precedent_handling']}  abductive={a['abductive_score']}  errors={a['error_count']}")
            for i, err in enumerate(a["legal_errors"], 1):
                print(f"  [{i}] {err}")
            print("\nrationale: " + a.get("rationale", ""))
        else:
            print("\n--- JUDGE --- (not scored; run `python -m eval.rescore`)")
        print()


def consistency(eid: str, n: int = 3, judge_fn=None) -> dict:
    """Re-judge one memo n times. Returns agreement statistics."""
    if judge_fn is None:
        from .judge import rationale_match as judge_fn
    eps = _find([eid])
    if not eps:
        raise SystemExit(f"episode {eid} not found")
    e = eps[0]
    gt = e["ground_truth"]
    ctx = (gt.get("deductive") or {}).get("procedural_posture", "")
    runs = [judge_fn(e["final_answer"], gt["inductive"], gt.get("citations", []), ctx) for _ in range(n)]

    routes = Counter(r["route"] for r in runs)
    top_route, top_count = routes.most_common(1)[0]
    def spread(key):
        vals = [r[key] for r in runs]
        return max(vals) - min(vals)
    out = {
        "episode_id": eid, "n": n,
        "routes": dict(routes), "route_agreement": round(top_count / n, 2),
        "doctrinal_spread": spread("doctrinal_match"),
        "coverage_spread": spread("issue_coverage"),
        "precedent_spread": spread("precedent_handling"),
        "abductive_mean": round(statistics.mean(r["abductive_score"] for r in runs), 3),
        "abductive_stdev": round(statistics.pstdev(r["abductive_score"] for r in runs), 3),
        "error_counts": [r["error_count"] for r in runs],
        "noisy": top_count / n < 2 / 3 or max(spread("doctrinal_match"), spread("issue_coverage"), spread("precedent_handling")) > 1,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("sheet"); p1.add_argument("episode_ids", nargs="+")
    p2 = sub.add_parser("consistency"); p2.add_argument("episode_id"); p2.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "sheet":
        sheet(a.episode_ids)
    else:
        r = consistency(a.episode_id, a.n)
        for k, v in r.items():
            print(f"{k:<18} {v}")
        print("\nVerdict:", "NOISY - average over N before trusting any single score" if r["noisy"] else "stable at this n")


if __name__ == "__main__":
    main()
