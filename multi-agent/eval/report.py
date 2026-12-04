"""Trend report over recorded episodes, baseline and ablations side by side.

    python -m eval.report
    python -m eval.report --case oller
    python -m eval.report --mode single_agent
    python -m eval.report --current        # only episodes from the current harness version
"""
import argparse

from .history import load_history
from .run_pilot import HARNESS_VERSION


def _g(d, *keys, default="-"):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def main(case_filter: str = None, mode_filter: str = None, current_only: bool = False) -> None:
    eps = load_history()
    if case_filter:
        eps = [e for e in eps if case_filter in e["case_id"]]
    if mode_filter:
        eps = [e for e in eps if e.get("mode") == mode_filter]
    if current_only:
        eps = [e for e in eps if _g(e, "config", "harness_version") == HARNESS_VERSION]
    if not eps:
        print("No matching episodes - run `python -m eval.run_all` first.")
        return

    hdr = (f"{'episode':<9} {'case':<26} {'mode':<13} {'hv':<4} {'calls':>5} {'prune':>6} "
           f"{'gini':>5} {'sBLEU':>6} {'theor':>6} {'coord':>6} {'gate':>5} {'abd':>5} {'route':<16}")
    print(hdr); print("-" * len(hdr))
    for e in eps:
        rs, cm = e["run_stats"], e["cooperation_metrics"]
        hv = _g(e, "config", "harness_version")
        hv = "cur" if hv == HARNESS_VERSION else ("old" if hv != "-" else "-")
        gate = {True: "PASS", False: "FAIL"}.get(_g(e, "deductive", "gate_pass"), "-")
        abd = _g(e, "abductive", "abductive_score")
        abd = f"{abd:.2f}" if isinstance(abd, (int, float)) else "-"
        print(f"{e['episode_id']:<9} {e['case_id'][:26]:<26} {e.get('mode','baseline'):<13} {hv:<4} "
              f"{str(rs['llm_call_count']):>5} {rs['num_branches_pruned']}/{rs['num_branches_final']:<4} "
              f"{cm['branch_support_gini']:>5.2f} {cm.get('self_bleu', float('nan')):>6.2f} "
              f"{str(_g(e, 'theories', 'distinct_theories')):>6} {str(_g(e, 'coordination', 'coordination_score')):>6} "
              f"{gate:>5} {abd:>5} {str(_g(e, 'abductive', 'route')):<16}")

    print("\nMeans by case x mode (n | calls | gate pass | abductive | route accord | checklist):")
    groups: dict = {}
    for e in eps:
        groups.setdefault((e["case_id"], e.get("mode", "baseline")), []).append(e)
    for (cid, mode), es in sorted(groups.items()):
        n = len(es)
        calls = sum(x["run_stats"]["llm_call_count"] or 0 for x in es) / n
        gates = [x["deductive"]["gate_pass"] for x in es if isinstance(x.get("deductive"), dict)]
        abds = [x["abductive"]["abductive_score"] for x in es if isinstance(x.get("abductive"), dict)]
        accords = [x["abductive"]["route_accords"] for x in es if isinstance(x.get("abductive"), dict)]
        chks = [x["checklist"]["checklist_score"] for x in es if isinstance(x.get("checklist"), dict)]
        g = f"{sum(gates)/len(gates):.0%}" if gates else "-"
        a = f"{sum(abds)/len(abds):.2f}" if abds else "-"
        r = f"{sum(accords)/len(accords):.0%}" if accords else "-"
        c = f"{sum(chks)/len(chks):.2f}" if chks else "-"
        print(f"  {cid[:26]:<26} {mode:<13} n={n:<2} {calls:5.1f} | {g:>5} | {a:>5} | {r:>5} | chk {c:>5}")
    if not current_only:
        print("\nTip: --current restricts to the present harness version so means never average across a fix.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=None)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--current", action="store_true")
    a = ap.parse_args()
    main(a.case, a.mode, a.current)
