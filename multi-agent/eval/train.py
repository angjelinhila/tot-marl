"""Train pi_phi with GRPO and record a learning curve on BOTH evaluation points.

    python -m eval.train --simulate --iters 60            # free: validates the optimizer against a known optimum
    python -m eval.train --iters 10 --group 4             # real: costs API calls (see the estimate it prints)
    python -m eval.train --simulate --iters 60 --cases data/pilot_cases

Each iteration: for every case, sample `group` configurations from the current
policy, run them, compute R = 1[gate] x (checklist - lambda*calls), and take one
GRPO step on the group-relative advantages. Per iteration we log the task axis
(reward, gate pass rate, checklist) and the cooperation axis (coordination
score, distinct theories, source Gini) plus the policy's own behaviour
(decomposition rate, greedy action per case) - so "progressive change on both
evaluation points" is a table, not an assertion.

Curves go to eval/history/training/<run_id>.json and print as a table.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from tot_marl.policy.actions import ACTION_NAMES, ACTIONS
from tot_marl.policy.grpo import Rollout, grpo_step
from tot_marl.policy.learned import LinearSoftmaxPolicy

from .run_pilot import load_case

CURVE_DIR = Path(__file__).parent / "history" / "training"


def _load_cases(cases_dir: str, require_ground_truth: bool):
    cases, metas = [], {}
    for p in sorted(Path(cases_dir).glob("*.json")):
        meta = json.loads(p.read_text())
        if require_ground_truth and not (meta.get("ground_truth") or {}).get("deductive"):
            continue
        cases.append(load_case(str(p)))
        metas[meta["case_id"]] = meta
    return cases, metas


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def train(cases, env, iters: int = 50, group: int = 4, lr: float = 0.5, entropy: float = 0.01,
          seed: int = 0, log_every: int = 5, optimal_fn=None) -> dict:
    policy = LinearSoftmaxPolicy(seed=seed).fit_scaler(cases)
    curve = []

    for it in range(1, iters + 1):
        groups, results = [], []
        for case in cases:
            rollouts = []
            for _ in range(group):
                a, x = policy.sample(case)
                res = env.run(case, a, x)
                rollouts.append(Rollout(x=x, action=a, reward=res.reward))
                results.append((a, res))
            groups.append(rollouts)

        stats = grpo_step(policy, groups, lr=lr, entropy_coef=entropy)

        greedy = {}
        agree = []
        for case in cases:
            a, x = policy.greedy(case)
            greedy[case["case_id"]] = ACTION_NAMES[a]
            if optimal_fn is not None:
                agree.append(a == optimal_fn(x))

        decomposed = [r for _, r in results if r.decomposed]
        row = {
            "iter": it,
            # --- task axis (evaluation point 1) ---
            "reward": _mean([r.reward for _, r in results]),
            "gate_pass_rate": _mean([1.0 if r.gate_pass else 0.0 for _, r in results]),
            "checklist": _mean([r.checklist_score for _, r in results]),
            "calls": _mean([float(r.calls) for _, r in results]),
            # --- cooperation axis (evaluation point 2); only defined when decomposing ---
            "coordination": _mean([r.coordination_score for r in decomposed]),
            "distinct_theories": _mean([float(r.distinct_theories) for r in decomposed if r.distinct_theories is not None]),
            "source_gini": _mean([r.source_gini for r in decomposed]),
            # --- policy behaviour ---
            "decompose_rate": _mean([1.0 if r.decomposed else 0.0 for _, r in results]),
            "greedy": greedy,
            "grad_norm": round(stats["grad_norm"], 5),
        }
        if optimal_fn is not None:
            row["greedy_matches_known_optimum"] = _mean([1.0 if a else 0.0 for a in agree])
        curve.append(row)

        if it % log_every == 0 or it == 1:
            extra = f"  opt_match={row.get('greedy_matches_known_optimum')}" if optimal_fn else ""
            print(f"  iter {it:>3}  R={row['reward']}  gate={row['gate_pass_rate']}  chk={row['checklist']}  "
                  f"calls={row['calls']}  decomp={row['decompose_rate']}  coord={row['coordination']}{extra}")

    return {"curve": curve, "policy": policy}


def print_curve(curve: list[dict], every: int = 10) -> None:
    hdr = (f"{'iter':>5} | {'reward':>7} {'gate':>6} {'chk':>6} {'calls':>6} | "
           f"{'coord':>6} {'theor':>6} {'gini':>6} | {'decomp':>7}")
    print("\n" + hdr); print("-" * len(hdr))
    for r in curve:
        if r["iter"] % every and r["iter"] not in (1, curve[-1]["iter"]):
            continue
        def f(v, w=6, p=2):
            return f"{v:>{w}.{p}f}" if isinstance(v, (int, float)) else f"{'-':>{w}}"
        print(f"{r['iter']:>5} | {f(r['reward'],7,3)} {f(r['gate_pass_rate'])} {f(r['checklist'])} {f(r['calls'],6,1)} | "
              f"{f(r['coordination'])} {f(r['distinct_theories'])} {f(r['source_gini'])} | {f(r['decompose_rate'],7)}")
    first, last = curve[0], curve[-1]
    print("\nFirst -> last:")
    for k in ("reward", "gate_pass_rate", "checklist", "calls", "coordination", "distinct_theories", "source_gini", "decompose_rate"):
        print(f"  {k:<20} {first.get(k)}  ->  {last.get(k)}")
    print(f"\nFinal greedy policy: {last['greedy']}")
    if "greedy_matches_known_optimum" in last:
        print(f"Greedy matches the planted optimum: {last['greedy_matches_known_optimum']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true", help="planted-optimum simulator: free, validates the optimizer")
    ap.add_argument("--cases", default="data/pilot_cases")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--group", type=int, default=4, help="rollouts sampled per case per iteration (GRPO group size)")
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cases, metas = _load_cases(a.cases, require_ground_truth=not a.simulate)
    if not cases:
        raise SystemExit(f"no usable cases in {a.cases}")
    print(f"{len(cases)} case(s): {[c['case_id'] for c in cases]}")

    if a.simulate:
        from .environments import SimulatedEnvironment
        env = SimulatedEnvironment(seed=a.seed)
        optimal_fn = env.optimal_action
        print("SIMULATED environment - reward is a known function with a contextual optimum. No API calls.\n")
    else:
        from .environments import RealEnvironment
        env = RealEnvironment(metas, judge=True)
        optimal_fn = None
        est = len(cases) * a.group * a.iters
        print(f"REAL environment. ~{est} pipeline rollouts + ~{est * 3} judge calls. "
              f"Rough cost at $0.05/rollout: ${est * 0.05 + est * 3 * 0.01:.2f}. Ctrl-C to abort.\n")
        time.sleep(3)

    out = train(cases, env, iters=a.iters, group=a.group, lr=a.lr, entropy=a.entropy, seed=a.seed, optimal_fn=optimal_fn)
    print_curve(out["curve"])

    run_id = f"{'sim' if a.simulate else 'real'}-{int(time.time())}"
    CURVE_DIR.mkdir(parents=True, exist_ok=True)
    (CURVE_DIR / f"{run_id}.json").write_text(json.dumps({
        "run_id": run_id, "simulate": a.simulate, "iters": a.iters, "group": a.group,
        "lr": a.lr, "entropy": a.entropy, "seed": a.seed,
        "cases": [c["case_id"] for c in cases], "curve": out["curve"],
    }, indent=2))
    out["policy"].save(CURVE_DIR / f"{run_id}-policy.json")
    print(f"\nCurve -> eval/history/training/{run_id}.json\nPolicy -> eval/history/training/{run_id}-policy.json")


if __name__ == "__main__":
    main()
