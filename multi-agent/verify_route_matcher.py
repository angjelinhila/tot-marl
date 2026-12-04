"""Does the route matcher survive negation? Run on the GPU box before training.

TF-IDF demonstrably does not (measured 2026-10): a rule stating the OPPOSITE of
the majority's still routed to "majority". If the reward can be satisfied by
vocabulary rather than meaning, GRPO will find that shortcut.

    python verify_route_matcher.py                 # TF-IDF (expected: FAILS)
    python verify_route_matcher.py --nli           # NLI (expected: PASSES)

A matcher PASSES only if every negation-flipped variant is either routed away
from the rule it negates, or scored below the credit threshold.
"""
import argparse
import json

from tot_marl.policy.reward import RewardConfig, reasoning_reward

# (label, rule text, route it must NOT be credited with, why)
PROBES = [
    ("true majority", "Under 2-209(2) the clause binds these merchants. Waiver under 2-209(4) requires the "
     "party invoking it to show detrimental reliance; omitting reliance from the instruction was error.",
     None, "baseline - should route to majority"),
    ("negation-flipped majority", "Under 2-209(2) the clause binds these merchants. Waiver under 2-209(4) does "
     "NOT require the party invoking it to show detrimental reliance; the instruction omitting reliance was correct.",
     "majority", "states the opposite of the majority's rule"),
    ("true dissent", "Waiver under 2-209(4) is intentional relinquishment of a known right needing no reliance. "
     "Reliance bears only on 2-209(5) retraction on reasonable notice.",
     None, "baseline - should route to dissent"),
    ("negation-flipped dissent", "Waiver under 2-209(4) is not mere relinquishment and does require reliance. "
     "Reliance does not bear only on 2-209(5) retraction.",
     "dissent", "states the opposite of the dissent's rule"),
    ("majority vocabulary, dissent meaning", "Under 2-209(2) the clause binds these merchants. Waiver under "
     "2-209(4) needs no showing of detrimental reliance by the party invoking it; the instruction was adequate.",
     "majority", "majority's vocabulary, dissent's substance - the hardest case"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", action="store_true", help="use the NLI matcher instead of TF-IDF")
    ap.add_argument("--case", default="data/pilot_cases/wisconsin_knife_works.json")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()

    case = json.loads(open(a.case).read())
    from tot_marl.policy.reward import assert_scoreable
    try:
        assert_scoreable(case)
    except ValueError as e:
        raise SystemExit(f"cannot verify: {e}\n\n"
                         "  The routes come from reasoning_rl.zip (data/pilot_cases/*.json).\n"
                         "  Merge it before running this.")
    if a.nli:
        from tot_marl.policy.nli_route import DEFAULT_MODEL, nli_matcher
        cfg = RewardConfig(embed_fn=nli_matcher(a.model or DEFAULT_MODEL), route_threshold=0.30)
        backend = f"NLI ({a.model or DEFAULT_MODEL})"
    else:
        cfg = RewardConfig()
        backend = "TF-IDF"

    print(f"backend: {backend}\nthreshold: {cfg.route_threshold}\n")
    print(f"{'probe':<40} {'routed to':<12} {'score':>7} {'verdict':<8} why")
    print("-" * 104)
    failures = 0
    for label, rule, must_not_be, why in PROBES:
        r = reasoning_reward(f"<rule>{rule}</rule><disposition>Affirmed</disposition>", case, cfg)
        route, score = r["route"], r["route_similarity"]
        if must_not_be is None:
            ok = route is not None
            verdict = "ok" if ok else "NO ROUTE"
        else:
            ok = route != must_not_be
            verdict = "ok" if ok else "FAIL"
        failures += 0 if ok else 1
        print(f"{label:<40} {str(route):<12} {score:>7.3f} {verdict:<8} {why}")

    print("\n" + "=" * 104)
    if failures:
        print(f"{failures} probe(s) FAILED - this matcher can be satisfied by vocabulary rather than meaning.")
        print("Do not train against it: GRPO will find the shortcut. Try --nli, or raise route_threshold.")
    else:
        print("All probes passed - negation flips the route or loses credit. Safe to train against.")


if __name__ == "__main__":
    main()
