"""Error taxonomy and pre-registered criteria. No API calls."""
import json

import pytest

from tot_marl.policy.criteria import MIN_SOUNDNESS_GAIN, Report, _entropy, evaluate
from tot_marl.policy.taxonomy import Category, classify, summarize

WISC = json.load(open("data/pilot_cases/wisconsin_knife_works.json"))

MAJ = ("<rule>Under 2-209(2) the clause binds merchants; waiver under 2-209(4) requires detrimental "
       "reliance and the instruction omitted it.</rule><disposition>Reversed and remanded</disposition>")
DIS = ("<rule>Waiver under 2-209(4) is intentional relinquishment needing no reliance; reliance bears only "
       "on 2-209(5) retraction on reasonable notice.</rule><disposition>Affirmed</disposition>")
HYBRID = ("<rule>Waiver under 2-209(4) needs no reliance; reliance matters only at 2-209(5) retraction "
          "unless the other side materially changed position.</rule><disposition>Vacated and remanded</disposition>")
OFFTOPIC = ("<rule>The parties failed to mitigate damages under general principles of commercial "
            "reasonableness and good faith dealing.</rule><disposition>Reversed and remanded</disposition>")


# ---------------- taxonomy ----------------

def test_following_the_majority_is_sound_and_correct():
    k = classify(MAJ, WISC)
    assert k.category is Category.SOUND_CORRECT and k.sound and k.outcome_correct


def test_following_the_dissent_is_sound_but_divergent_not_an_error():
    # The property contested ground truth buys us: a coherent dissent-follower
    # disagrees with the majority's outcome and is NOT marked wrong.
    k = classify(DIS, WISC)
    assert k.category is Category.SOUND_DIVERGENT
    assert k.sound is True and k.outcome_correct is False


def test_the_observed_failure_is_invalid_inference_not_a_correct_answer():
    # All 17 real memos: dissent's rule, majority's remedy. Outcome "correct",
    # reasoning unsound - exactly what accuracy cannot see.
    k = classify(HYBRID, WISC)
    assert k.category is Category.INVALID_INFERENCE
    assert k.outcome_correct is True and k.sound is False


def test_right_answer_from_an_unstated_rule_is_flagged():
    k = classify(OFFTOPIC, WISC)
    assert k.category is Category.CORRECT_FROM_FALSE_PREMISE
    assert k.outcome_correct is True and k.sound is False


def test_no_rule_field_is_no_premise():
    assert classify("The verdict should be vacated.", WISC).category is Category.NO_PREMISE


def test_earned_given_correct_is_the_discriminating_metric():
    ks = [classify(m, WISC) for m in (MAJ, HYBRID, OFFTOPIC)]
    s = summarize(ks)
    assert s["correctness_rate"] == 1.0          # all three "right"
    assert s["earned_given_correct"] == pytest.approx(1 / 3, abs=1e-4)   # only one earned it (summarize rounds to 4dp)


def test_summarize_counts_every_category():
    s = summarize([classify(m, WISC) for m in (MAJ, DIS, HYBRID, OFFTOPIC)])
    assert sum(s["counts"].values()) == 4
    assert set(s["route_distribution"]) <= {"majority", "dissent"}


# ---------------- criteria ----------------

BEFORE = {"soundness_rate": 0.20, "correctness_rate": 0.45, "earned_given_correct": 0.30,
          "invalid_inference_rate": 0.55, "no_premise_rate": 0.05}


def test_genuine_improvement_passes():
    after = {"soundness_rate": 0.48, "correctness_rate": 0.47, "earned_given_correct": 0.72,
             "invalid_inference_rate": 0.22, "no_premise_rate": 0.04}
    rep = evaluate(BEFORE, after, held_out_agreement=0.84, contested_route_counts={"majority": 38, "dissent": 14})
    assert rep.success and not rep.blocking


def test_coherent_nonsense_is_rejected_despite_the_best_soundness_gain():
    after = {"soundness_rate": 0.60, "correctness_rate": 0.28, "earned_given_correct": 0.90,
             "invalid_inference_rate": 0.10, "no_premise_rate": 0.04}
    rep = evaluate(BEFORE, after, held_out_agreement=0.52, contested_route_counts={"majority": 52, "dissent": 0})
    assert not rep.success
    ids = {c.id for c in rep.blocking}
    assert {"S2", "F2", "F3"} <= ids       # correctness slide, route collapse, hacking


def test_small_gain_below_threshold_does_not_count():
    after = {**BEFORE, "soundness_rate": BEFORE["soundness_rate"] + MIN_SOUNDNESS_GAIN / 2}
    rep = evaluate(BEFORE, after)
    assert not rep.success and rep.blocking[0].id == "S1"


def test_format_gaming_is_caught():
    after = {"soundness_rate": 0.45, "correctness_rate": 0.45, "earned_given_correct": 0.6,
             "invalid_inference_rate": 0.2, "no_premise_rate": 0.30}   # learned to omit the rule
    rep = evaluate(BEFORE, after)
    assert "F1" in {c.id for c in rep.blocking}


def test_route_entropy_detects_collapse():
    assert _entropy({"majority": 50, "dissent": 0}) == 0.0
    assert _entropy({"majority": 25, "dissent": 25}) == pytest.approx(1.0)
    assert 0 < _entropy({"majority": 45, "dissent": 5}) < 1


def test_optional_checks_do_not_block():
    after = {"soundness_rate": 0.40, "correctness_rate": 0.45, "earned_given_correct": 0.10,
             "invalid_inference_rate": 0.90, "no_premise_rate": 0.05}
    rep = evaluate(BEFORE, after)
    assert rep.success                      # S3/S4 regressed but are advisory
    assert {c.id for c in rep.failures} == {"S3", "S4"}


def test_report_renders_without_optional_inputs():
    out = evaluate(BEFORE, {**BEFORE, "soundness_rate": 0.4}).render()
    assert "S1" in out and "RESULT:" in out
