"""Programmatic reasoning reward: parsing, route discrimination, coherence,
and the properties GRPO needs. No API calls, no judge, no network."""
import json

import pytest

from tot_marl.policy.reward import (RewardConfig, matches_actual_outcome, normalize_disposition,
                                    parse_completion, reasoning_reward, reward_fn)

WISC = json.load(open("data/pilot_cases/wisconsin_knife_works.json"))
OLLER = json.load(open("data/pilot_cases/oller_v_doordash.json"))

MAJ = ("<rule>Under 2-209(2) the no-oral-modification clause binds these merchants. Conduct may work a "
       "waiver under 2-209(4), but the party claiming waiver must prove detrimental reliance; omitting "
       "reliance from the instruction was error.</rule><disposition>Reversed and remanded</disposition>")
DIS = ("<rule>Waiver under 2-209(4) is intentional relinquishment of a known right and needs no reliance. "
       "Reliance bears only on 2-209(5) retraction on reasonable notice.</rule><disposition>Affirmed</disposition>")
HYBRID = ("<rule>Waiver under 2-209(4) needs no reliance; reliance matters only at 2-209(5) retraction "
          "unless the other side materially changed position.</rule><disposition>Vacated and remanded for a "
          "new trial</disposition>")


# ---------------- parsing ----------------

def test_disposition_normalisation_buckets_synonyms():
    assert normalize_disposition("Vacated and remanded for a new trial") == "set_aside"
    assert normalize_disposition("Reversed") == "set_aside"
    assert normalize_disposition("Affirmed") == "stands"
    assert normalize_disposition("") == "unclear"


def test_a_gestured_rule_does_not_count_as_a_rule():
    assert parse_completion("<rule>UCC applies</rule><disposition>Affirmed</disposition>")["has_rule"] is False
    assert parse_completion(MAJ)["has_rule"] is True


def test_missing_fields_score_zero():
    r = reasoning_reward("The verdict should be vacated.", WISC)
    assert r["reward"] == 0.0 and r["route"] is None


# ---------------- route discrimination (the load-bearing property) ----------------

def test_each_judges_route_is_identified_correctly():
    assert reasoning_reward(MAJ, WISC)["route"] == "majority"
    assert reasoning_reward(DIS, WISC)["route"] == "dissent"


def test_following_either_judge_coherently_earns_high_reward():
    # The point of contested ground truth: we never adjudicate who was right.
    for memo in (MAJ, DIS):
        r = reasoning_reward(memo, WISC)
        assert r["coherent"] is True and r["reward"] > 0.7


def test_the_observed_failure_mode_is_penalised():
    # Dissent's rule + majority's remedy - what all 17 real memos did.
    r = reasoning_reward(HYBRID, WISC)
    assert r["route"] == "dissent"
    assert r["coherent"] is False
    assert r["reward"] < reasoning_reward(DIS, WISC)["reward"] / 2


def test_offtopic_rule_credits_format_only():
    r = reasoning_reward("<rule>The parties failed to mitigate damages under general commercial "
                         "reasonableness principles.</rule><disposition>Affirmed</disposition>", WISC)
    assert r["route"] is None and 0 < r["reward"] <= RewardConfig().w_format


# ---------------- uncontested case: coherence subsumes the outcome gate ----------------

def test_uncontested_case_forces_the_real_outcome():
    good = ("<rule>Duty is a question of law decided de novo under the Webb three-factor test; Williams is a "
            "fact-specific application, not a categorical rule, and a company that incentivises app use while "
            "driving owes a duty.</rule><disposition>Reversed and remanded</disposition>")
    bad = good.replace("<disposition>Reversed and remanded</disposition>", "<disposition>Affirmed</disposition>")
    assert reasoning_reward(good, OLLER)["coherent"] is True
    assert reasoning_reward(bad, OLLER)["coherent"] is False


# ---------------- properties GRPO depends on ----------------

def test_reward_is_graded_not_binary_so_groups_have_variance():
    rs = [reasoning_reward(m, WISC)["reward"] for m in (MAJ, DIS, HYBRID, "no fields")]
    assert len(set(rs)) == len(rs)          # every case distinguishable
    assert max(rs) <= 1.0 and min(rs) >= 0.0


def test_reward_fn_batch_signature_for_trl():
    out = reward_fn([MAJ, DIS, HYBRID], WISC)
    assert len(out) == 3 and all(isinstance(x, float) for x in out)


def test_case_without_routes_scores_zero_rather_than_crashing():
    assert reasoning_reward(MAJ, {"case_id": "x", "ground_truth": {}})["reward"] == 0.0


# ---------------- the deductive metric stays separate ----------------

def test_actual_outcome_is_reported_but_not_rewarded():
    # A coherent dissent-follower disagrees with the real outcome and must NOT
    # be penalised by the reward - it is recorded by the side metric instead.
    assert reasoning_reward(DIS, WISC)["coherent"] is True
    assert matches_actual_outcome(DIS, WISC) is False
    assert matches_actual_outcome(MAJ, WISC) is True


def test_custom_embedding_backend_is_honoured():
    import numpy as np
    cfg = RewardConfig(embed_fn=lambda c, refs: np.array([0.9, 0.1]))
    r = reasoning_reward(MAJ, WISC, cfg)
    assert r["route"] == "majority" and r["route_score"] == 1.0


# ---------------- negation: the TF-IDF failure, documented as a test ----------------

NEG_MAJ = ("<rule>Under 2-209(2) the clause binds these merchants. Waiver under 2-209(4) does NOT require the "
           "party invoking it to show detrimental reliance; the instruction omitting reliance was correct."
           "</rule><disposition>Affirmed</disposition>")


def test_tfidf_backend_is_negation_blind_known_limitation():
    """Pins the measured weakness (2026-10) so it cannot regress silently and so
    anyone reading the suite knows TF-IDF must not be the training backend."""
    r = reasoning_reward(NEG_MAJ, WISC)
    assert r["route"] == "majority"      # WRONG: it states the opposite of the majority's rule


def test_nli_style_matcher_routes_negation_away():
    """What a correct backend must do. Simulates NLI output (entail - contradict):
    a negation-flipped rule CONTRADICTS its reference, so the score goes negative
    and is clipped to zero rather than scoring high on shared vocabulary."""
    import numpy as np
    cfg = RewardConfig(embed_fn=lambda cand, refs: np.array([0.0, 0.0]), route_threshold=0.30)
    r = reasoning_reward(NEG_MAJ, WISC, cfg)
    assert r["route"] is None
    assert r["reward"] <= RewardConfig().w_format


def test_verification_script_probes_cover_both_routes():
    from verify_route_matcher import PROBES
    negated = [p for p in PROBES if p[2] is not None]
    assert {p[2] for p in negated} == {"majority", "dissent"}
    assert len(PROBES) >= 5


# ---------------- missing data must not look like bad reasoning ----------------

def test_case_without_routes_reports_an_error_not_a_silent_zero():
    from tot_marl.policy.reward import assert_scoreable
    bare = {"case_id": "bare", "ground_truth": {}}
    r = reasoning_reward(MAJ, bare)
    assert r["reward"] == 0.0
    assert r["error"] and "no ground_truth.routes" in r["error"]
    with pytest.raises(ValueError, match="no ground_truth.routes"):
        assert_scoreable(bare)


def test_assert_scoreable_catches_malformed_routes():
    from tot_marl.policy.reward import assert_scoreable
    with pytest.raises(ValueError, match="missing"):
        assert_scoreable({"case_id": "x", "ground_truth": {"routes": [{"id": "majority", "rule": "x " * 20}]}})
    with pytest.raises(ValueError, match="fewer than 15 words"):
        assert_scoreable({"case_id": "x", "ground_truth": {"routes": [
            {"id": "majority", "rule": "waiver requires reliance", "entailed_disposition": "set_aside"}]}})


def test_assert_scoreable_accepts_the_real_cases():
    from tot_marl.policy.reward import assert_scoreable
    assert_scoreable(WISC)
    assert_scoreable(OLLER)
