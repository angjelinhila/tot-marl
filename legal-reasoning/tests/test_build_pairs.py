"""Pair construction policy. No network."""
import random

from tools.build_pairs import build, pick_rejected

INST = {"h1": {"id": "h1", "task": "hearsay", "text": "x", "answer": "Yes", "slice": "Standard hearsay",
               "gold_elements": {"statement": True, "out_of_court": True, "for_truth": True},
               "elements": ["statement", "out_of_court", "for_truth"], "element_questions": {}}}


def rec(iid, comp, sound, disp, els, cat):
    return {"id": iid, "completion": comp, "sound": sound, "disposition": disp, "elements": els, "category": cat}


E = {"statement": True, "out_of_court": True, "for_truth": True}
E2 = {"statement": True, "out_of_court": True, "for_truth": False}


def test_minimal_pair_preferred_same_verdict_different_elements():
    chosen = rec("h1", "good", True, "Yes", E, "sound_correct")
    unsound = [rec("h1", "wrong-verdict", False, "No", E, "invalid_inference"),
               rec("h1", "wrong-element", False, "Yes", E2, "correct_from_false_premise")]
    rj = pick_rejected(chosen, unsound, random.Random(0))
    assert rj["completion"] == "wrong-element"          # same verdict, different path


def test_no_premise_is_never_the_rejected_member():
    chosen = rec("h1", "good", True, "Yes", E, "sound_correct")
    assert pick_rejected(chosen, [rec("h1", "blank", False, "", {}, "no_premise")], random.Random(0)) is None


def test_build_yields_sft_and_pairs_only_where_informative():
    recs = [rec("h1", "good", True, "Yes", E, "sound_correct"),
            rec("h1", "good", True, "Yes", E, "sound_correct"),       # duplicate text -> one SFT row
            rec("h1", "bad", False, "Yes", E2, "correct_from_false_premise")]
    sft, pairs, stats = build(recs, INST, pairs_per_instance=1, seed=0)
    assert len(sft) == 1 and len(pairs) == 1
    assert pairs[0]["chosen"] == "good" and pairs[0]["rejected"] == "bad" and pairs[0]["minimal"]
    assert stats["instances_with_pairs"] == 1


def test_all_sound_or_no_sound_instances_produce_no_pairs():
    all_sound = [rec("h1", "a", True, "Yes", E, "sound_correct"), rec("h1", "b", True, "Yes", E, "sound_correct")]
    _, pairs, stats = build(all_sound, INST, 1, 0)
    assert pairs == [] and stats["all_sound"] == 1
    none_sound = [rec("h1", "a", False, "No", E, "invalid_inference")]
    sft, pairs, stats = build(none_sound, INST, 1, 0)
    assert sft == [] and pairs == [] and stats["no_sound"] == 1
