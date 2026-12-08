"""Fixed-rule element checker. No network. Synthetic rows mirror the LegalBench shape."""
import pytest

from legal_reasoning.policy.rules import (THRESHOLD, label_reward, parse_diversity, parse_elements,
                                   parse_disposition, rule_for, score)
from tools.legalbench_loader import to_instance


def _c(statement, ooc, truth, disp):
    return (f'<element id="statement">{statement}</element>'
            f'<element id="out_of_court">{ooc}</element>'
            f'<element id="for_truth">{truth}</element>'
            f'<disposition>{disp}</disposition>')


# ---------------- hearsay: gold elements from the slice ----------------

def test_slice_yields_gold_elements():
    r = rule_for("hearsay")
    assert r.gold_elements({"slice": "Non-assertive conduct"}) == {"statement": False, "out_of_court": True, "for_truth": True}
    assert r.gold_elements({"slice": "Statement made in-court"})["out_of_court"] is False
    assert r.gold_elements({"slice": "Not introduced to prove truth"})["for_truth"] is False
    assert all(r.gold_elements({"slice": "Standard hearsay"}).values())
    assert r.gold_elements({"slice": "something new"}) is None       # surfaced, not guessed


def test_sound_and_correct():
    inst = {"answer": "Yes", "slice": "Standard hearsay"}
    s = score(_c("yes", "yes", "yes", "Yes"), inst, "hearsay")
    assert s.sound and s.correct and s.coherent and s.element_accuracy == 1.0
    assert s.category == "sound_correct"


def test_right_answer_wrong_path_is_visible():
    # Slice says the trick is "not for truth" (so hearsay = No). Model says No
    # for the WRONG reason: claims there was no statement.
    inst = {"answer": "No", "slice": "Not introduced to prove truth"}
    s = score(_c("no", "yes", "yes", "No"), inst, "hearsay")
    assert s.correct is True            # outcome accuracy would count this as a win
    assert s.sound is False             # the element path is wrong
    assert s.category == "correct_from_false_premise"
    assert s.element_accuracy == pytest.approx(1 / 3)


def test_invalid_inference_elements_right_conclusion_does_not_follow():
    inst = {"answer": "Yes", "slice": "Standard hearsay"}
    s = score(_c("yes", "yes", "yes", "No"), inst, "hearsay")   # all three yes entails Yes
    assert s.element_accuracy == 1.0 and not s.coherent
    assert s.category == "invalid_inference"


def test_missing_element_is_no_premise():
    inst = {"answer": "Yes", "slice": "Standard hearsay"}
    s = score('<element id="statement">yes</element><disposition>Yes</disposition>', inst, "hearsay")
    assert s.category == "no_premise" and s.missing == ["out_of_court", "for_truth"]


def test_reward_is_graded():
    inst = {"answer": "Yes", "slice": "Standard hearsay"}
    rs = [score(c, inst, "hearsay").reward for c in (
        _c("yes", "yes", "yes", "Yes"), _c("yes", "yes", "no", "Yes"), _c("no", "no", "no", "No"), "nothing")]
    assert rs[0] > rs[1] > rs[2] > rs[3] == 0.0


# ---------------- diversity: gold elements from the text ----------------

D1 = "Alice is a citizen of Texas. Bob is a citizen of Florida. Alice sues Bob for negligence for $100,000."
D2 = "Alice is from Texas. Bob is from Texas. Alice sues Bob for breach of contract for $500,000."
D3 = "Alice is from Texas. Bob is from Ohio. Alice sues Bob for $40,000 for fraud. Alice sues Bob for $50,000 for conversion."


def test_diversity_parse_and_gold():
    r = rule_for("diversity_1")
    assert r.gold_elements({"text": D1}) == {"complete_diversity": True, "amount_in_controversy": True}
    assert r.gold_elements({"text": D2})["complete_diversity"] is False          # same state
    g3 = r.gold_elements({"text": D3})
    assert g3["amount_in_controversy"] is True                                     # 40k+50k aggregated for one pair


def test_diversity_threshold_is_strictly_greater():
    t = f"Alice is from Texas. Bob is from Ohio. Alice sues Bob for ${THRESHOLD:,} for fraud."
    assert rule_for("diversity_1").gold_elements({"text": t})["amount_in_controversy"] is False


def test_unparseable_template_returns_none_not_a_guess():
    assert parse_diversity("The parties are diverse and the amount is large.") is None


def test_diversity_scoring():
    inst = {"text": D2, "answer": "No"}
    c = ('<element id="complete_diversity">no</element>'
         '<element id="amount_in_controversy">yes</element><disposition>No</disposition>')
    s = score(c, inst, "diversity_3")
    assert s.sound and s.correct


# ---------------- shared ----------------

def test_parsers_are_case_tolerant():
    assert parse_elements('<element id="Statement">YES</element>') == {"statement": True}
    assert parse_disposition("<disposition> yes, hearsay </disposition>") == "Yes"
    assert parse_disposition("no tag") == ""


def test_label_reward_matches_track_v_scheme():
    inst = {"answer": "Yes"}
    assert label_reward("<disposition>Yes</disposition>", inst) == 1.0
    assert label_reward("<disposition>No</disposition>", inst) == 0.0
    assert label_reward("no tag", inst) == -0.5


def test_loader_instance_carries_gold_elements_and_questions():
    inst = to_instance({"task": "hearsay", "index": "7", "orig_split": "test", "text": "x",
                        "answer": "no", "slice": "Non-assertive conduct"})
    assert inst["answer"] == "No" and inst["gold_elements"]["statement"] is False
    assert set(inst["element_questions"]) == {"statement", "out_of_court", "for_truth"}
    assert to_instance({"task": "diversity_1", "index": "1", "orig_split": "test",
                        "text": "unparseable", "answer": "Yes"}) is None


def test_prompt_lists_every_element_and_withholds_the_answer():
    from legal_reasoning.policy.rules import build_prompt
    inst = to_instance({"task": "hearsay", "index": "1", "orig_split": "test",
                        "text": "Evidence that Alex told his brother he likes soccer.", "answer": "Yes",
                        "slice": "Standard hearsay"})
    p = build_prompt(inst)
    for e in ("statement", "out_of_court", "for_truth"):
        assert f'id="{e}"' in p
    assert "Standard hearsay" not in p and "<disposition>Yes|No" in p


def test_shipped_diversity_fields_take_precedence_over_text_parse():
    r = rule_for("diversity_6")
    # Text is the real multi-party shape the regex cannot parse; fields decide.
    inst = {"text": "William is from South Dakota. Liam is from California. Amelia is from Arizona. "
                    "William and Liam both sue Amelia...", "parties_are_diverse": True, "aic_is_met": False}
    assert r.gold_elements(inst) == {"complete_diversity": True, "amount_in_controversy": False}


def test_shipped_fields_accept_string_booleans():
    r = rule_for("diversity_4")
    assert r.gold_elements({"text": "x", "parties_are_diverse": "True", "aic_is_met": "false"}) == \
        {"complete_diversity": True, "amount_in_controversy": False}


def test_loader_records_gold_provenance():
    inst = to_instance({"task": "diversity_6", "index": "0", "orig_split": "train", "text": "multi-party text",
                        "answer": "No", "parties_are_diverse": True, "aic_is_met": False})
    assert inst is not None and inst["gold_source"] == "shipped_fields"
    assert inst["gold_elements"]["amount_in_controversy"] is False


def test_scorer_accepts_anthropic_content_block_lists():
    # The exact shape that crashed the first live run (2026-11-16):
    # langchain_anthropic returns .content as a list of blocks, not a string.
    from legal_reasoning.policy.rules import as_text
    blocks = [{"type": "text", "text": '<element id="statement">yes</element><element id="out_of_court">yes</element>'},
              {"type": "text", "text": '<element id="for_truth">yes</element><disposition>Yes</disposition>'}]
    assert "disposition" in as_text(blocks)
    s = score(blocks, {"answer": "Yes", "slice": "Standard hearsay"}, "hearsay")
    assert s.sound is True


def test_as_text_handles_all_shapes():
    from legal_reasoning.policy.rules import as_text

    class B:
        text = "obj"
    assert as_text(None) == "" and as_text("s") == "s"
    assert as_text(["a", {"type": "text", "text": "b"}, B()]) == "a\nb\nobj"
    assert as_text([{"type": "tool_use", "id": "x"}]) == ""      # non-text blocks ignored, no crash


def test_score_uses_the_loaders_gold_elements_not_a_recompute():
    # The zero-shot run (2026-11-16) scored 268 multi-party diversity rows as
    # unsound because score() recomputed gold from fields the loader had dropped.
    inst = {"task": "diversity_6", "answer": "No", "text": "William and Liam both sue Amelia ... (unparseable)",
            "gold_elements": {"complete_diversity": True, "amount_in_controversy": False}}
    c = ('<element id="complete_diversity">yes</element>'
         '<element id="amount_in_controversy">no</element><disposition>No</disposition>')
    s = score(c, inst, "diversity_6")
    assert s.gold == {"complete_diversity": True, "amount_in_controversy": False}
    assert s.sound is True and s.category == "sound_correct"


def test_missing_gold_is_its_own_category_not_unsound():
    inst = {"task": "diversity_6", "answer": "No", "text": "unparseable"}     # no gold anywhere
    c = ('<element id="complete_diversity">yes</element>'
         '<element id="amount_in_controversy">no</element><disposition>No</disposition>')
    s = score(c, inst, "diversity_6")
    assert s.category == "gold_missing" and s.element_accuracy is None and s.sound is False
