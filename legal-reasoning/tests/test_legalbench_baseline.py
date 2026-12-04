"""Baseline runner: scoring and summary, generation injected. No network."""
import json

from eval.legalbench_baseline import evaluate, render, summarize


def _inst(i, task, answer, slice_=None, text="x"):
    gold = {"statement": True, "out_of_court": True, "for_truth": True} if task == "hearsay" else \
           {"complete_diversity": True, "amount_in_controversy": True}
    return {"id": f"{task}-{i}", "task": task, "answer": answer, "slice": slice_, "text": text,
            "gold_elements": gold, "elements": list(gold), "element_questions": {}}


H_YES = ('<element id="statement">yes</element><element id="out_of_court">yes</element>'
         '<element id="for_truth">yes</element><disposition>Yes</disposition>')
H_RIGHT_WRONG_PATH = ('<element id="statement">no</element><element id="out_of_court">yes</element>'
                      '<element id="for_truth">yes</element><disposition>Yes</disposition>')   # incoherent: no statement -> should be No


def test_evaluate_separates_the_two_tracks():
    rows = [_inst(1, "hearsay", "Yes", "Standard hearsay"), _inst(2, "hearsay", "Yes", "Standard hearsay")]
    comps = iter([H_YES, H_RIGHT_WRONG_PATH])
    s, rec = evaluate(rows, lambda p: next(comps))
    assert s["correctness"] == 1.0            # both right on Track V
    assert s["soundness"] == 0.5              # only one sound on Track N
    assert s["earned_given_correct"] == 0.5
    assert s["element_error_rate"]["statement"] == 0.5


def test_summary_reports_majority_baseline_and_slices():
    rows = [_inst(1, "hearsay", "Yes", "Standard hearsay"), _inst(2, "hearsay", "No", "Non-assertive conduct"),
            _inst(3, "hearsay", "No", "Non-assertive conduct")]
    s, _ = evaluate(rows, lambda p: H_YES)
    assert s["majority_baseline"] == round(2 / 3, 4)
    assert set(s["by_slice_or_task"]) == {"Standard hearsay", "Non-assertive conduct"}
    out = render(s, "t")
    assert "TRACK V" in out and "TRACK N" in out and "Non-assertive conduct" in out


def test_no_tags_is_no_premise_and_negative_label_reward():
    s, rec = evaluate([_inst(1, "hearsay", "Yes", "Standard hearsay")], lambda p: "I think it is hearsay.")
    assert s["categories"] == {"no_premise": 1}
    assert rec[0]["label_reward"] == -0.5


def test_gold_missing_rows_are_excluded_from_track_n_and_reported():
    good = _inst(1, "hearsay", "Yes", "Standard hearsay")
    bare = {"id": "d-1", "task": "diversity_6", "answer": "No", "slice": None, "text": "x",
            "gold_elements": None, "elements": [], "element_questions": {}}
    comps = iter([H_YES, '<element id="complete_diversity">yes</element>'
                         '<element id="amount_in_controversy">no</element><disposition>No</disposition>'])
    s, _ = evaluate([good, bare], lambda p: next(comps))
    assert s["gold_missing"] == 1 and s["n_scored_track_n"] == 1
    assert s["soundness"] == 1.0            # computed over the one scoreable row, not dragged to 0.5
    assert s["correctness"] == 1.0          # Track V still counts both
    assert "EXCLUDED" in render(s, "t")


def test_batched_generator_path_regroups_n_samples_per_row():
    rows = [_inst(1, "hearsay", "Yes", "Standard hearsay"), _inst(2, "hearsay", "Yes", "Standard hearsay")]
    calls = []

    def gen_many(prompts):
        calls.append(len(prompts))
        return [H_YES if i % 2 == 0 else H_RIGHT_WRONG_PATH for i in range(len(prompts))]
    gen_many.batched = True
    s, rec = evaluate(rows, gen_many, n=2)
    assert calls == [4]                         # one batched call for 2 rows x 2 samples
    assert len(rec) == 4 and {r["sample"] for r in rec} == {0, 1}
    assert s["soundness"] == 0.5
