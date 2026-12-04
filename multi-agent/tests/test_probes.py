"""Dissent classification + conditional scoring. No network, no model calls."""
import json

import pytest

import eval.conditional_scorer as CS
from eval.dissent_probe import classify


# ---------------- dissent classification ----------------

def test_dissent_type_marks_contested():
    out = classify(["010combined", "040dissent"])
    assert out["has_dissent"] and out["contested"]


def test_concurrence_alone_is_not_contested():
    # A concurrence agrees with the result; only a dissent means the judges
    # split on the outcome, which is what we are labelling.
    out = classify(["020lead", "030concurrence"])
    assert out["has_concurrence"] and not out["contested"]


def test_single_majority_opinion_is_uncontested():
    assert classify(["010combined"])["contested"] is False


def test_unrecognised_type_values_are_surfaced_not_swallowed():
    out = classify(["010combined", "999unexpected"])
    assert out["unknown_types"] == ["999unexpected"]
    assert out["contested"] is False      # unknown is not silently treated as dissent


def test_classify_tolerates_none_entries():
    out = classify([None, "040dissent"])
    assert out["contested"] is True


# ---------------- conditional scoring ----------------

class _FakeJudge:
    def __init__(self, gate, checklist):
        self.gate, self.checklist = gate, checklist

    def deductive_check(self, memo, labels, ctx):
        return {"gate_pass": self.gate, "predicted_disposition": "reversed_and_remanded",
                "posture_framed_as_appeal": True}

    def checklist_match(self, memo, checklist):
        return {"checklist_score": self.checklist, "contradicted": ["O2"] if self.checklist < 0.5 else [],
                "items": {"O1": {"status": "present"}, "O2": {"status": "absent"}}}


CASE = {"case_id": "c1", "jurisdiction": "US", "procedural_posture": "appeal",
        "ground_truth": {"deductive": {"disposition": "Reversed"},
                         "inductive": {"checklist": [{"id": "O1", "text": "x", "required": True}]}}}


def test_score_memo_returns_gate_and_checklist():
    out = CS.score_memo("memo", CASE, judge=_FakeJudge(True, 0.8))
    assert out["gate_pass"] is True and out["checklist_score"] == 0.8
    assert out["items"]["O2"] == "absent"


def test_right_by_label_only_is_distinguishable_from_right_for_right_reasons():
    good = CS.score_memo("m", CASE, judge=_FakeJudge(True, 0.9))
    shallow = CS.score_memo("m", CASE, judge=_FakeJudge(True, 0.2))
    assert good["gate_pass"] == shallow["gate_pass"]          # identical on the label
    assert good["checklist_score"] > shallow["checklist_score"]  # separated on reasoning
    assert shallow["contradicted"] == ["O2"]


def test_case_without_checklist_still_scores_the_gate():
    case = {"case_id": "c2", "ground_truth": {"deductive": {"disposition": "Affirmed"}}}
    out = CS.score_memo("memo", case, judge=_FakeJudge(False, 0.0))
    assert out["gate_pass"] is False and "checklist_score" not in out


def test_summarize_reports_conditional_column(capsys):
    rows = [
        {"case_id": "c1", "label": "base", "gate_pass": True, "checklist_score": 0.3, "items": {}},
        {"case_id": "c1", "label": "base", "gate_pass": False, "checklist_score": 0.9, "items": {}},
        {"case_id": "c1", "label": "lora", "gate_pass": True, "checklist_score": 0.35, "items": {}},
    ]
    CS.summarize(rows)
    out = capsys.readouterr().out
    assert "GATE PASS" in out and "base" in out and "lora" in out
