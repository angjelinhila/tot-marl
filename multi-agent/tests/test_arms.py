"""Arm runner: generation plumbing, classification, persistence, comparison.
No API calls - generation is injected."""
import json

import pytest

import eval.arms as A

MAJ = ("<rule>Under 2-209(2) the clause binds merchants; waiver under 2-209(4) requires detrimental "
       "reliance and the instruction omitted it.</rule><disposition>Reversed and remanded</disposition>")
DIS = ("<rule>Waiver under 2-209(4) is intentional relinquishment needing no reliance; reliance bears only "
       "on 2-209(5) retraction on reasonable notice.</rule><disposition>Affirmed</disposition>")
HYBRID = ("<rule>Waiver under 2-209(4) needs no reliance; reliance matters only at 2-209(5) retraction "
          "unless the other side materially changed position.</rule><disposition>Vacated and remanded</disposition>")


def test_only_scoreable_cases_are_loaded(capsys):
    cases = A.load_scoreable_cases("data/pilot_cases")
    ids = {c["case_id"] for c in cases}
    assert "example-001" not in ids          # no routes - correctly skipped
    assert len(ids) == 2
    assert "skipped" in capsys.readouterr().out


def test_prompt_includes_posture_but_not_ground_truth():
    case = A.load_scoreable_cases("data/pilot_cases")[0]
    p = A.build_prompt(case)
    assert "procedural posture" in p
    # the holding and the routes must never reach the model
    for route in case["ground_truth"]["routes"]:
        assert route["rule"][:60] not in p
    assert case["ground_truth"]["deductive"]["disposition"] not in p


def test_run_arm_classifies_and_counts_contested_routes():
    cases = [c for c in A.load_scoreable_cases("data/pilot_cases") if c["case_id"].startswith("wisc")]
    res = A.run_arm("test", cases, lambda prompt, n: [MAJ, DIS, HYBRID][:n], n=3)
    s = res["summary"]
    assert s["n"] == 3
    assert s["counts"]["sound_correct"] == 1
    assert s["counts"]["sound_divergent"] == 1
    assert s["counts"]["invalid_inference"] == 1
    # Wisconsin has two routes, so its counts feed the collapse check
    assert set(s["contested_route_counts"]) == {"majority", "dissent"}


def test_uncontested_case_contributes_no_contested_route_counts():
    cases = [c for c in A.load_scoreable_cases("data/pilot_cases") if c["case_id"].startswith("oller")]
    res = A.run_arm("test", cases, lambda prompt, n: [MAJ] * n, n=2)
    assert res["summary"]["contested_route_counts"] == {}


def test_compare_reads_saved_arms_and_applies_criteria(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(A, "ARMS_DIR", tmp_path)
    for name, sound in [("before", 0.20), ("after", 0.50)]:
        (tmp_path / f"{name}.json").write_text(json.dumps({"summary": {
            "soundness_rate": sound, "correctness_rate": 0.45, "earned_given_correct": 0.4,
            "invalid_inference_rate": 0.5 if name == "before" else 0.2, "no_premise_rate": 0.05,
            "contested_route_counts": {"majority": 30, "dissent": 10}}}))
    args = type("A", (), {"before": "before", "after": "after", "held_out_agreement": 0.8})()
    A.cmd_compare(args)
    out = capsys.readouterr().out
    assert "S1" in out and "RESULT: SUCCESS" in out


def test_compare_errors_clearly_on_a_missing_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "ARMS_DIR", tmp_path)
    args = type("A", (), {"before": "nope", "after": "nope", "held_out_agreement": None})()
    with pytest.raises(SystemExit, match="run `python -m eval.arms run"):
        A.cmd_compare(args)
