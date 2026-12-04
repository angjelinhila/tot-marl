"""Checklist judge: slot math (alt groups, contradictions, extras) and rescore integration."""
import json

import eval.judge as J
import eval.rescore as R
from eval import history as H


class _Items:
    def __init__(self, rows):
        self.items = [type("I", (), {"id": i, "status": s, "evidence": ev})() for i, s, ev in rows]


class _StubLLM:
    def with_structured_output(self, schema):
        from langchain_core.runnables import RunnableLambda
        return RunnableLambda(lambda x: x)


CL = [
    {"id": "A", "required": True, "text": "a"},
    {"id": "B1", "required": True, "alt_group": "g", "text": "b1"},
    {"id": "B2", "required": True, "alt_group": "g", "text": "b2"},
    {"id": "C", "required": True, "text": "c"},
    {"id": "X", "required": False, "text": "x"},
]


def test_checklist_alt_group_counts_once_and_contradiction_is_reported(monkeypatch):
    monkeypatch.setattr(J, "get_llm", lambda: _StubLLM())
    monkeypatch.setattr(J, "invoke_structured", lambda c, i, retries=2: (_Items([
        ("A", "present", "..."), ("B1", "absent", ""), ("B2", "present", "..."), ("C", "contradicted", "..."), ("X", "present", "..."),
    ]), 1))
    out = J.checklist_match("memo", CL)
    assert out["required_slots"] == 3            # A, g, C
    assert out["satisfied_slots"] == 2           # A present; group g satisfied via B2; C contradicted
    assert out["checklist_score"] == round(2 / 3, 3)
    assert out["contradicted"] == ["C"]
    assert out["extras_present"] == ["X"]


def test_checklist_alt_group_contradicted_only_if_all_members_contradicted(monkeypatch):
    monkeypatch.setattr(J, "get_llm", lambda: _StubLLM())
    monkeypatch.setattr(J, "invoke_structured", lambda c, i, retries=2: (_Items([
        ("A", "present", ""), ("B1", "contradicted", ""), ("B2", "absent", ""), ("C", "present", ""), ("X", "absent", ""),
    ]), 1))
    out = J.checklist_match("memo", CL)
    assert out["contradicted"] == []             # one member absent, one contradicted -> group is just unsatisfied
    assert out["satisfied_slots"] == 2


def test_rescore_scores_checklist_from_current_case_files(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "HISTORY_PATH", tmp_path / "e.jsonl")
    cases = tmp_path / "cases"; cases.mkdir()
    (cases / "k.json").write_text(json.dumps({"case_id": "k", "scout_slices": [],
        "ground_truth": {"deductive": {}, "inductive": {"holding_rationale": "m", "contested": False, "checklist": CL}, "citations": []}}))
    ep = {"episode_id": "e1", "timestamp": "t", "case_id": "k", "mode": "baseline", "config": {},
          "run_stats": {"depth_reached": 0, "num_branches_final": 0, "num_branches_pruned": 0, "llm_call_count": 1},
          "cooperation_metrics": {}, "final_answer": "memo", "branches": [], "rollout_log": [],
          # recorded BEFORE the checklist existed - inductive truth has no checklist here
          "ground_truth": {"deductive": {}, "inductive": {"holding_rationale": "m", "contested": False}, "citations": []}}
    (tmp_path / "e.jsonl").write_text(json.dumps(ep) + "\n")

    fake_abd = lambda *a, **k: {"route": "majority", "route_accords": True, "doctrinal_match": 4, "issue_coverage": 4,
                                "precedent_handling": 4, "abductive_score": 0.8, "legal_errors": [], "error_count": 0, "rationale": "r", "judge_calls": 1}
    fake_chk = lambda memo, cl: {"checklist_score": 0.5, "required_slots": 2, "satisfied_slots": 1, "contradicted": ["A"],
                                 "extras_present": [], "items": {"A": {"status": "contradicted", "evidence": "", "text": "a"}}, "judge_calls": 1}
    scored = R.rescore(judge_fn=fake_abd, checklist_fn=fake_chk, cases_dir=str(cases))
    assert len(scored) == 1
    saved = H.load_history()[0]
    assert saved["checklist"]["checklist_score"] == 0.5 and saved["checklist"]["contradicted"] == ["A"]
