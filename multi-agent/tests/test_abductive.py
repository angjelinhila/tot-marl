"""Abductive judge + retroactive rescoring + --repeat. No model calls."""
import json

import eval.ablations as A
import eval.judge as J
import eval.rescore as R
import eval.run_all as run_all
from eval import history as H


class _Out:
    def __init__(self, **k):
        self.__dict__.update(k)


class _StubLLM:
    def with_structured_output(self, schema):
        from langchain_core.runnables import RunnableLambda
        return RunnableLambda(lambda x: x)


def test_rationale_match_composite_and_route_accord(monkeypatch):
    monkeypatch.setattr(J, "get_llm", lambda: _StubLLM())
    monkeypatch.setattr(J, "invoke_structured", lambda c, i, retries=2: (
        _Out(route="dissent", doctrinal_match=5, issue_coverage=4, precedent_handling=3, legal_errors=["x"], rationale="r"), 1))
    out = J.rationale_match("memo", {"holding_rationale": "maj", "contested": True, "contested_note": "dis"}, ["cite"], "ctx")
    assert out["abductive_score"] == round(12 / 15, 3)
    assert out["route_accords"] is True          # dissent counts as according with a human judge
    assert out["error_count"] == 1

    monkeypatch.setattr(J, "invoke_structured", lambda c, i, retries=2: (
        _Out(route="unsupported", doctrinal_match=1, issue_coverage=1, precedent_handling=1, legal_errors=[], rationale="r"), 1))
    out2 = J.rationale_match("memo", {"holding_rationale": "maj", "contested": False}, [], "")
    assert out2["route_accords"] is False
    assert out2["abductive_score"] == 0.2


def _ep(eid, case, mode, with_inductive=True, memo="memo"):
    gt = {"deductive": {"procedural_posture": "appeal"}, "citations": ["c"]}
    if with_inductive:
        gt["inductive"] = {"holding_rationale": "maj", "contested": False}
    return {"episode_id": eid, "timestamp": "t", "case_id": case, "mode": mode, "config": {},
            "run_stats": {"depth_reached": 0, "num_branches_final": 0, "num_branches_pruned": 0, "llm_call_count": 1},
            "cooperation_metrics": {"branch_support_gini": 0.0, "branch_diversity": 0.0, "self_bleu": 0.0, "distinct_2": 0.0},
            "ground_truth": gt, "ground_truth_metrics": None, "final_answer": memo, "branches": [], "rollout_log": []}


def test_rescore_scores_only_unscored_episodes_with_inductive_truth(tmp_path, monkeypatch):
    path = tmp_path / "episodes.jsonl"
    monkeypatch.setattr(H, "HISTORY_PATH", path)
    eps = [_ep("a", "case-x", "baseline"), _ep("b", "case-x", "single_agent"), _ep("c", "case-y", "baseline", with_inductive=False)]
    path.write_text("".join(json.dumps(e) + "\n" for e in eps))

    calls = []
    def fake_judge(memo, inductive, citations, ctx):
        calls.append(memo)
        return {"route": "majority", "route_accords": True, "doctrinal_match": 4, "issue_coverage": 4,
                "precedent_handling": 4, "abductive_score": 0.8, "legal_errors": [], "error_count": 0, "rationale": "r", "judge_calls": 1}

    scored = R.rescore(judge_fn=fake_judge)
    assert {e["episode_id"] for e in scored} == {"a", "b"}        # c has no inductive truth
    reloaded = H.load_history()
    assert all("abductive" in e for e in reloaded if e["episode_id"] in ("a", "b"))
    assert "abductive" not in next(e for e in reloaded if e["episode_id"] == "c")

    # idempotent: nothing left to score
    assert R.rescore(judge_fn=fake_judge) == []
    # --force re-scores
    assert len(R.rescore(force=True, judge_fn=fake_judge)) == 2
    # filters
    assert [e["episode_id"] for e in R.rescore(force=True, mode="single_agent", judge_fn=fake_judge)] == ["b"]


class _FakeGraph:
    def invoke(self, state):
        return {**state, "shared_facts": ["[r] f"], "branches": [], "depth": 0, "final_answer": "ans",
                "rollout_log": [], "llm_call_count": 1}


def test_run_all_repeat_records_n_episodes_per_case(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "HISTORY_PATH", tmp_path / "episodes.jsonl")
    cases = tmp_path / "cases"; cases.mkdir()
    (cases / "k.json").write_text(json.dumps({"case_id": "k", "scout_slices": [{"scout_id": "s", "role": "r", "raw_text": "t"}]}))
    monkeypatch.setattr(A, "build_graph", lambda: _FakeGraph())
    results = run_all.main(str(cases), repeat=3)
    assert len(results) == 3
    assert len(H.load_history()) == 3
    assert all(e["config"]["harness_version"] for e in H.load_history())
