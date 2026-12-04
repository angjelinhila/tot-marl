"""Judge self-consistency check: agreement math and the noisy flag."""
import json

import eval.audit as AU
from eval import history as H


def _ep():
    return {"episode_id": "z1", "timestamp": "t", "case_id": "c", "mode": "baseline", "config": {},
            "run_stats": {"depth_reached": 0, "num_branches_final": 0, "num_branches_pruned": 0, "llm_call_count": 1},
            "cooperation_metrics": {}, "ground_truth": {"deductive": {"procedural_posture": "appeal"},
            "inductive": {"holding_rationale": "maj", "contested": False}, "citations": []},
            "final_answer": "memo", "branches": [], "rollout_log": []}


def _res(route, d, c, p):
    return {"route": route, "route_accords": True, "doctrinal_match": d, "issue_coverage": c, "precedent_handling": p,
            "abductive_score": round((d + c + p) / 15, 3), "legal_errors": [], "error_count": 0, "rationale": "r", "judge_calls": 1}


def test_consistency_stable(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "HISTORY_PATH", tmp_path / "e.jsonl")
    (tmp_path / "e.jsonl").write_text(json.dumps(_ep()) + "\n")
    out = AU.consistency("z1", n=3, judge_fn=lambda *a, **k: _res("majority", 5, 4, 5))
    assert out["route_agreement"] == 1.0 and out["noisy"] is False and out["abductive_stdev"] == 0.0


def test_consistency_noisy_on_route_disagreement(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "HISTORY_PATH", tmp_path / "e.jsonl")
    (tmp_path / "e.jsonl").write_text(json.dumps(_ep()) + "\n")
    seq = iter([_res("majority", 5, 4, 5), _res("mixed", 3, 4, 2), _res("dissent", 5, 4, 5)])
    out = AU.consistency("z1", n=3, judge_fn=lambda *a, **k: next(seq))
    assert out["route_agreement"] < 2 / 3 or out["doctrinal_spread"] > 1
    assert out["noisy"] is True


def test_sheet_runs_without_judge_scores(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(H, "HISTORY_PATH", tmp_path / "e.jsonl")
    (tmp_path / "e.jsonl").write_text(json.dumps(_ep()) + "\n")
    AU.sheet(["z1"])
    out = capsys.readouterr().out
    assert "MEMO" in out and "not scored" in out
