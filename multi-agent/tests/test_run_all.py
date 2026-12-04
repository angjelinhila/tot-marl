"""eval.run_all: does it find every case file, record an episode for each,
and keep going if one case fails - without ever touching the real
eval/history/episodes.jsonl.
"""
import json

import eval.run_all as run_all
import eval.ablations as ablations
from eval import history as H


class _FakeGraph:
    """Stands in for the compiled LangGraph graph - no model calls, no network."""

    def __init__(self, fail_on_case_id=None):
        self.fail_on_case_id = fail_on_case_id

    def invoke(self, state):
        if state["case_id"] == self.fail_on_case_id:
            raise RuntimeError("simulated failure for this case")
        return {
            "case_id": state["case_id"],
            "depth": 0,
            "shared_facts": ["[role_a] fake fact"],
            "branches": [{"branch_id": "b0", "status": "active", "score": 0.5, "hypothesis": "H", "support": ["fake fact"]}],
            "rollout_log": [{"depth": 0, "action": "advance", "reason": "r"}],
            "final_answer": "fake answer",
            "llm_call_count": 4,
        }


def _write_case(dir_path, case_id, with_ground_truth=False):
    data = {
        "case_id": case_id,
        "scout_slices": [{"scout_id": "s0", "role": "role_a", "raw_text": "text"}],
    }
    if with_ground_truth:
        data["ground_truth"] = {"outcome": "some outcome"}
    (dir_path / f"{case_id}.json").write_text(json.dumps(data))


def test_run_all_processes_every_case_and_records_ground_truth(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "HISTORY_PATH", tmp_path / "episodes.jsonl")
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    _write_case(cases_dir, "case-a", with_ground_truth=False)
    _write_case(cases_dir, "case-b", with_ground_truth=True)

    monkeypatch.setattr(ablations, "build_graph", lambda: _FakeGraph())

    results = run_all.main(str(cases_dir))

    assert len(results) == 2
    assert all("error" not in r for r in results)
    by_case = {r["case_id"]: r for r in results}
    assert by_case["case-a"]["ground_truth"] is None
    assert by_case["case-b"]["ground_truth"] == {"outcome": "some outcome"}

    loaded = H.load_history()
    assert len(loaded) == 2


def test_run_all_continues_after_one_case_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "HISTORY_PATH", tmp_path / "episodes.jsonl")
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    _write_case(cases_dir, "good-case")
    _write_case(cases_dir, "bad-case")

    monkeypatch.setattr(ablations, "build_graph", lambda: _FakeGraph(fail_on_case_id="bad-case"))

    results = run_all.main(str(cases_dir))

    assert len(results) == 2
    errored = [r for r in results if "error" in r]
    succeeded = [r for r in results if "error" not in r]
    assert len(errored) == 1
    assert len(succeeded) == 1
    # only the successful case should have made it into history
    assert len(H.load_history()) == 1


def test_run_all_empty_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(H, "HISTORY_PATH", tmp_path / "episodes.jsonl")
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    results = run_all.main(str(empty_dir))
    assert results == []
