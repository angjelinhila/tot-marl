"""Episode history: every pilot run appended as one JSON line - version-controlled on purpose."""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from . import metrics as M

HISTORY_PATH = Path(__file__).parent / "history" / "episodes.jsonl"

def _branch_summary(branches: list[dict]) -> list[dict]:
    return [{"branch_id": b["branch_id"], "status": b["status"], "score": b["score"],
              "hypothesis": b["hypothesis"], "support": b["support"]} for b in branches]

def record_episode(case_id: str, result: dict, config: dict, mode: str = "baseline", ground_truth: Optional[dict] = None, extra_metrics: Optional[dict] = None) -> dict:
    branches = result["branches"]
    episode = {
        "episode_id": str(uuid.uuid4())[:8],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "case_id": case_id,
        "mode": mode,
        "config": config,
        "run_stats": {
            "depth_reached": result["depth"],
            "num_branches_final": len(branches),
            "num_branches_pruned": len([b for b in branches if b["status"] == "pruned"]),
            "llm_call_count": result.get("llm_call_count"),
        },
        "cooperation_metrics": {
            "branch_support_gini": M.branch_support_gini(branches, result["shared_facts"]),
            "branch_diversity": M.branch_diversity(branches),            # legacy Jaccard proxy, kept for continuity
            **M.branch_diversity_established(branches),                 # distinct_2, self_bleu, diversity_1_minus_self_bleu
        },
        "ground_truth": ground_truth,
        "ground_truth_metrics": None,
        # Judge-based metrics (eval/judge.py) and anything else the runner computed.
        # Keys seen so far: coordination, theories, deductive.
        **(extra_metrics or {}),
        "final_answer": result["final_answer"],
        "branches": _branch_summary(branches),
        "rollout_log": result["rollout_log"],
    }
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_PATH, "a") as f:
        f.write(json.dumps(episode) + "\n")
    return episode

def load_history() -> list[dict]:
    if not HISTORY_PATH.exists():
        return []
    with open(HISTORY_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]
