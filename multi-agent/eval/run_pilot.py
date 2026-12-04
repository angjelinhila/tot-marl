"""Run one pilot case end-to-end, print the result + metrics, and record an episode."""
import json
import sys
from pathlib import Path
from tot_marl import config as cfg
from tot_marl.graph import build_graph
from .history import record_episode

DEFAULT_CASE = "data/pilot_cases/example_case.json"

def load_case(path: str) -> dict:
    data = json.loads(Path(path).read_text())
    return {
        "case_id": data["case_id"],
        "scout_slices": data["scout_slices"],
        "shared_facts": [], "branches": [], "depth": 0,
        "final_answer": None, "rollout_log": [], "llm_call_count": 0,
    }

def _load_ground_truth(path: str):
    data = json.loads(Path(path).read_text())
    return data.get("ground_truth")

# Bump when the harness changes in a way that makes earlier episodes non-comparable
# (gate semantics, prompts, lenses). The report groups by this so it never averages
# across a fix - the Wisconsin "50% pass rate" was two runs on either side of the
# coarse-gate fix.
HARNESS_VERSION = "2026-10-28.3-lenses-coarse-gate-abductive"


def _config_snapshot() -> dict:
    return {"model": cfg.MODEL_NAME, "num_initial_branches": cfg.NUM_INITIAL_BRANCHES,
            "max_tot_depth": cfg.MAX_TOT_DEPTH, "use_learned_router": cfg.USE_LEARNED_ROUTER,
            "harness_version": HARNESS_VERSION}

def main(case_path: str = DEFAULT_CASE) -> dict:
    graph = build_graph()
    result = graph.invoke(load_case(case_path))
    print(json.dumps(result, indent=2, default=str))

    episode = record_episode(
        case_id=result["case_id"], result=result, config=_config_snapshot(),
        ground_truth=_load_ground_truth(case_path),
    )
    rs, cm = episode["run_stats"], episode["cooperation_metrics"]
    print(f"\n--- Episode {episode['episode_id']} ({episode['case_id']}, mode={episode['mode']}) ---")
    print(f"  depth_reached:        {rs['depth_reached']}")
    print(f"  branches pruned/final: {rs['num_branches_pruned']}/{rs['num_branches_final']}")
    print(f"  llm_call_count:       {rs['llm_call_count']}")
    print(f"  branch_support_gini:  {cm['branch_support_gini']:.2f}  (0=even draw across sources, 1=one source dominates)")
    print(f"  branch_diversity:     {cm['branch_diversity']:.2f}  (0=branches converged, 1=fully distinct)")
    print(f"  ground_truth present: {episode['ground_truth'] is not None}")
    print(f"\nAppended to eval/history/episodes.jsonl - run `python -m eval.report` to see this against past runs.")
    return result

if __name__ == "__main__":
    main(*sys.argv[1:])
