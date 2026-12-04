"""Critic: scores branches, routes prune/backtrack/advance - the pi_phi swap point."""
from langgraph.types import Command
from .. import config
from ..policy.router import get_router
from ..state import GraphState

def critic_router(state: GraphState) -> Command:
    router = get_router()
    decision = router.decide(state)
    log_entry = {"depth": state["depth"], "action": decision.action, "reason": decision.reason}
    if decision.action == "advance" or state["depth"] >= config.MAX_TOT_DEPTH:
        return Command(goto="synthesis", update={"branches": decision.updated_branches, "rollout_log": [log_entry], "llm_call_count": decision.llm_calls})
    return Command(goto="expand", update={"branches": decision.updated_branches, "depth": state["depth"] + 1, "rollout_log": [log_entry], "llm_call_count": decision.llm_calls})
