"""The MARL swap point: LLMRouter today, LearnedRouter (trained pi_phi) later."""
from dataclasses import dataclass
from langchain_core.prompts import ChatPromptTemplate
from .. import config
from ..llm import get_llm, invoke_structured
from ..schemas import CriticOutput
from ..state import Branch, GraphState

_CRITIC_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the Critic in a Tree-of-Thought legal analysis. Below are "
     "several competing hypotheses (branches) and the full pool of shared "
     "facts, including facts a given branch did not cite. For EACH branch: "
     "check whether its cited support actually backs its hypothesis, and "
     "whether it holds up against facts it ignored. Mark weak or contradicted "
     "branches 'pruned'; keep genuinely defensible ones 'active'. Then decide "
     "overall: 'advance' if only one strong branch remains (or the survivors "
     "differ only in minor detail), or 'continue' if multiple genuinely "
     "different theories are still alive and worth developing further."),
    ("human", "Branches:\n{branches}\n\nAll shared facts:\n{facts}"),
])

def _format_branches(branches: list[Branch]) -> str:
    return "\n\n".join(f"[{b['branch_id']}] {b['hypothesis']}\nCited support: {b['support']}"
                        for b in branches if b["status"] != "pruned")

@dataclass
class RoutingDecision:
    action: str
    updated_branches: list[Branch]
    reason: str = ""
    llm_calls: int = 1

class RoutingPolicy:
    def decide(self, state: GraphState) -> RoutingDecision:
        raise NotImplementedError

class LLMRouter(RoutingPolicy):
    def decide(self, state: GraphState) -> RoutingDecision:
        chain = _CRITIC_PROMPT | get_llm().with_structured_output(CriticOutput)
        result, calls = invoke_structured(chain, {"branches": _format_branches(state["branches"]), "facts": "\n".join(state["shared_facts"])})
        verdict_by_id = {v.branch_id: v for v in result.verdicts}
        updated = [{**b, "status": verdict_by_id[b["branch_id"]].status, "score": verdict_by_id[b["branch_id"]].score}
                   if b["branch_id"] in verdict_by_id else b for b in state["branches"]]
        return RoutingDecision(action=result.action, updated_branches=updated, reason=result.reason, llm_calls=calls)

class LearnedRouter(RoutingPolicy):
    def __init__(self, checkpoint_path: str):
        self.checkpoint_path = checkpoint_path
        raise NotImplementedError("No trained checkpoint yet - train pi_phi first.")
    def decide(self, state: GraphState) -> RoutingDecision:
        raise NotImplementedError

# Ablation hook: eval/ablations.py installs a substitute policy here (e.g. a
# router that always advances, or prunes at random) so the rest of the graph
# runs untouched. None = normal behavior.
_OVERRIDE: "RoutingPolicy | None" = None


def set_router_override(policy: "RoutingPolicy | None") -> None:
    global _OVERRIDE
    _OVERRIDE = policy


def get_router() -> RoutingPolicy:
    if _OVERRIDE is not None:
        return _OVERRIDE
    if config.USE_LEARNED_ROUTER:
        return LearnedRouter(checkpoint_path=config.LEARNED_ROUTER_CHECKPOINT)
    return LLMRouter()
