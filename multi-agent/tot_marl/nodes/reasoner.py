"""Reasoner layer: turns shared facts into competing Tree-of-Thought branches."""
from langchain_core.prompts import ChatPromptTemplate
from langgraph.types import Send
from .. import config
from ..llm import get_llm, invoke_structured
from ..schemas import ReasonerOutput
from ..state import Branch, GraphState

# Lens assignment. The first real runs (2026-10) produced three paraphrases of
# ONE theory on every case - "take a distinct angle" was ignored (an instruction-
# utility gap). Parallel branches cannot see each other, so instead each is
# assigned a different doctrinal ROUTE up front. This is ToT's "propose prompt"
# idea; it changes what is asked, not just how emphatically.
LENSES = [
    "THE DIRECT ROUTE: apply the controlling rule as stated in the precedent to the facts, "
    "and reach the result that follows most directly.",
    "THE OPPOSING ROUTE: build the strongest theory for the party that LOSES under the most "
    "direct reading - typically by distinguishing the cited precedent on its facts, or by "
    "showing a different rule or exception governs.",
    "A DIFFERENT AXIS: resolve the dispute on a question the obvious reading skips - the "
    "procedural posture or standard of review, causation or remedy, an element the parties "
    "under-argued, or what should be decided by a factfinder rather than as a matter of law.",
]

_NEW_BRANCH_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a Reasoner agent performing Tree-of-Thought legal analysis. "
     "Below are facts gathered from multiple, sometimes conflicting, sources. "
     "Propose ONE coherent hypothesis for how this dispute should resolve, "
     "following your assigned route. Other Reasoners have been assigned other "
     "routes; do not drift toward the most obvious reading if that is not your "
     "route. If your route is weakly supported, say so in the hypothesis and "
     "give the strongest version anyway - a weak but distinct theory is more "
     "useful to the Critic than a repeat of another branch. In `support`, list "
     "the facts (verbatim, from the list below) that bear on your hypothesis; "
     "return an empty list if none do, but always include the field.\n\n"
     "YOUR ASSIGNED ROUTE: {lens}"),
    ("human", "Shared facts:\n{facts}"),
])

_EXTEND_BRANCH_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are continuing to develop ONE hypothesis in a Tree-of-Thought legal "
     "analysis, for another round of scrutiny. Keep the same underlying "
     "theory - do not switch to an unrelated one - but strengthen it, address "
     "a likely counterargument, or narrow it in light of the full fact pool "
     "below (which may include facts you have not considered yet). Quote the "
     "specific facts (verbatim) that now support it."),
    ("human", "Current hypothesis: {hypothesis}\nCurrent support: {support}\n\nFull shared facts:\n{facts}"),
])

def expand_branches(state: GraphState) -> list[Send]:
    if state["depth"] == 0:
        return [Send("reasoner", {"branch_seed": i, "shared_facts": state["shared_facts"], "parent_branch": None,
                                  "lens": LENSES[i % len(LENSES)]})
                for i in range(config.NUM_INITIAL_BRANCHES)]
    active = [b for b in state["branches"] if b["status"] == "active"]
    return [Send("reasoner", {"branch_seed": None, "shared_facts": state["shared_facts"], "parent_branch": b})
            for b in active]

def reasoner_node(payload: dict) -> dict:
    facts = payload["shared_facts"]
    parent = payload.get("parent_branch")
    if parent is not None:
        chain = _EXTEND_BRANCH_PROMPT | get_llm().with_structured_output(ReasonerOutput)
        result, calls = invoke_structured(chain, {"hypothesis": parent["hypothesis"], "support": parent["support"], "facts": "\n".join(facts)})
        branch: Branch = {**parent, "hypothesis": result.hypothesis, "support": result.support, "status": "active", "score": None}
    else:
        chain = _NEW_BRANCH_PROMPT | get_llm().with_structured_output(ReasonerOutput)
        result, calls = invoke_structured(chain, {"facts": "\n".join(facts), "lens": payload.get("lens", LENSES[0])})
        branch = {"branch_id": f"b{payload['branch_seed']}", "hypothesis": result.hypothesis, "support": result.support, "status": "active", "score": None}
    return {"branches": [branch], "llm_call_count": calls}
