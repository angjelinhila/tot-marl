"""Wires: scout (Send fan-out) -> expand -> reasoner (Send fan-out) -> critic [loop] -> synthesis.
Deliberately flat, not nested as subgraphs (shared-schema subgraphs echo back
unmodified additive-reducer fields and double-count them).
"""
from langgraph.graph import END, START, StateGraph
from .nodes.critic import critic_router
from .nodes.reasoner import expand_branches, reasoner_node
from .nodes.scout import dispatch_scouts, scout_node
from .nodes.synthesis import synthesis_node
from .state import GraphState

def _noop(_state: GraphState) -> dict:
    return {}

def build_graph():
    g = StateGraph(GraphState)
    g.add_node("dispatch", _noop)
    g.add_node("scout", scout_node)
    g.add_node("expand", _noop)
    g.add_node("reasoner", reasoner_node)
    g.add_node("critic", critic_router)
    g.add_node("synthesis", synthesis_node)
    g.add_edge(START, "dispatch")
    g.add_conditional_edges("dispatch", dispatch_scouts, ["scout"])
    g.add_edge("scout", "expand")
    g.add_conditional_edges("expand", expand_branches, ["reasoner"])
    g.add_edge("reasoner", "critic")
    g.add_edge("synthesis", END)
    return g.compile()
