"""The shared graph state - the blackboard every node reads/writes against."""
import operator
from typing import Annotated, Optional, TypedDict
from .memory import merge_branches

class ScoutSlice(TypedDict):
    scout_id: str
    role: str
    raw_text: str

class Branch(TypedDict):
    branch_id: str
    hypothesis: str
    support: list[str]
    status: str
    score: Optional[float]

class GraphState(TypedDict):
    case_id: str
    scout_slices: list[ScoutSlice]
    shared_facts: Annotated[list[str], operator.add]
    branches: Annotated[list[Branch], merge_branches]
    depth: int
    final_answer: Optional[str]
    rollout_log: Annotated[list[dict], operator.add]
    llm_call_count: Annotated[int, operator.add]
