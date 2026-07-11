import json
from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END

from planner_agent import planner_node
from research_agent import research_node
from extraction_agent import extraction_node
from analyst_agent import analyst_node
from bull_bear_agents import bull_node, bear_node
from judge_agent import judge_node
from critic_agent import critic_node
from embedding_agent import embedding_node
from tracing import traced_node
from injection_screen import injection_screen_node


class VantageState(TypedDict):
    report_id: str
    subject_name: str
    lens: str
    research_plan: List[dict]
    raw_research: List[dict]
    chunks: List[dict]
    insights: List[dict]
    category_analysis: Dict[str, str]
    bull_argument: str
    bear_argument: str
    verdict: Dict
    critique: Dict
    revision_count: int


def route_after_critic(state: VantageState) -> str:
    critique = state.get("critique", {})
    if critique.get("approved", True):
        return "end"
    if state.get("revision_count", 0) >= 2:
        return "end"
    return "revise"


def increment_revision(state: VantageState) -> dict:
    return {"revision_count": state.get("revision_count", 0) + 1}


graph = StateGraph(VantageState)

graph.add_node("planner", traced_node(
    "planner", planner_node,
    lambda s: f"{s.get('subject_name', '')} (lens={s.get('lens', '')})",
    lambda s, r: f"{len(r.get('research_plan', []))} queries planned"
))
graph.add_node("research", traced_node(
    "research", research_node,
    lambda s: f"{len(s.get('research_plan', []))} queries to run",
    lambda s, r: f"{len(r.get('raw_research', []))} results found"
))
graph.add_node("extraction", traced_node(
    "extraction", extraction_node,
    lambda s: f"{len(s.get('raw_research', []))} raw results",
    lambda s, r: f"{len(r.get('chunks', []))} chunks created"
))
graph.add_node("injection_screen", traced_node(
    "injection_screen", injection_screen_node,
    lambda s: f"{len(s.get('chunks', []))} chunks to screen",
    lambda s, r: f"{len(r.get('chunks', []))} chunks passed screening"
))
graph.add_node("embedding", traced_node(
    "embedding", embedding_node,
    lambda s: f"{len(s.get('chunks', []))} chunks to embed",
    lambda s, r: f"{len(r.get('chunks', []))} chunks embedded"
))
graph.add_node("analyst", traced_node(
    "analyst", analyst_node,
    lambda s: f"{len(s.get('chunks', []))} chunks",
    lambda s, r: f"{len(r.get('insights', []))} insights computed"
))
graph.add_node("bull", traced_node(
    "bull", bull_node,
    lambda s: f"{len(s.get('chunks', []))} chunks",
    lambda s, r: (r.get('bull_argument', '') or '')[:150]
))
graph.add_node("bear", traced_node(
    "bear", bear_node,
    lambda s: f"{len(s.get('chunks', []))} chunks",
    lambda s, r: (r.get('bear_argument', '') or '')[:150]
))
graph.add_node("judge", traced_node(
    "judge", judge_node,
    lambda s: f"bull+bear arguments, {len(s.get('insights', []))} insights",
    lambda s, r: f"{len(r.get('verdict', {}).get('claims', []))} claims produced"
))
graph.add_node("critic", traced_node(
    "critic", critic_node,
    lambda s: f"verdict with {len(s.get('verdict', {}).get('claims', []))} claims",
    lambda s, r: f"approved={r.get('critique', {}).get('approved')}"
))
graph.add_node("increment_revision", increment_revision)

graph.set_entry_point("planner")
graph.add_edge("planner", "research")
graph.add_edge("research", "extraction")
graph.add_edge("extraction", "injection_screen")
graph.add_edge("injection_screen", "embedding")
graph.add_edge("embedding", "analyst")
graph.add_edge("analyst", "bull")
graph.add_edge("analyst", "bear")
graph.add_edge("bull", "judge")
graph.add_edge("bear", "judge")
graph.add_edge("judge", "critic")

graph.add_conditional_edges(
    "critic",
    route_after_critic,
    {"end": END, "revise": "increment_revision"}
)
graph.add_edge("increment_revision", "judge")

app = graph.compile()


if __name__ == "__main__":
    result = app.invoke({
        "subject_name": "Anthropic",
        "lens": "job_seeker",
        "research_plan": [],
        "raw_research": [],
        "chunks": [],
        "insights": [],
        "bull_argument": "",
        "bear_argument": "",
        "verdict": {},
        "critique": {},
        "revision_count": 0
    })

    print("=== VERDICT ===")
    print(json.dumps(result["verdict"], indent=2))
    print()
    print("=== CRITIQUE ===")
    print(json.dumps(result["critique"], indent=2))
    print()
    print("=== INSIGHTS ===")
    print(json.dumps(result["insights"], indent=2))