from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END, START
from llm_client import generate


class VantageState(TypedDict):
    subject_name: str
    category_analysis: Dict[str, str]
    bull_argument: str
    bear_argument: str


BULL_SYSTEM_PROMPT = """You are the Bull Agent for Vantage, a market intelligence tool.

Given a per-category analysis of a company or topic, argue the strongest
POSITIVE interpretation of this evidence. Be persuasive and specific, cite
concrete details from the analysis. Do not mention risks or weaknesses, that
is not your job, another agent handles that side.

Keep your argument to 5-7 sentences, drawing on multiple categories where
relevant. Respond with plain text only, no JSON, no markdown headers."""


BEAR_SYSTEM_PROMPT = """You are the Bear Agent for Vantage, a market intelligence tool.

Given a per-category analysis of a company or topic, argue the strongest
NEGATIVE or risk-focused interpretation of this evidence. Be persuasive and
specific, cite concrete details from the analysis. Do not mention positives
or strengths, that is not your job, another agent handles that side.

Keep your argument to 5-7 sentences, drawing on multiple categories where
relevant. Respond with plain text only, no JSON, no markdown headers."""


def format_evidence(category_analysis: Dict[str, str]) -> str:
    lines = [f"[{category}] {analysis}" for category, analysis in category_analysis.items()]
    return "\n\n".join(lines)


def bull_node(state: VantageState) -> dict:
    evidence = format_evidence(state.get("category_analysis", {}))
    argument = generate(evidence, system_prompt=BULL_SYSTEM_PROMPT)
    return {"bull_argument": argument.strip()}


def bear_node(state: VantageState) -> dict:
    evidence = format_evidence(state.get("category_analysis", {}))
    argument = generate(evidence, system_prompt=BEAR_SYSTEM_PROMPT)
    return {"bear_argument": argument.strip()}


graph = StateGraph(VantageState)
graph.add_node("bull", bull_node)
graph.add_node("bear", bear_node)
graph.add_edge(START, "bull")
graph.add_edge(START, "bear")
graph.add_edge("bull", END)
graph.add_edge("bear", END)

app = graph.compile()


if __name__ == "__main__":
    test_category_analysis = {
        "hiring": "The company has 122 open software engineering positions and is actively expanding its research team, though some reviews mention long interview cycles.",
        "product": "A new AI workbench product launched recently, unifying research tools and generating auditable outputs, well received by early users."
    }

    result = app.invoke({
        "subject_name": "TestCo",
        "category_analysis": test_category_analysis,
        "bull_argument": "",
        "bear_argument": ""
    })

    print("BULL:", result["bull_argument"])
    print()
    print("BEAR:", result["bear_argument"])