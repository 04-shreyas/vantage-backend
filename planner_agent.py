import json
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from llm_client import generate


class VantageState(TypedDict):
    subject_name: str
    lens: str
    research_plan: List[dict]


PLANNER_SYSTEM_PROMPT = """You are a research planning agent for Vantage, a market intelligence tool.

Given a company or topic name and a "lens" (job_seeker, general, or investor),
produce a THOROUGH, multi-angle research plan, the kind a real research
analyst would use, not a shallow overview.

Categories to use: news, funding, hiring, product, public_sentiment

For EACH of the 5 categories, produce 3 to 4 distinct, specific queries that
explore genuinely different angles within that category, not near-duplicates
of each other. For example, under "hiring": one query on overall hiring
volume and trends, one on specific role types or departments, one on the
interview or hiring process itself, one on compensation or benefits. Apply
this same "multiple distinct angles" standard to every category.

If the lens is "job_seeker", weight the plan toward hiring, product
direction, and engineering culture signals with even more queries in those
categories, since the user is likely prepping for a job interview at this
company.

Never include a specific year in a query, you cannot reliably know the
current date. Use words like "latest" or "recent" instead.

Respond with ONLY a JSON array, no markdown, no explanation, no code fences.
Each item must look like: {"category": "news", "query": "..."}

Produce 15 to 20 items total, genuinely covering distinct angles, not
repeating the same query with slightly different wording."""

def planner_node(state: VantageState) -> VantageState:
    subject = state["subject_name"]
    lens = state["lens"]

    user_prompt = f"Company or topic: {subject}\nLens: {lens}"
    raw_output = generate(user_prompt, system_prompt=PLANNER_SYSTEM_PROMPT)

    cleaned = raw_output.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        plan = json.loads(cleaned)
    except json.JSONDecodeError:
        print("[planner_node] Could not parse JSON, raw output was:")
        print(raw_output)
        plan = []

    state["research_plan"] = plan
    return state


graph = StateGraph(VantageState)
graph.add_node("planner", planner_node)
graph.set_entry_point("planner")
graph.add_edge("planner", END)

app = graph.compile()


if __name__ == "__main__":
    result = app.invoke({
        "subject_name": "Anthropic",
        "lens": "job_seeker",
        "research_plan": []
    })
    print(json.dumps(result["research_plan"], indent=2))