import json
from collections import defaultdict
from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END
from llm_client import generate


class VantageState(TypedDict):
    subject_name: str
    lens: str
    research_plan: List[dict]
    raw_research: List[dict]
    chunks: List[dict]
    insights: List[dict]
    category_analysis: Dict[str, str]


ANALYST_SYSTEM_PROMPT = """You are an analyst agent for Vantage, a market intelligence tool.

You will be given a set of text chunks about a company or topic, grouped by
category. For EACH category, do two things:

1. Write a substantive analysis, 3-5 sentences, that actually synthesizes
   the specific facts, names, numbers, and details present in that
   category's content. Do not write generic filler, reference the real
   specifics given to you.
2. Rate the overall sentiment expressed in that category's content on a
   scale from -1 (very negative) to 1 (very positive), with up to 2 decimal
   places.

Respond with ONLY a JSON object, no markdown, no explanation, no code fences.
Format:
{
  "category_name": {"analysis": "...", "sentiment": 0.5},
  ...
}

Only include categories that were actually provided to you."""


def analyst_node(state: VantageState) -> dict:
    chunks = state["chunks"]

    by_category = defaultdict(list)
    for chunk in chunks:
        by_category[chunk["category"]].append(chunk["text"])

    category_counts = {cat: len(texts) for cat, texts in by_category.items()}
    summary_by_category = {
        cat: " ".join(texts)[:4000]
        for cat, texts in by_category.items()
    }

    user_prompt = json.dumps(summary_by_category)
    raw_output = generate(user_prompt, system_prompt=ANALYST_SYSTEM_PROMPT)

    cleaned = raw_output.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        analysis_by_category = json.loads(cleaned)
    except json.JSONDecodeError:
        print("[analyst_node] Could not parse analysis JSON, raw output was:")
        print(raw_output)
        analysis_by_category = {}

    insights = []
    category_analysis = {}

    for category, count in category_counts.items():
        insights.append({"metric_name": f"{category}_chunk_count", "value": count})

    for category, data in analysis_by_category.items():
        insights.append({"metric_name": f"{category}_sentiment", "value": data.get("sentiment", 0)})
        category_analysis[category] = data.get("analysis", "")

    return {"insights": insights, "category_analysis": category_analysis}


graph = StateGraph(VantageState)
graph.add_node("analyst", analyst_node)
graph.set_entry_point("analyst")
graph.add_edge("analyst", END)

app = graph.compile()


if __name__ == "__main__":
    test_chunks = [
        {"text": "Jobs at Anthropic including Technical CBRN-E Threat Investigator, AI Compliance Officer, Engineering Manager for Research Productivity, and Staff Software Engineer roles.", "category": "hiring"},
        {"text": "Anthropic launches Claude Science, a beta AI workbench that unifies research tools, generates auditable scientific artifacts, and accelerates discovery.", "category": "product"}
    ]

    result = app.invoke({
        "subject_name": "Anthropic",
        "lens": "job_seeker",
        "research_plan": [],
        "raw_research": [],
        "chunks": test_chunks,
        "insights": [],
        "category_analysis": {}
    })

    print(json.dumps(result, indent=2))