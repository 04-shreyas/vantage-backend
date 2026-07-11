import json
from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END
from llm_client import generate


class VantageState(TypedDict):
    verdict: Dict
    category_analysis: Dict[str, str]
    critique: Dict


CRITIC_SYSTEM_PROMPT = """You are the Critic Agent for Vantage, a market intelligence tool.

You will receive a verdict (a summary and a list of claims with confidence
levels) and a category_analysis object containing the synthesized research
findings for each category the verdict was based on.

Your job: check each claim against the relevant category's analysis. For
each claim, decide:
- "supported": the category analysis actually contains evidence for this claim
- "unsupported": the claim goes beyond what the category analysis actually says

If a claim's confidence level looks wrong given how well it's supported
(e.g. marked "high" but actually only weakly supported), note the
corrected confidence level.

Respond with ONLY a JSON object, no markdown, no explanation, no code fences.
Format:
{
  "approved": true or false,
  "claim_reviews": [
    {"text": "...", "status": "supported", "corrected_confidence": null},
    {"text": "...", "status": "unsupported", "corrected_confidence": "low"}
  ],
  "notes": "short explanation of your overall judgment"
}

Set "approved" to false only if one or more claims are unsupported AND
were marked "high" confidence, since that's the dangerous combination,
a confident claim with no real backing."""


def critic_node(state: VantageState) -> dict:
    user_prompt = json.dumps({
        "verdict": state["verdict"],
        "category_analysis": state.get("category_analysis", {})
    })

    raw_output = generate(user_prompt, system_prompt=CRITIC_SYSTEM_PROMPT)

    cleaned = raw_output.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        critique = json.loads(cleaned)
    except json.JSONDecodeError:
        print("[critic_node] Could not parse critique JSON, raw output was:")
        print(raw_output)
        critique = {"approved": False, "claim_reviews": [], "notes": "Parse error"}

    return {"critique": critique}


graph = StateGraph(VantageState)
graph.add_node("critic", critic_node)
graph.set_entry_point("critic")
graph.add_edge("critic", END)

app = graph.compile()