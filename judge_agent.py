import json
from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END
from llm_client import generate


class VantageState(TypedDict):
    subject_name: str
    bull_argument: str
    bear_argument: str
    insights: List[dict]
    category_analysis: Dict[str, str]
    lens: str
    verdict: Dict


JUDGE_SYSTEM_PROMPT = """You are the Judge Agent for Vantage, a market intelligence tool.

You will receive: a Bull argument (strongest positive case), a Bear argument
(strongest risk case), quantitative insights (chunk counts and sentiment
scores by category), a category_analysis object containing a substantive
written analysis for each research category, and a "lens" describing who
this report is for.

Frame your summary according to the lens:
- "job_seeker": frame implications for someone considering working here or
  preparing for an interview, emphasize hiring signals, culture, growth
  trajectory, and anything relevant to someone evaluating this as an employer.
- "investor": frame implications for someone evaluating this as an
  investment, emphasize financial signals, market position, and risk to
  capital.
- "general": stay neutral and balanced, no specific audience framing.

Your job:
1. Write a genuinely thorough summary verdict, organized as one short
   paragraph per research category present in category_analysis, each
   paragraph synthesizing that category's real analysis with relevant
   points from the Bull and Bear arguments where they touch on it. This
   should read like a real analyst's report, specific and detailed, not a
   generic few-sentence blurb. Note explicitly anywhere Bull and Bear
   disagreed, and which side you weighted more heavily and why.
2. Extract 3-4 distinct, specific factual claims PER CATEGORY present in
   category_analysis, aiming for 12-20 claims total across all categories,
   not a small flat capped list. For each claim, assign a confidence level:
   "high" if concrete and verifiable, "medium" if a reasonable inference,
   "low" if speculative or weakly supported.

Respond with ONLY a JSON object, no markdown, no explanation, no code fences.
Format:
{
  "summary": "...",
  "claims": [
    {"text": "...", "confidence": "high"},
    {"text": "...", "confidence": "medium"}
  ]
}"""


def judge_node(state: VantageState) -> dict:
    payload = {
        "bull_argument": state["bull_argument"],
        "bear_argument": state["bear_argument"],
        "insights": state["insights"],
        "category_analysis": state.get("category_analysis", {}),
        "lens": state.get("lens", "general")
    }

    existing_critique = state.get("critique")
    if existing_critique:
        payload["previous_critique"] = existing_critique
        payload["instruction"] = (
            "Your previous verdict was reviewed and NOT approved. Revise it: "
            "lower confidence on any claim the critic marked unsupported, or "
            "remove claims that cannot be substantiated. Address the critic's "
            "notes directly."
        )

    user_prompt = json.dumps(payload)
    raw_output = generate(user_prompt, system_prompt=JUDGE_SYSTEM_PROMPT)

    cleaned = raw_output.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        verdict = json.loads(cleaned)
    except json.JSONDecodeError:
        print("[judge_node] Could not parse verdict JSON, raw output was:")
        print(raw_output)
        verdict = {"summary": "", "claims": []}

    return {"verdict": verdict}


graph = StateGraph(VantageState)
graph.add_node("judge", judge_node)
graph.set_entry_point("judge")
graph.add_edge("judge", END)

app = graph.compile()