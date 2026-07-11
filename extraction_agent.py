import re
from typing import TypedDict, List
from langgraph.graph import StateGraph, END


class VantageState(TypedDict):
    subject_name: str
    lens: str
    research_plan: List[dict]
    raw_research: List[dict]
    chunks: List[dict]


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_into_chunks(text: str, max_length: int = 2000) -> List[str]:
    words = text.split(" ")
    chunks = []
    current = []
    current_len = 0

    for word in words:
        current_len += len(word) + 1
        current.append(word)
        if current_len >= max_length:
            chunks.append(" ".join(current))
            current = []
            current_len = 0

    if current:
        chunks.append(" ".join(current))

    return chunks


def extraction_node(state: VantageState) -> VantageState:
    raw_research = state["raw_research"]
    chunks = []

    for item in raw_research:
        cleaned = clean_text(item.get("content", ""))
        if not cleaned:
            continue

        for piece in split_into_chunks(cleaned):
            chunks.append({
                "text": piece,
                "source_url": item.get("url", ""),
                "category": item.get("category", "general"),
                "title": item.get("title", "")
            })

    state["chunks"] = chunks
    return state


graph = StateGraph(VantageState)
graph.add_node("extraction", extraction_node)
graph.set_entry_point("extraction")
graph.add_edge("extraction", END)

app = graph.compile()


if __name__ == "__main__":
    test_raw_research = [
        {
            "category": "hiring",
            "query": "test",
            "title": "Anthropic: Jobs - LinkedIn",
            "url": "https://www.linkedin.com/company/anthropicresearch/jobs",
            "content": "Jobs at Anthropic including Technical CBRN-E Threat Investigator, AI Compliance Officer, Engineering Manager for Research Productivity, and Staff Software Engineer roles."
        },
        {
            "category": "product",
            "query": "test",
            "title": "Anthropic Release Notes - Recent Updates",
            "url": "https://releasebot.io/updates/anthropic",
            "content": "Anthropic launches Claude Science, a beta AI workbench for scientists that unifies research tools, generates auditable scientific artifacts, and accelerates discovery."
        }
    ]

    result = app.invoke({
        "subject_name": "Anthropic",
        "lens": "job_seeker",
        "research_plan": [],
        "raw_research": test_raw_research,
        "chunks": []
    })

    for chunk in result["chunks"]:
        print(f"[{chunk['category']}] {chunk['title']}")
        print(chunk['text'])
        print("---")