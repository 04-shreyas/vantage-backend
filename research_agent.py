import os
import time
from typing import TypedDict, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from tavily import TavilyClient
from langgraph.graph import StateGraph, END

load_dotenv()

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


class VantageState(TypedDict):
    subject_name: str
    lens: str
    research_plan: List[dict]
    raw_research: List[dict]


def run_single_query(item: dict) -> tuple:
    category = item.get("category", "general")
    query = item.get("query", "")
    results_list = []

    try:
        results = tavily_client.search(query=query, max_results=5, search_depth="advanced")
        for r in results.get("results", []):
            results_list.append({
                "category": category,
                "query": query,
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": r.get("content", "")
            })
        return True, results_list
    except Exception as e:
        print(f"[research_node] Search failed for '{query}': {e}")
        return False, results_list


def research_node(state: VantageState) -> dict:
    plan = state["research_plan"]
    raw_research = []
    succeeded = 0
    failed = 0
    start = time.time()

    with ThreadPoolExecutor(max_workers=max(len(plan), 1)) as executor:
        futures = [executor.submit(run_single_query, item) for item in plan]
        for future in as_completed(futures):
            ok, results = future.result()
            if ok:
                succeeded += 1
            else:
                failed += 1
            raw_research.extend(results)

    elapsed = time.time() - start
    print(f"[research_node] {succeeded} succeeded, {failed} failed out of {len(plan)} queries, in {elapsed:.2f}s")

    if len(plan) > 0 and succeeded == 0:
        raise RuntimeError(
            f"Research failed completely: all {len(plan)} queries errored. "
            f"Check TAVILY_API_KEY and network connectivity."
        )

    return {"raw_research": raw_research}


graph = StateGraph(VantageState)
graph.add_node("research", research_node)
graph.set_entry_point("research")
graph.add_edge("research", END)

app = graph.compile()