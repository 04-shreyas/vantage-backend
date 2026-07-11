import os
import time
import requests
from dotenv import load_dotenv
from progress_stream import push_update

load_dotenv()

BACKEND_API_SECRET = os.getenv("BACKEND_API_SECRET")
SAVE_TRACE_EDGE_FUNCTION_URL = os.getenv("SAVE_TRACE_EDGE_FUNCTION_URL")


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def save_agent_trace(report_id, agent_name, input_summary, output_summary, latency_ms, token_count):
    try:
        requests.post(
            SAVE_TRACE_EDGE_FUNCTION_URL,
            json={
                "report_id": report_id,
                "agent_name": agent_name,
                "input_summary": input_summary[:500],
                "output_summary": output_summary[:500],
                "latency_ms": latency_ms,
                "token_count": token_count
            },
            headers={"x-backend-secret": BACKEND_API_SECRET}
        )
    except Exception as e:
        print(f"[tracing] Failed to save trace for {agent_name}: {e}")


def traced_node(agent_name, node_fn, input_repr_fn, output_repr_fn):
    def wrapped(state):
        report_id = state.get("report_id", "unknown")
        push_update(report_id, f"{agent_name} started")
        start = time.time()
        result = node_fn(state)
        latency_ms = int((time.time() - start) * 1000)

        input_summary = input_repr_fn(state)
        output_summary = output_repr_fn(state, result)
        token_count = estimate_tokens(input_summary) + estimate_tokens(output_summary)

        save_agent_trace(report_id, agent_name, input_summary, output_summary, latency_ms, token_count)
        push_update(report_id, f"{agent_name} completed")
        return result
    return wrapped