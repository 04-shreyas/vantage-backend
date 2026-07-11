import queue as queue_lib
from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from full_pipeline import app as pipeline_app
from save_to_supabase import save_report_results
from rag_client import search_report_chunks, save_chat_message
from embedding_agent import embed_query
from llm_client import generate
from source_counter import compute_source_counts
from progress_stream import create_stream, get_stream, close_stream
from save_to_supabase import save_report_results, mark_report_failed

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://vantage-live.lovable.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ReportRequest(BaseModel):
    report_id: str
    subject_name: str
    lens: str


def run_pipeline_and_save(report_id: str, subject_name: str, lens: str):
    try:
        result = pipeline_app.invoke({
            "report_id": report_id,
            "subject_name": subject_name,
            "lens": lens,
            "research_plan": [],
            "raw_research": [],
            "chunks": [],
            "insights": [],
            "category_analysis": {},
            "bull_argument": "",
            "bear_argument": "",
            "verdict": {},
            "critique": {},
            "revision_count": 0
        })
        result = compute_source_counts(result)

        if len(result.get("chunks", [])) == 0:
            raise RuntimeError("Pipeline completed but produced zero chunks, treating as a failure rather than a valid empty report.")

        save_report_results(report_id, result)
        close_stream(report_id, final_message="complete")
    except Exception as e:
        print(f"[run_pipeline_and_save] Pipeline failed for report {report_id}: {e}")
        mark_report_failed(report_id)
        close_stream(report_id, final_message="failed")


@app.post("/generate-report")
def generate_report(req: ReportRequest, background_tasks: BackgroundTasks):
    create_stream(req.report_id)
    background_tasks.add_task(run_pipeline_and_save, req.report_id, req.subject_name, req.lens)
    return {"status": "started", "report_id": req.report_id}


@app.get("/generate-report/stream/{report_id}")
def stream_progress(report_id: str):
    def event_generator():
        q = get_stream(report_id)
        if q is None:
            yield "data: no active stream\n\n"
            return
        while True:
            try:
                message = q.get(timeout=180)
            except queue_lib.Empty:
                yield "data: timeout\n\n"
                break
            yield f"data: {message}\n\n"
            if message == "complete":
                break

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/")
def health_check():
    return {"status": "ok"}


class ChatRequest(BaseModel):
    report_id: str
    question: str
    lens: str = "general"


CHAT_SYSTEM_PROMPT = """You are the chat assistant for a Vantage report.

Answer the user's question using ONLY the provided source excerpts below.
If the excerpts don't contain enough information to answer, say so plainly,
do not make up information. Keep answers concise, 2-4 sentences, and mention
which category (hiring, product, news, funding, public_sentiment) the
supporting information came from.

Frame your answer according to the lens provided:
- "job_seeker": answer from the perspective of someone considering working
  here or preparing for an interview.
- "investor": answer from the perspective of someone evaluating this as an
  investment.
- "general": answer neutrally, no specific audience framing."""


@app.post("/chat")
def chat(req: ChatRequest):
    try:
        query_embedding = embed_query(req.question)
        chunks = search_report_chunks(req.report_id, query_embedding, req.question, match_count=8)

        context = "\n".join(f"[{c['category']}] {c['text']}" for c in chunks)
        user_prompt = f"Lens: {req.lens}\nQuestion: {req.question}\n\nSource excerpts:\n{context}"
        answer = generate(user_prompt, system_prompt=CHAT_SYSTEM_PROMPT)

        save_chat_message(req.report_id, "user", req.question)
        save_chat_message(req.report_id, "assistant", answer)

        return {"answer": answer, "sources_used": len(chunks)}
    except Exception as e:
        print(f"[chat] Failed to answer question for report {req.report_id}: {e}")
        return {
            "answer": "Sorry, I couldn't process that question right now. Please try again in a moment.",
            "sources_used": 0,
            "error": True
        }