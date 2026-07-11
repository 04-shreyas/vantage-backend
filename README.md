# Vantage

**Autonomous market intelligence platform.** A team of AI agents researches a company or topic, debates the evidence from opposing angles, and produces a confidence-scored report with real source citations and a grounded chat interface, all triggered automatically from a single form submission.

This repository contains the backend: an 8-agent LangGraph pipeline wrapped in FastAPI. The frontend is a separate React/Supabase app built with Lovable.

---

## What makes this different

Most "AI research" tools produce a single confident summary from one model pass. Vantage doesn't:

- **Adversarial debate, not one-sided summary.** A Bull Agent and a Bear Agent independently argue the strongest positive and strongest risk-focused interpretation of the same evidence, with no visibility into each other's output. A Judge Agent weighs both and produces a final verdict, explicitly noting where they disagreed.
- **A reflection loop, not a single pass.** A Critic Agent checks the Judge's claims against the actual research before anything ships, and sends weak claims back for revision.
- **Confidence that means something.** Every claim is tagged high/medium/low by the Judge and Critic's reasoning, *and* independently corroborated by counting how many retrieved chunks are semantically similar to that claim, via embedding similarity, not just an LLM's self-reported confidence.
- **Real citations.** Claims link back to the actual source URLs that support them, computed the same way, by embedding similarity between the claim and the source material, since the Judge paraphrases rather than quoting directly.
- **Lens-aware output.** The same evidence is reframed differently depending on who's asking, a job seeker prepping for an interview gets different emphasis than an investor evaluating the company.

---

## Architecture

```
User input (company/topic + lens)
        |
   Planner Agent          -> generates 15-20 targeted research queries across 5 categories
        |
   Research Agent          -> runs all queries in parallel (ThreadPoolExecutor), via Tavily
        |
   Extraction Agent        -> cleans and chunks raw results
        |
   Injection Screen        -> flags and drops content resembling prompt injection attempts
        |
   Embedding Agent         -> batch-embeds chunks (Gemini, 1536-dim, matches pgvector schema)
        |
   Analyst Agent           -> per-category synthesis + sentiment scoring
        |
     /      \
 Bull Agent  Bear Agent    -> parallel, independent, opposing arguments
        \      /
   Judge Agent              -> lens-aware synthesis, 12-20 claims, confidence per claim
        |
   Critic Agent              -> checks claims against evidence, approves or sends back to Judge
        |                        (capped at 2 revisions)
   Source Counter            -> embedding-similarity corroboration count + citation URLs per claim
        |
   Results saved to Supabase, report marked complete
```

Every node is traced (latency, token estimate, input/output summary) and streamed live to the frontend as it runs, so the user watches the pipeline progress in real time rather than staring at a static spinner.

---

## RAG and chat

- **Hybrid search**: vector similarity (pgvector) combined with Postgres full-text search via **Reciprocal Rank Fusion**, so both semantic matches and exact keyword matches contribute to what gets retrieved.
- **Retrieval evaluation harness** (`eval_retrieval.py`, `eval_set.py`): 15 category-precision test questions, automatically scored. Real measured results: ~67% top-1 category accuracy with full hybrid search, degrading gracefully to keyword-only matching (no false errors) when embeddings are unavailable.
- **Chat is grounded, not freeform.** Every answer is generated only from retrieved chunks for that specific report, with the lens applied to how the answer is framed, and every exchange is logged.

---

## Reliability

- **LLM provider routing**: requests are sized before sending, small requests go to Groq (fast), requests likely to exceed Groq's free-tier token limit route straight to Gemini instead of wasting a failed attempt. Any unexpected Groq failure falls back to Gemini automatically, with one retry on transient errors.
- **Failure states are real.** If the pipeline fails for any reason, the report is explicitly marked `failed`, not left silently `pending` forever, and the frontend shows a retry option rather than a stuck loading state.
- **Empty-result protection.** If research returns zero usable results, or extraction produces zero chunks, the pipeline raises rather than silently completing an empty report.
- **Graceful degradation on embedding quota limits.** If the embedding API is rate-limited, affected chunks are simply stored without an embedding, still fully searchable via keyword, rather than blocking the whole report.

---

## Tech stack

- **Orchestration**: LangGraph (StateGraph, conditional edges, parallel branches)
- **API**: FastAPI, server-sent events for live progress streaming
- **LLMs**: Groq (`openai/gpt-oss-120b`) primary, Google Gemini (`gemini-3.5-flash`) fallback
- **Embeddings**: Google `gemini-embedding-001` (1536 dimensions)
- **Search**: Tavily
- **Database**: Supabase (Postgres + pgvector), accessed via Edge Functions rather than direct connection
- **Frontend**: React, built and hosted via Lovable

---

## Project structure

```
llm_client.py          Provider-routed LLM calls (Groq primary, Gemini fallback)
planner_agent.py        Research plan generation
research_agent.py       Parallel query execution via Tavily
extraction_agent.py     Chunk cleaning and splitting
injection_screen.py     Prompt injection pattern screening
embedding_agent.py      Batch embedding + query embedding
analyst_agent.py        Per-category synthesis and sentiment
bull_bear_agents.py     Parallel adversarial argument generation
judge_agent.py          Lens-aware synthesis and claim extraction
critic_agent.py         Claim verification and revision routing
source_counter.py       Embedding-similarity confidence and citations
tracing.py              Per-node latency/token logging
progress_stream.py      Live progress broadcast for SSE
full_pipeline.py        The complete wired LangGraph StateGraph
main.py                 FastAPI app: /generate-report, /chat, streaming endpoint
save_to_supabase.py     Writes results via Supabase Edge Functions
rag_client.py           Search and chat-message Edge Function calls
eval_set.py             Retrieval evaluation test questions
eval_retrieval.py       Automated retrieval evaluation harness
```

---

## Running locally

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Create a `.env` file:

```
GROQ_API_KEY=
GOOGLE_API_KEY=
TAVILY_API_KEY=
BACKEND_API_SECRET=
SAVE_REPORT_EDGE_FUNCTION_URL=
SEARCH_EDGE_FUNCTION_URL=
SAVE_CHAT_EDGE_FUNCTION_URL=
SAVE_TRACE_EDGE_FUNCTION_URL=
UPDATE_STATUS_EDGE_FUNCTION_URL=
```

```bash
uvicorn main:app --reload --port 8000
```

## API

- `POST /generate-report` — `{report_id, subject_name, lens}`, runs the full pipeline as a background task
- `GET /generate-report/stream/{report_id}` — server-sent events, live agent progress
- `POST /chat` — `{report_id, question, lens}`, grounded Q&A over that report's retrieved content
- `GET /` — health check

---

## Known limitations

- Embedding generation depends on Google AI Studio's free-tier quota, high-volume testing in a short window can exhaust it; the system degrades gracefully but citation coverage is reduced when this happens.
- Injection screening is pattern-based, a reasonable first line of defense, not a trained classifier, so it catches obvious attempts, not sophisticated ones.
- The "trend" chart shows real sentiment per category, but only becomes a genuine time series once the same subject has been researched more than once.

---

Built by [Shreyas](https://github.com/04-shreyas).