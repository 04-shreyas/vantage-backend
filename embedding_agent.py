import os
from typing import TypedDict, List
from dotenv import load_dotenv
from google import genai
from google.genai import types
from progress_stream import push_update

load_dotenv()

gemini_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

BATCH_SIZE = 99


class VantageState(TypedDict):
    report_id: str
    chunks: List[dict]


def embed_query(text: str) -> List[float]:
    result = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=1536
        )
    )
    return result.embeddings[0].values


def embed_batch(texts: List[str], task_type: str) -> List:
    try:
        result = gemini_client.models.embed_content(
            model="gemini-embedding-001",
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=1536
            )
        )
        return [emb.values for emb in result.embeddings]
    except Exception as e:
        print(f"[embedding_node] Batch failed, proceeding without embeddings for these chunks: {e}")
        return [None] * len(texts)


def embedding_node(state: VantageState) -> dict:
    chunks = state["chunks"]
    report_id = state.get("report_id")
    if not chunks:
        return {"chunks": chunks}

    texts = [c["text"] for c in chunks]
    all_embeddings = []
    total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_num, i in enumerate(range(0, len(texts), BATCH_SIZE), start=1):
        batch = texts[i:i + BATCH_SIZE]
        if report_id:
            push_update(report_id, f"embedding: batch {batch_num}/{total_batches}")
        embeddings = embed_batch(batch, task_type="RETRIEVAL_DOCUMENT")
        all_embeddings.extend(embeddings)

    succeeded = sum(1 for e in all_embeddings if e is not None)
    print(f"[embedding_node] {succeeded}/{len(all_embeddings)} chunks embedded successfully")

    updated_chunks = [
        {**chunk, "embedding": emb}
        for chunk, emb in zip(chunks, all_embeddings)
    ]

    return {"chunks": updated_chunks}