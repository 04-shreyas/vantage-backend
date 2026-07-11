import os
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

gemini_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

CORROBORATION_THRESHOLD = 0.7
LINK_THRESHOLD = 0.55


def embed_claim(text: str) -> list:
    result = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=1536
        )
    )
    return result.embeddings[0].values


def cosine_similarity(a: list, b: list) -> float:
    a = np.array(a)
    b = np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_source_counts(state: dict) -> dict:
    chunks = state.get("chunks", [])
    verdict = state.get("verdict", {})
    claims = verdict.get("claims", [])

    chunk_embeddings = [(c.get("embedding"), c) for c in chunks if c.get("embedding")]

    for claim in claims:
        claim_text = claim.get("text", "")
        if not claim_text or not chunk_embeddings:
            claim["source_count"] = 0
            claim["source_urls"] = []
            continue

        try:
            claim_embedding = embed_claim(claim_text)
        except Exception as e:
            print(f"[source_counter] Failed to embed claim: {e}")
            claim["source_count"] = 1
            claim["source_urls"] = []
            continue

        all_scored = [
            (cosine_similarity(claim_embedding, embedding), chunk)
            for embedding, chunk in chunk_embeddings
        ]
        all_scored.sort(key=lambda x: x[0], reverse=True)

        claim["source_count"] = sum(1 for sim, _ in all_scored if sim >= CORROBORATION_THRESHOLD)

        seen_urls = []
        for sim, chunk in all_scored:
            if sim < LINK_THRESHOLD:
                break
            url = chunk.get("source_url", "")
            if url and url not in seen_urls:
                seen_urls.append(url)
            if len(seen_urls) >= 3:
                break

        claim["source_urls"] = seen_urls

    verdict["claims"] = claims
    state["verdict"] = verdict
    return state