import re

INJECTION_PATTERNS = [
    r"ignore (all |the )?(previous|prior|above) instructions",
    r"disregard (all |the )?(previous|prior|above)",
    r"you are now (a|an) ",
    r"system prompt",
    r"new instructions?:",
    r"act as (if you are|a) ",
    r"forget (everything|all) (you|that)",
    r"override your (instructions|programming)",
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def screen_chunk(text: str) -> bool:
    return any(pattern.search(text) for pattern in COMPILED_PATTERNS)


def injection_screen_node(state: dict) -> dict:
    chunks = state.get("chunks", [])
    screened_chunks = []
    flagged_count = 0

    for chunk in chunks:
        is_flagged = screen_chunk(chunk.get("text", ""))
        if is_flagged:
            flagged_count += 1
        screened_chunks.append({**chunk, "flagged": is_flagged})

    if flagged_count > 0:
        print(f"[injection_screen] Flagged {flagged_count} of {len(chunks)} chunks")

    clean_chunks = [c for c in screened_chunks if not c.get("flagged")]
    return {"chunks": clean_chunks}