import re

ABSTENTION_ANSWER = "I don't know based on the provided context."
CITATION_PATTERN = r"\[([A-Za-z0-9][A-Za-z0-9_-]*)\]"

def validate_citations(answer, retrieved_ids):
    trimmed = answer.strip()
    if not trimmed:
        return {"answer": ABSTENTION_ANSWER, "citations": []}

    raw_citations = re.findall(CITATION_PATTERN, trimmed)
    unique_citations = []
    for cid in raw_citations:
        if cid not in unique_citations:
            unique_citations.append(cid)

    allowed_ids = set(retrieved_ids)
    if not unique_citations or any(cid not in allowed_ids for cid in unique_citations):
        return {"answer": ABSTENTION_ANSWER, "citations": []}

    return {"answer": trimmed, "citations": unique_citations}