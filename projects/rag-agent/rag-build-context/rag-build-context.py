def build_context(retrieved_chunks, max_words):
    """
    Returns: labeled context containing the longest ranked prefix that fits
    """
    blocks = []
    total_words = 0

    for chunk in retrieved_chunks:
        chunk_words = len(chunk["text"].split())
        if total_words + chunk_words>max_words:
            break
        blocks.append(f"[{chunk['id']}]\n{chunk['text']}")
        total_words+=chunk_words

    return "\n\n".join(blocks)