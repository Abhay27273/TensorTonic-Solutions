def recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    """
    Returns the fraction of unique expected ids found in the first k results.
    """
    topk_ids = set(retrieved_ids[:k])
    expected_set = set(expected_ids)
    found = topk_ids.intersection(expected_set)

    return len(found)/len(expected_set)
    
    