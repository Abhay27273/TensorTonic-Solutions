def merge_most_frequent(ids: list, new_id: int) -> tuple:
    """
    Returns (pair, new_ids): the most frequent neighbouring pair and the list with it merged.
    """
    counts = {}

    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1

    best_pair = max(counts, key=counts.get)

    new_ids = []
    i = 0
    n = len(ids)
    while i<n:
        if i<n-1 and (ids[i], ids[i+1]) == best_pair:
            new_ids.append(new_id)
            i+=2
        else:
            new_ids.append(ids[i])
            i+=1
    return (best_pair, new_ids)

    