import math


def create_chunk_embeddings(chunks, token_embeddings, attention_masks):
    results = []

    for chunk, vectors, mask in zip(chunks, token_embeddings, attention_masks):
        active_vectors = [vec for vec, m in zip(vectors, mask) if m == 1]
        dim = len(active_vectors[0])
        count = len(active_vectors)

        mean_vec = [
            sum(vec[d] for vec in active_vectors) / count
            for d in range(dim)
        ]

        norm = math.sqrt(sum(val * val for val in mean_vec))
        if norm > 0:
            embedding = [val / norm for val in mean_vec]
        else:
            embedding = [0.0] * dim

        record = dict(chunk)
        record["embedding"] = embedding
        results.append(record)

    return results