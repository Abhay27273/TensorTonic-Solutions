import math


def create_chunk_embeddings(chunks, token_embeddings, attention_masks):
    results = []

    for chunk, vector, mask in zip(chunks, token_embeddings, attention_masks):
        active_vector = [vec for vec, m in zip(vector,mask) if m ==1]
        dim = len(active_vector[0])
        count = len(active_vector)

        mean_vec = [sum(vec[d] for vec in active_vector)/count for d in range(dim)]
        ##l2 norm

        norm = math.sqrt(sum(val*val for val in mean_vec))

        if norm>0:
           embedding = [val/norm for val in mean_vec]
        else:
           embedding = [0.0]*dim

        record = dict(chunk)
        record["embedding"] = embedding 
        results.append(record)

    return results

        