import math


def retrieve_top_k(query_embedding, chunks, k):
    """
    Returns: ranked copies of the k most similar chunk records with scores
    """

    q_norm = math.sqrt(sum(vec*vec for vec in query_embedding))
    scored = []

    for i, chunk in enumerate(chunks):
        c = chunk["embedding"]
        c_norm = math.sqrt(sum(vec*vec for vec in c))
        if q_norm ==0 or c_norm ==0:
            score = 0.0
        else:
            dot = sum(a*b for a, b in zip(query_embedding, c))
            score = dot/(q_norm*c_norm)

        record = dict(chunk)
        record["score"] = score 
        scored.append((score, i, record))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [x[2] for x in scored[:k]]
    
        
                      
                
                
        


    