def chunk_document(text, chunk_size, overlap):
    """
    Returns: normalized overlapping text chunks
    """
    words = text.split()
    if not words:
        return []

    step = chunk_size-overlap
    text_chunks = []

    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start+chunk_size])
        text_chunks.append(chunk)
        if start+chunk_size>=len(words):
            break
    return text_chunks
        
    
            
            
        