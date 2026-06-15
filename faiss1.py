import faiss
import numpy as np
from pdfreader import extract_text, chunk_text
from embeddings import embed_chunks, embed_query


def build_faiss_index(embeddings):
    
    embeddings_np = np.array(embeddings).astype("float32")
    dimension = embeddings_np.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings_np)

    print(f"FAISS index built with {index.ntotal} vectors")
    return index


def search(query, index, chunks, top_k=3):
   
    query_vector = embed_query(query)
    query_np = np.array([query_vector]).astype("float32")
    distances, indices = index.search(query_np, top_k)

    results = []
    for i, idx in enumerate(indices[0]):
        results.append({
            "chunk": chunks[idx],
            "distance": distances[0][i],
            "index": idx
        })

    return results


