from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_chunks(chunks):
    
    embeddings = model.encode(chunks)
    return embeddings


def embed_query(question):
    
    embedding = model.encode([question])
    return embedding[0]

