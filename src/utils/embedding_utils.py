import os
import numpy as np
from typing import List
from openai import AsyncOpenAI
from dotenv import load_dotenv
load_dotenv()

EMB_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")

_client = None
def client():
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _client

async def embed(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 3072), dtype=np.float32)
    
    # Normalize texts to ensure they're valid strings
    # Replace None/empty with placeholder to maintain 1:1 mapping
    normalized_texts = []
    for t in texts:
        if t is None or (isinstance(t, str) and not t.strip()):
            normalized_texts.append("empty")  # placeholder for empty texts
        else:
            normalized_texts.append(str(t).strip())
    
    resp = await client().embeddings.create(model=EMB_MODEL, input=normalized_texts)
    vecs = [d.embedding for d in resp.data]
    return np.asarray(vecs, dtype=np.float32)

def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # a: [N, D], b: [M, D] -> [N, M]
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return a_norm @ b_norm.T
