from rag_sorm.config import settings
from rag_sorm.embeddings.model import get_embedding_model
from rag_sorm.vectorstore.client import get_qdrant_client
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
)

def search_chunks(question, top_k=20, document_id=None, min_score=None):
    model = get_embedding_model()
    client = get_qdrant_client()
    
    qvec = model.encode(question, normalize_embeddings=True).tolist()

    query_filter = None
    if document_id:
        query_filter = Filter(must=[
            FieldCondition(key="document_id", match=MatchValue(value=document_id))
        ])

    hits = client.query_points(
        collection_name=settings.collection_name,
        query=qvec,
        limit=top_k,
        query_filter=query_filter,
        score_threshold=min_score,   # None = без порога
        with_payload=True,
    ).points
    return [
        {
            "score": h.score,
            "text": h.payload["text"],
            "meta": {k: v for k, v in h.payload.items() if k != "text"},
        }
        for h in hits
    ]