from config import settings
from vectorstore.client import get_qdrant_client

client = get_qdrant_client()

records, _ = client.scroll(
    collection_name=settings.collection_name,
    limit=10,
    with_payload=True,
    with_vectors=False,
)

for record in records:
    print(
        {
            "id": record.id,
            "document_id": record.payload.get("document_id"),
            "title": record.payload.get("title"),
            "section": record.payload.get("section"),
            "text": record.payload.get("text", "")[:150],
        }
    )
