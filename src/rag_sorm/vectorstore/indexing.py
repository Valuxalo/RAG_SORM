import uuid
from tqdm import tqdm

from qdrant_client.models import FieldCondition, Filter, MatchValue, PointStruct
from rag_sorm.config import settings
from rag_sorm.embeddings.model import get_embedding_model
from rag_sorm.vectorstore.client import get_qdrant_client
from rag_sorm.vectorstore.collection import create_collection


def index_chunks(chunks, client, batch_size=32):
    model = get_embedding_model()
    starts = range(0, len(chunks), batch_size)
    with tqdm(total=len(chunks), desc="Индексация", unit="чанк") as bar:
        for i in starts:
            batch = chunks[i : i + batch_size]
            texts = [c["text"] for c in batch]

            vectors = model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,  # для косинусной близости
            )

            points = []
            for offset, (chunk, vec) in enumerate(zip(batch, vectors, strict=True)):
                chunk_index = i + offset
                key = f"{chunk['meta']['document_id']}:{chunk_index}"
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, key))

                points.append(
                    PointStruct(
                        id=point_id,
                        vector=vec.tolist(),
                        payload={**chunk["meta"], "text": chunk["text"]},
                    )
                )

            client.upload_points(
                collection_name=settings.collection_name,
                points=points,
                batch_size=100,
            )
            bar.update(len(batch))


def document_exists(client, document_id: str) -> bool:

    records, _ = client.scroll(
        collection_name=settings.collection_name,
        scroll_filter=Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                )
            ]
        ),
        limit=1,
        with_payload=False,
        with_vectors=False,
    )

    return len(records) > 0
