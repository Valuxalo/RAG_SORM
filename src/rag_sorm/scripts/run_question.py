from rag_sorm.retrieval.search import search_chunks

# question = "Команда информации о кодах соединений в 86 приказе."

# history = []

# # Получаем релевантные чанки
# ranked = retrieve(question, history, document_id="prikaz_86")

# # Формируем контекст для LLM
# chunks = ranked[:5]

# for i, chunk in enumerate(chunks, 1):
#     print(f"--- CHUNK {i} ---")
#     print("Текст:", chunk.get("text") or chunk.get("content") or chunk.get("page_content"))
#     print("Score:", chunk.get("score"))
#     print("Metadata:", chunk.get("meta"))
#     print()

# q = "Какие КПД в 573 приказе"
# hits = search_chunks(q, top_k=5, document_id="prikaz_573")
# print("найдено чанков:", len(hits))
# for h in hits:
#     m = h["meta"]
#     print(m.get("order_number"), repr(m.get("section")), m.get("points"), h["text"][:80].replace("\n", " "))


hits = search_chunks("Команда закрепления КСЛ за группой", top_k=20, document_id="prikaz_645")
print(len(hits))


# from collections import Counter
# from rag_sorm.config import settings
# from rag_sorm.vectorstore.client import get_qdrant_client

# client = get_qdrant_client()

# pts, offset = [], None
# while True:
#     batch, offset = client.scroll(
#         settings.collection_name, limit=500, offset=offset,
#         with_payload=True, with_vectors=False,
#     )
#     pts += batch
#     if offset is None:
#         break

# print("всего точек:", len(pts))
# for key, n in sorted(
#     Counter((p.payload.get("document_id"), p.payload.get("order_number"), p.payload.get("source")) for p in pts).items(),
#     key=str,
# ):
#     print(n, key)

# from qdrant_client.models import Filter, FieldCondition, MatchValue

# client.set_payload(
#     collection_name=settings.collection_name,
#     payload={"document_id": "prikaz_645", "source": "645.rtf"},
#     points=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value="prikaz_645 "))]),
# )
