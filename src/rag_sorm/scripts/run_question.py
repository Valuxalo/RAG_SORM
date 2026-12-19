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
q = "Какие КПД в 573 приказе"
hits = search_chunks(q, top_k=5, document_id="prikaz_573")
print("найдено чанков:", len(hits))
for h in hits:
    m = h["meta"]
    print(m.get("order_number"), repr(m.get("section")), m.get("points"), h["text"][:80].replace("\n", " "))
