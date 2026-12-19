from rag_sorm.retrieval.query_rewriter import build_search_query
from rag_sorm.retrieval.reranker import Reranker
from rag_sorm.retrieval.search import search_chunks


def retrieve(
    question: str,
    history: list[dict] | None = None,
    document_id: str | None = None,
) -> list[dict]:
    reranker = Reranker()

    # 1. Формируем поисковый запрос с учётом истории
    search_query = build_search_query(
        question,
        history or [],
    )

    # 2. Получаем кандидатов из Qdrant
    chunks = search_chunks(
        question=search_query,
        top_k=20,
        document_id=document_id,
    )
    big = [c for c in chunks if len(c["text"]) > 2000]
    print(len(big), [len(c["text"]) for c in big][:10])

    # 3. Переранжируем кандидатов
    ranked_chunks = reranker.rerank(
        query=search_query,
        chunks=chunks,
    )

    return ranked_chunks
