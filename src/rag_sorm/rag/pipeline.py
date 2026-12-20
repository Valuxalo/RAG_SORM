import re
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langfuse import propagate_attributes
from langgraph.graph import END, START, MessagesState, StateGraph

from rag_sorm.config import settings
from rag_sorm.generation.yandex import ask_yandexgpt
from rag_sorm.observability.langfuse import get_langfuse
from rag_sorm.observability.tracing import serialize_chunks
from rag_sorm.retrieval.query_rewriter import build_search_query
from rag_sorm.retrieval.reranker import Reranker
from rag_sorm.retrieval.search import search_chunks


def extract_order_number(question: str) -> int | None:
    m = re.search(r"приказ\w*\s*(?:№|N)?\s*(\d+)", question, re.I) or re.search(
        r"(\d+)\s*-?\s*(?:м|го|й)?\s*приказ", question, re.I
    )
    return int(m.group(1)) if m else None


def build_context(chunks):
    parts = []
    for n, c in enumerate(chunks, 1):
        m = c["meta"]
        head = f"[{n}] {m['title']}, {m.get('section') or 'основной текст'}, п. {', '.join(m['points'])}"
        parts.append(f"{head}\n{c['text']}")
    return "\n\n".join(parts)


def build_rag_graph(checkpointer):
    langfuse = get_langfuse()

    # Загружаем reranker один раз при создании графа
    reranker = Reranker()

    def rag_node(
        state: MessagesState,
        config: RunnableConfig,
    ):
        messages = state["messages"]

        # Текущий вопрос
        question = messages[-1].content

        # Получаем историю без последнего вопроса
        history = []

        for message in messages[:-1]:
            if isinstance(message, HumanMessage):
                role = "user"

            elif isinstance(message, AIMessage):
                role = "assistant"

            else:
                continue

            content = str(message.content).strip()
            if not content:
                continue

            if role == "assistant" and "ответ не найден" in content:
                continue

            history.append(
                {
                    "role": role,
                    "content": str(message.content),
                }
            )

        # Ограничиваем историю для использования в контексте
        history = history[-settings.memory_window :]

        thread_id = config["configurable"]["thread_id"]

        # Создаём трассировку одного пользовательского запроса
        with langfuse.start_as_current_observation(
            as_type="span",
            name="sorm-rag-pipeline",
            input={
                "question": question,
                "history": history,
            },
        ) as trace:
            with propagate_attributes(
                user_id="vvk",
                session_id=thread_id,
                trace_name="SORM RAG",
                metadata={
                    "pipeline": "hybrid-rag",
                },
            ):
                # ==================================
                # 1. MEMORY
                # ==================================

                with langfuse.start_as_current_observation(
                    as_type="span",
                    name="memory",
                    input={
                        "thread_id": thread_id,
                    },
                ) as memory_span:
                    memory_span.update(
                        output={
                            "messages_count": len(history),
                            "history": history,
                        }
                    )

                # ==================================
                # 2. QUERY PREPARATION
                # ==================================

                search_query = build_search_query(
                    question=question,
                    history=history,
                )

                with langfuse.start_as_current_observation(
                    as_type="span",
                    name="query-preparation",
                    input={
                        "question": question,
                        "history": history,
                    },
                ) as query_span:
                    query_span.update(
                        output={
                            "search_query": search_query,
                        }
                    )

                # ==================================
                # 3. RETRIEVAL
                # ==================================
                order_number = extract_order_number(question)
                order_source = "question" if order_number else None

                if order_number is None:
                    for m in reversed(history):
                        if m["role"] == "user":
                            order_number = extract_order_number(m["content"])
                            if order_number:
                                order_source = "history"
                                break

                document_id = f"prikaz_{order_number}" if order_number else None

                with langfuse.start_as_current_observation(
                    as_type="retriever",
                    name="qdrant-retrieval",
                    input={
                        "query": search_query,
                        "top_k": settings.retrieval_top_k,
                        "document_id": document_id,
                        "order_source": order_source,
                    },
                ) as retrieval_span:
                    chunks = search_chunks(
                        question=search_query,
                        top_k=settings.retrieval_top_k,
                        document_id=document_id,
                    )

                    retrieval_span.update(
                        output={
                            "chunks_count": len(chunks),
                            "chunks": serialize_chunks(chunks),
                        }
                    )

                # ==================================
                # 4. RERANKING
                # ==================================

                with langfuse.start_as_current_observation(
                    as_type="span",
                    name="reranking",
                    input={
                        "query": search_query,
                        "chunks_count": len(chunks),
                    },
                ) as rerank_span:
                    ranked_chunks = reranker.rerank(
                        query=search_query,
                        chunks=chunks,
                        top_k=settings.reranker_top_k,
                    )

                    for c in ranked_chunks:
                        print("-----\n", c)

                    print("SEARCH QUERY:", search_query)
                    rerank_span.update(
                        output={
                            "chunks_count": len(ranked_chunks),
                            "chunks": serialize_chunks(ranked_chunks),
                        }
                    )

                # ==================================
                # 5. GENERATION
                # ==================================

                with langfuse.start_as_current_observation(
                    as_type="generation",
                    name="yandexgpt-generation",
                    model="yandexgpt",
                    model_parameters={
                        "temperature": 0.1,
                        "max_tokens": 1500,
                    },
                    input={
                        "question": question,
                        "history": history,
                        "chunks": serialize_chunks(ranked_chunks),
                    },
                ) as generation:
                    response = ask_yandexgpt(
                        question=question,
                        chunks=ranked_chunks,
                        history=history,
                    )

                    generation.update(
                        output={
                            "answer": response,
                        }
                    )
                used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", response)})
                lines = []
                for n in used:
                    if 1 <= n <= len(ranked_chunks):
                        m = ranked_chunks[n - 1]["meta"]
                        lines.append(f"[{n}] {m['title']}, {m.get('section') or 'основной текст'}, п. {', '.join(m['points'])}")
                answer = response + "\n\nИсточники:\n" + "\n".join(lines)

                # ==================================
                # 6. PIPELINE RESULT
                # ==================================

                trace.update(
                    output={
                        "answer": answer,
                        "retrieved_chunks": len(chunks),
                        "reranked_chunks": len(ranked_chunks),
                    }
                )
                sources = [
                    {
                        "title": c["meta"].get("title"),
                        "section": c["meta"].get("section"),
                        "points": c["meta"].get("points"),
                        "rerank_score": round(float(c.get("rerank_score", 0)), 3),
                        "text": c["text"],
                    }
                    for c in ranked_chunks
                ]

        return {"messages": [AIMessage(content=response, additional_kwargs={"sources": sources})]}

    builder = StateGraph(MessagesState)

    builder.add_node("rag", rag_node)

    builder.add_edge(START, "rag")
    builder.add_edge("rag", END)

    return builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    # импорт внутри блока: он нужен только при прямом запуске
    from rag_sorm.memory.checkpointer import create_checkpointer

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    with create_checkpointer() as checkpointer:
        graph = build_rag_graph(checkpointer)

        while True:
            question = input("Вопрос: ")
            if question.lower() in {"exit", "выход"}:
                break
            if not question:
                continue

            result = graph.invoke(
                {"messages": [HumanMessage(content=question)]},
                config=config,
            )
            print("Ответ:", result["messages"][-1].content)
