import uuid
from contextlib import ExitStack

import streamlit as st
from langchain_core.messages import HumanMessage

from rag_sorm.memory.checkpointer import create_checkpointer
from rag_sorm.rag.pipeline import build_rag_graph

st.set_page_config(page_title="RAG по приказам СОРМ", page_icon="📄")


@st.cache_resource
@st.cache_resource
def get_graph():
    stack = ExitStack()
    checkpointer = stack.enter_context(create_checkpointer())
    graph = build_rag_graph(checkpointer)
    return graph, stack  # stack хранится в кэше и не даёт закрыть соединение


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Найденные фрагменты ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            where = s["section"] or "основной текст"
            pts = ", ".join(s["points"] or [])
            st.markdown(f"**[{i}] {s['title']}, {where}, п. {pts}**  \nrerank: `{s['rerank_score']}`")
            st.text(s["text"][:700] + ("…" if len(s["text"]) > 700 else ""))
            st.divider()


graph, _stack = get_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []

with st.sidebar:
    st.header("Диалог")
    st.caption(f"thread_id: `{st.session_state.thread_id}`")
    if st.button("Новый диалог"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()
    st.markdown("Спросите, например: *Какое значение CodCom у команды получения информации о кодах соединений в 86 приказе?*")

st.title("Помощник по приказам СОРМ")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources"))

if question := st.chat_input("Ваш вопрос"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Ищу в документах..."):
            result = graph.invoke(
                {"messages": [HumanMessage(content=question)]},
                config={"configurable": {"thread_id": st.session_state.thread_id}},
            )
            msg = result["messages"][-1]
            answer = msg.content
            sources = msg.additional_kwargs.get("sources", [])
        st.markdown(answer)
        show_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
