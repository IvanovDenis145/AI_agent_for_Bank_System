import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

from rag.chain import rag_chain, retriever

load_dotenv()
st.set_page_config(page_title="ИИ-агент банка", layout="centered")
st.title("Чат-помощник банка (прототип)")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Отображаем историю диалога
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

if prompt := st.chat_input("Задайте вопрос о продуктах и услугах банка"):
    # 1. Добавляем вопрос пользователя в историю и показываем его
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.write(prompt)

    # 2. Получаем релевантные документы (для отображения источников)
    docs = retriever.invoke(prompt)
    sources = sorted({d.metadata.get("source", "неизвестно") for d in docs})

    # 3. Генерируем ответ через RAG-цепочку с потоковой передачей
    with st.chat_message("assistant"):
        response = st.write_stream(rag_chain.stream(prompt))
        if sources:
            st.caption("Источники: " + ", ".join(sources))

    # 4. Сохраняем ответ в историю
    st.session_state.messages.append(AIMessage(content=response))