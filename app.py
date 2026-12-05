import os
import streamlit as st
from dotenv import load_dotenv
from langchain_gigachat.chat_models import GigaChat
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()
st.set_page_config(page_title="ИИ-агент банка", layout="centered")
st.title("Чат-помощник банка (прототип)")

@st.cache_resource
def get_llm():
    return GigaChat(
        credentials=os.getenv("GIGACHAT_CREDENTIALS"),
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        model="GigaChat-2-Max",
        verify_ssl_certs=False,
        streaming=True,
    )

llm = get_llm()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

if prompt := st.chat_input("Задайте вопрос о продуктах и услугах банка"):
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        response = st.write_stream(llm.stream(st.session_state.messages))
    st.session_state.messages.append(AIMessage(content=response))