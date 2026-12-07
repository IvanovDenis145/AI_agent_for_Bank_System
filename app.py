import uuid
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

from rag.chain import rag_chain, retriever
from db import init_db, SessionLocal
from db import repository as repo

load_dotenv()
st.set_page_config(page_title="ИИ-агент банка", layout="centered")
st.title("Чат-помощник банка (прототип)")

# Создание таблиц при первом запуске (идемпотентно)
init_db()


# --- Идентификация пользователя ---

if "user_id" not in st.session_state:
    with SessionLocal() as db:
        user = repo.get_or_create_user_by_phone(
            db, phone="anonymous", full_name="Анонимный пользователь"
        )
        st.session_state.user_id = str(user.id)

if "dialog_id" not in st.session_state:
    with SessionLocal() as db:
        user_sessions = repo.get_user_sessions(
            db, uuid.UUID(st.session_state.user_id), limit=1
        )
        if user_sessions:
            st.session_state.dialog_id = str(user_sessions[0].id)
        else:
            new_sess = repo.create_session(
                db, user_id=uuid.UUID(st.session_state.user_id)
            )
            st.session_state.dialog_id = str(new_sess.id)


# --- Загрузка истории выбранного диалога из БД ---

if not st.session_state.get("messages_loaded", False):
    with SessionLocal() as db:
        db_messages = repo.get_session_messages(
            db, uuid.UUID(st.session_state.dialog_id)
        )
    st.session_state.messages = []
    for m in db_messages:
        if m.role == "user":
            st.session_state.messages.append(HumanMessage(content=m.content))
        elif m.role == "assistant":
            st.session_state.messages.append(AIMessage(content=m.content))
    st.session_state.messages_loaded = True


# --- Сайдбар: переключение диалогов ---

def switch_dialog(new_dialog_id: str) -> None:
    st.session_state.dialog_id = new_dialog_id
    st.session_state.messages_loaded = False
    st.session_state.messages = []
    #st.rerun()


def make_preview(db, session_id: uuid.UUID, limit: int = 30) -> str:
    msgs = repo.get_session_messages(db, session_id)
    if not msgs:
        return "пустой диалог"
    first = msgs[0].content.replace("\n", " ").strip()
    return first[:limit] + ("…" if len(first) > limit else "")


with st.sidebar:
    st.markdown("### Диалоги")

    if st.button("+ Новый диалог", use_container_width=True, type="primary"):
        with SessionLocal() as db:
            new_sess = repo.create_session(
                db, user_id=uuid.UUID(st.session_state.user_id)
            )
        switch_dialog(str(new_sess.id))

    with SessionLocal() as db:
        sessions = repo.get_user_sessions(
            db, uuid.UUID(st.session_state.user_id), limit=20
        )
        # Собираем данные для превью заранее (внутри одной сессии)
        rows = []
        for s in sessions:
            preview = make_preview(db, s.id)
            date_str = s.started_at.strftime("%d.%m %H:%M") if s.started_at else "—"
            rows.append((s.id, date_str, preview))

    for sess_id, date_str, preview in rows:
        is_current = str(sess_id) == st.session_state.dialog_id
        label = f"{date_str} · {preview}"
        if is_current:
            st.markdown(f"**▶ {label}**")
        else:
            if st.button(label, key=f"sess_{sess_id}", use_container_width=True):
                switch_dialog(str(sess_id))

    st.divider()
    st.caption(f"Пользователь: {st.session_state.user_id[:8]}…")
    st.caption(f"Текущий диалог: {st.session_state.dialog_id[:8]}…")


# --- Отображение истории диалога ---

for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)


# --- Обработка нового сообщения ---

if prompt := st.chat_input("Задайте вопрос о продуктах и услугах банка"):
    # 1. Сохраняем вопрос в st.session_state и в БД
    st.session_state.messages.append(HumanMessage(content=prompt))
    with SessionLocal() as db:
        repo.add_message(
            db,
            session_id=uuid.UUID(st.session_state.dialog_id),
            role="user",
            content=prompt,
        )

    with st.chat_message("user"):
        st.write(prompt)

    # 2. Получаем релевантные фрагменты (для отображения источников)
    docs = retriever.invoke(prompt)
    sources = sorted({d.metadata.get("source", "неизвестно") for d in docs})

    # 3. Генерируем ответ через RAG с потоковой передачей
    with st.chat_message("assistant"):
        response = st.write_stream(rag_chain.stream(prompt))
        if sources:
            st.caption("Источники: " + ", ".join(sources))

    # 4. Сохраняем ответ в st.session_state и в БД
    st.session_state.messages.append(AIMessage(content=response))
    with SessionLocal() as db:
        repo.add_message(
            db,
            session_id=uuid.UUID(st.session_state.dialog_id),
            role="assistant",
            content=response,
        )