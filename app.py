import uuid
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

from db import init_db, SessionLocal
from db import repository as repo
from agent import app_graph
from security import mask_pii, check_prompt_injection

load_dotenv()
st.set_page_config(page_title="ИИ-агент банка", layout="centered")
# Отключаем автоперевод браузера, чтобы не было ошибки removeChild
st.markdown('<meta name="google" content="notranslate">', unsafe_allow_html=True)
st.title("Чат-помощник банка (прототип)")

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

# --- Загрузка истории ---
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

# --- Сайдбар ---
def switch_dialog(new_dialog_id: str) -> None:
    st.session_state.dialog_id = new_dialog_id
    st.session_state.messages_loaded = False
    st.session_state.messages = []

def make_preview(db, session_id: uuid.UUID, limit: int = 30) -> str:
    msgs = repo.get_session_messages(db, session_id)
    if not msgs:
        return "пустой диалог"
    first = msgs[0].content.replace("\n", " ").strip()
    return first[:limit] + ("…" if len(first) > limit else "")

# Функция для вызова операций через меню
def trigger_operation(op_name: str, op_label: str):
    # 1. Записываем действие как сообщение пользователя
    st.session_state.messages.append(HumanMessage(content=f"[Действие]: {op_label}"))
    with SessionLocal() as db:
        repo.add_message(
            db, session_id=uuid.UUID(st.session_state.dialog_id),
            role="user", content=f"[Действие]: {op_label}",
        )
    
    # 2. Вызываем граф с четким указанием интента
    config = {"configurable": {"thread_id": st.session_state.dialog_id}}
    result = app_graph.invoke(
        {
            "question": op_label, 
            "intent": "operation", 
            "operation_name": op_name,
            "messages": [HumanMessage(content=f"[Действие]: {op_label}")]
        },
        config=config
    )
    response = result["messages"][-1].content
    
    # 3. Сохраняем ответ
    st.session_state.messages.append(AIMessage(content=response))
    with SessionLocal() as db:
        repo.add_message(
            db, session_id=uuid.UUID(st.session_state.dialog_id),
            role="assistant", content=response,
        )
    st.rerun()


with st.sidebar:
    st.markdown("### Меню действий")
    # Кнопки операций
    if st.button("💰 Проверить баланс", use_container_width=True):
        trigger_operation("balance", "Проверить баланс")
    if st.button("🔒 Заблокировать карту", use_container_width=True):
        trigger_operation("block", "Заблокировать карту")
    if st.button("📜 История операций", use_container_width=True):
        trigger_operation("history", "История операций")
    
    st.divider()
    st.markdown("### Диалоги")
    if st.button("+ Новый диалог", use_container_width=True, type="primary"):
        with SessionLocal() as db:
            new_sess = repo.create_session(
                db, user_id=uuid.UUID(st.session_state.user_id)
            )
        switch_dialog(str(new_sess.id))
        st.rerun()

    with SessionLocal() as db:
        sessions = repo.get_user_sessions(
            db, uuid.UUID(st.session_state.user_id), limit=20
        )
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
                st.rerun()


# --- Отображение истории ---
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

# --- Обработка текстового чата (ТОЛЬКО ВОПРОСЫ) ---
if prompt := st.chat_input("Задайте вопрос о продуктах и услугах банка"):
    
    # 1. ПРОВЕРКА НА ВЗЛОМ (PROMPT INJECTION)
    if check_prompt_injection(prompt):
        st.warning("⚠️ Запрос отклонен системой безопасности. Попытка изменения инструкций недопустима.")
        st.stop() # Прерываем выполнение скрипта, дальше не идем

    # 2. ФИЛЬТРАЦИЯ PII
    safe_prompt, has_pii = mask_pii(prompt)
    if has_pii:
        st.info("🔒 В вашем сообщении обнаружены персональные данные. Они были автоматически скрыты для вашей безопасности.")

    # 3. Сохраняем УЖЕ БЕЗОПАСНЫЙ вопрос в st.session_state и в БД
    st.session_state.messages.append(HumanMessage(content=safe_prompt))
    with SessionLocal() as db:
        repo.add_message(
            db,
            session_id=uuid.UUID(st.session_state.dialog_id),
            role="user",
            content=safe_prompt, # <-- Сохраняем маску, а не оригинал!
        )

    with st.chat_message("user"):
        st.write(safe_prompt) # Показываем пользователю, как мы скрыли его данные

    config = {"configurable": {"thread_id": st.session_state.dialog_id}}
    
    with st.chat_message("assistant"):
        # 4. В LangGraph уходит тоже безопасный текст
        result = app_graph.invoke(
            {"question": safe_prompt, "intent": "consultation", "messages": [HumanMessage(content=safe_prompt)]},
            config=config
        )
        response = result["messages"][-1].content
        st.write(response)
        
        if result.get("intent") == "reject_operation":
            st.caption("Подсказка: используйте меню действий слева.")
        elif result.get("tool_result"):
            st.caption("Источник: результат вызова банковского API")
        else:
            st.caption("Источник: база знаний банка")

    st.session_state.messages.append(AIMessage(content=response))
    with SessionLocal() as db:
        repo.add_message(
            db,
            session_id=uuid.UUID(st.session_state.dialog_id),
            role="assistant",
            content=response,
        )