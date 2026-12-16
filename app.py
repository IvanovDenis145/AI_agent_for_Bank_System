import uuid
import time
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessageChunk

from db import init_db, SessionLocal
from db import repository as repo
from agent import app_graph
from security import mask_pii, check_prompt_injection
import auth

load_dotenv()
st.set_page_config(page_title="ИИ-агент банка", layout="centered")
st.markdown('<meta name="google" content="notranslate">', unsafe_allow_html=True)
st.title("Чат-помощник банка (прототип)")

init_db()

# ==========================================
# 1. БЛОК АУТЕНТИФИКАЦИИ
# ==========================================
if "jwt_token" not in st.session_state:
    st.session_state.jwt_token = None
    st.session_state.user_info = None
    st.session_state.dialog_id = None
    st.session_state.messages_loaded = False

if st.session_state.jwt_token is None:
    tab1, tab2 = st.tabs(["🔐 Вход", "📝 Регистрация"])
    
    with tab1:
        st.subheader("Вход в систему")
        login_input = st.text_input("Логин (телефон или email)", key="login_in")
        pass_input = st.text_input("Пароль", type="password", key="pass_in")
        
        if st.button("Войти", type="primary", use_container_width=True):
            with SessionLocal() as db:
                user = repo.get_user_by_login(db, login_input)
                if user and auth.verify_password(pass_input, user.hashed_password):
                    st.session_state.jwt_token = auth.create_jwt_token(str(user.id), user.role)
                    st.session_state.user_info = {"id": str(user.id), "role": user.role, "name": user.full_name}
                    st.rerun()
                else:
                    st.error("Неверный логин или пароль")
                    
    with tab2:
        st.subheader("Регистрация")
        reg_login = st.text_input("Телефон или Email", key="reg_login")
        reg_name = st.text_input("Ваше имя", key="reg_name")
        reg_pass = st.text_input("Придумайте пароль", type="password", key="reg_pass")
        reg_role = st.selectbox("Роль (для тестирования)", ["user", "operator", "admin"], key="reg_role")
        
        if st.button("Зарегистрироваться", use_container_width=True):
            if not reg_login or not reg_pass:
                st.warning("Заполните логин и пароль!")
            else:
                with SessionLocal() as db:
                    if repo.get_user_by_login(db, reg_login):
                        st.error("Пользователь с таким логином уже существует")
                    else:
                        hashed = auth.hash_password(reg_pass)
                        new_user = repo.register_user(db, login=reg_login, password_hash=hashed, role=reg_role, full_name=reg_name)
                        st.success("Успешно! Теперь войдите.")
    st.stop() # Блокируем остальной интерфейс, пока не войдут

# --- Пользователь авторизован ---
user_role = st.session_state.user_info["role"]
user_id = st.session_state.user_info["id"]

# ==========================================
# 2. ЛОГИКА ИНТЕРФЕЙСА (После входа)
# ==========================================

def stream_graph_response(inputs: dict, config: dict):
    for chunk, metadata in app_graph.stream(inputs, config=config, stream_mode="messages"):
        if metadata.get("langgraph_node") == "generate_response" and isinstance(chunk, AIMessageChunk) and chunk.content:
            yield chunk.content

# Привязка диалога к текущему пользователю
if "dialog_id" not in st.session_state or st.session_state.dialog_id is None:
    with SessionLocal() as db:
        user_sessions = repo.get_user_sessions(db, uuid.UUID(user_id), limit=1)
        if user_sessions:
            st.session_state.dialog_id = str(user_sessions[0].id)
        else:
            new_sess = repo.create_session(db, user_id=uuid.UUID(user_id))
            st.session_state.dialog_id = str(new_sess.id)

if not st.session_state.get("messages_loaded", False):
    with SessionLocal() as db:
        db_messages = repo.get_session_messages(db, uuid.UUID(st.session_state.dialog_id))
    
    st.session_state.messages = []
    for m in db_messages:
        st.session_state.messages.append({"id": str(m.id), "role": m.role, "content": m.content})
    st.session_state.messages_loaded = True

# --- Вспомогательные функции ---
def switch_dialog(new_dialog_id: str):
    st.session_state.dialog_id = new_dialog_id
    st.session_state.messages_loaded = False
    st.session_state.messages = []

def make_preview(db, session_id: uuid.UUID, limit: int = 30) -> str:
    msgs = repo.get_session_messages(db, session_id)
    if not msgs: return "пустой диалог"
    first = msgs[0].content.replace("\n", " ").strip()
    return first[:limit] + ("…" if len(first) > limit else "")

def save_feedback(msg_id: str, rating: int):
    with SessionLocal() as db:
        repo.add_feedback(db, message_id=uuid.UUID(msg_id), rating=rating)
    st.toast("Спасибо за вашу оценку!")

def trigger_operation(op_name: str, op_label: str):
    st.session_state.messages.append({"id": "tmp", "role": "user", "content": f"[Действие]: {op_label}"})
    with SessionLocal() as db:
        user_msg = repo.add_message(db, session_id=uuid.UUID(st.session_state.dialog_id), role="user", content=f"[Действие]: {op_label}")
    
    config = {"configurable": {"thread_id": st.session_state.dialog_id, "user_id": user_id}}
    inputs = {
        "question": op_label,
        "intent": "operation",
        "operation_name": op_name,
        "messages": [HumanMessage(content=f"[Действие]: {op_label}")],
    }
    
    start_time = time.time()
    with st.chat_message("assistant"):
        response = st.write_stream(stream_graph_response(inputs, config))
    
    duration_ms = int((time.time() - start_time) * 1000)
    final_state = app_graph.get_state(config).values
    tool_result = final_state.get("tool_result")
    
    with SessionLocal() as db:
        assistant_msg = repo.add_message(db, session_id=uuid.UUID(st.session_state.dialog_id), role="assistant", content=response)
        if tool_result:
            repo.add_tool_call(
                db, message_id=assistant_msg.id, tool_name=final_state.get("tool_name", "unknown"),
                parameters={"operation": op_name}, result=tool_result, status="success", duration_ms=duration_ms
            )
    
    st.session_state.messages.append({
        "id": str(assistant_msg.id), "role": "assistant", "content": response, "tool_result": tool_result
    })
    st.rerun()

@st.dialog("Удаление диалога")
def confirm_delete(session_id: str):
    st.write("Вы уверены, что хотите удалить этот диалог? Вся история будет утеряна.")
    col1, col2 = st.columns(2)
    if col1.button("Да, удалить", type="primary", use_container_width=True):
        with SessionLocal() as db:
            repo.delete_session(db, uuid.UUID(session_id))
        if session_id == st.session_state.dialog_id:
            st.session_state.dialog_id = None
            st.session_state.messages_loaded = False
        st.rerun()
    if col2.button("Отмена", use_container_width=True):
        st.rerun()

if "app_mode" not in st.session_state:
    st.session_state.app_mode = "Чат"

# ==========================================
# 3. САЙДБАР (С учетом ролей)
# ==========================================
with st.sidebar:
    st.success(f"👤 {st.session_state.user_info.get('name', 'Пользователь')}\n\nРоль: {user_role.upper()}")
    if st.button("🚪 Выйти из системы", use_container_width=True):
        st.session_state.jwt_token = None
        st.session_state.user_info = None
        st.session_state.dialog_id = None
        st.session_state.messages_loaded = False
        st.rerun()
    
    st.divider()
    
    # Переключатель интерфейса
    if user_role == "admin":
        mode = st.radio("Режим работы:", ["💬 Чат", "⚙️ Админ-панель"], key="mode_radio")
        st.session_state.app_mode = "Админ-панель" if "Админ" in mode else "Чат"
    else:
        st.session_state.app_mode = "Чат"

    # Всю логику кнопок операций и списка диалогов
    if st.session_state.app_mode == "Чат":
        st.markdown("### Меню действий")
        if user_role in ["admin", "operator", "user"]:
            if st.button("💰 Проверить баланс", use_container_width=True):
                trigger_operation("balance", "Проверить баланс")
            if st.button("🔒 Заблокировать карту", use_container_width=True):
                trigger_operation("block", "Заблокировать карту")
            if st.button("📜 История операций", use_container_width=True):
                trigger_operation("history", "История операций")
        else:
            st.info("💡 Проверка баланса доступна только сотрудникам.")
        
        st.divider()
        st.markdown("### Ваши диалоги")
        if st.button("+ Новый диалог", use_container_width=True, type="primary"):
            with SessionLocal() as db:
                new_sess = repo.create_session(db, user_id=uuid.UUID(user_id))
            switch_dialog(str(new_sess.id))
            st.rerun()

        with SessionLocal() as db:
            sessions = repo.get_user_sessions(db, uuid.UUID(user_id), limit=20)
            rows = [(s.id, s.started_at.strftime("%d.%m %H:%M"), make_preview(db, s.id)) for s in sessions]

        for sess_id, date_str, preview in rows:
            is_current = str(sess_id) == st.session_state.dialog_id
            label = f"{date_str} · {preview}"
            col1, col2 = st.columns([0.85, 0.15])
            with col1:
                if is_current:
                    st.markdown(f"**▶ {label}**")
                else:
                    if st.button(label, key=f"sess_{sess_id}", use_container_width=True):
                        switch_dialog(str(sess_id))
                        st.rerun()
            with col2:
                if st.button("❌", key=f"del_{sess_id}", help="Удалить диалог"):
                    confirm_delete(str(sess_id))

# ==========================================
# ОТРИСОВКА АДМИН-ПАНЕЛИ (Вместо чата)
# ==========================================
if st.session_state.app_mode == "Админ-панель":
    st.header("⚙️ Панель администратора")
    tab_stats, tab_users, tab_prompts = st.tabs(["📊 Статистика", "👥 Пользователи", "📝 Промпты"])
    
    with tab_stats:
        with SessionLocal() as db:
            metrics = repo.get_system_metrics(db)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Всего пользователей", metrics["users"])
        col2.metric("Всего сессий", metrics["sessions"])
        col3.metric("Вызовов API", metrics["tool_calls"])
        
        col4, col5, col6 = st.columns(3)
        col4.metric("Среднее время операции", f"{metrics['avg_duration_ms']} мс")
        col5.metric("👍 Лайки", metrics["likes"])
        col6.metric("👎 Дизлайки", metrics["dislikes"])

    with tab_users:
        st.subheader("Управление пользователями")
        with SessionLocal() as db:
            users = repo.get_all_users(db)
        
        for u in users:
            with st.expander(f"{u.full_name} ({u.phone or u.email}) — Роль: {u.role}"):
                new_role = st.selectbox(
                    "Изменить роль", 
                    ["user", "operator", "admin"], 
                    index=["user", "operator", "admin"].index(u.role),
                    key=f"role_{u.id}"
                )
                if st.button("Сохранить", key=f"save_{u.id}"):
                    with SessionLocal() as db:
                        repo.update_user_role(db, u.id, new_role)
                    st.success("Роль обновлена!")
                    st.rerun()

    with tab_prompts:
        st.subheader("Настройка системных промптов")
        st.write("Изменения вступят в силу со следующего сообщения.")
        
        import config.prompts as p
        
        new_rag = st.text_area("Промпт для RAG (Консультации)", value=p.RAG_SYSTEM_PROMPT, height=200)
        new_op = st.text_area("Промпт для Операций", value=p.OPERATION_SYSTEM_PROMPT, height=150)
        
        if st.button("💾 Сохранить промпты", type="primary"):
            # В реальном проекте здесь был бы UPDATE в БД или запись в файл.
            # Для прототипа мы просто меняем переменные в памяти Python.
            p.RAG_SYSTEM_PROMPT = new_rag
            p.OPERATION_SYSTEM_PROMPT = new_op
            st.success("Промпты обновлены!")
    
    st.stop() # Останавливаем рендер, чтобы не показывать чат ниже

# ==========================================
# 4. ОТРИСОВКА ЧАТА
# ==========================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        
        if msg["role"] == "assistant" and msg["id"] != "tmp":
            col1, col2, _ = st.columns([1, 1, 10])
            with col1:
                if st.button("👍", key=f"up_{msg['id']}"):
                    save_feedback(msg["id"], rating=1)
            with col2:
                if st.button("👎", key=f"down_{msg['id']}"):
                    save_feedback(msg["id"], rating=-1)

# ==========================================
# 5. ВВОД СООБЩЕНИЯ
# ==========================================
if prompt := st.chat_input("Задайте вопрос о продуктах и услугах банка"):
    if check_prompt_injection(prompt):
        st.warning("⚠️ Запрос отклонен системой безопасности.")
        st.stop()

    safe_prompt, has_pii = mask_pii(prompt)
    if has_pii:
        st.info("🔒 Обнаружены персональные данные. Они были скрыты.")

    with SessionLocal() as db:
        user_msg = repo.add_message(db, session_id=uuid.UUID(st.session_state.dialog_id), role="user", content=safe_prompt)
    
    st.session_state.messages.append({"id": str(user_msg.id), "role": "user", "content": safe_prompt})
    with st.chat_message("user"):
        st.write(safe_prompt)

    config = {"configurable": {"thread_id": st.session_state.dialog_id, "user_id": user_id}}
    with st.chat_message("assistant"):
        inputs = {
            "question": safe_prompt,
            "intent": "consultation",
            "messages": [HumanMessage(content=safe_prompt)],
        }
        
        response = st.write_stream(stream_graph_response(inputs, config))
        final_state = app_graph.get_state(config).values
        
        if final_state.get("intent") == "reject_operation":
            st.caption("Подсказка: используйте меню действий слева.")
        elif final_state.get("tool_result"):
            st.caption("Источник: результат вызова банковского API")
        else:
            st.caption("Источник: база знаний банка")

    with SessionLocal() as db:
        assistant_msg = repo.add_message(db, session_id=uuid.UUID(st.session_state.dialog_id), role="assistant", content=response)
    
    st.session_state.messages.append({"id": str(assistant_msg.id), "role": "assistant", "content": response})
    st.rerun()