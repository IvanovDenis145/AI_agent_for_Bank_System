import uuid
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import func
from sqlalchemy import select, desc
from sqlalchemy.orm import Session as DBSession

from db.models import (
    User, Session, Message, ToolCall, Feedback, Intent, Document, Chunk,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ---------- User ----------
def create_user(
    db: DBSession,
    phone: Optional[str] = None,
    full_name: Optional[str] = None,
    email: Optional[str] = None,
    role: str = "user",
) -> User:
    user = User(phone=phone, full_name=full_name, email=email, role=role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def get_user(db: DBSession, user_id: uuid.UUID) -> Optional[User]:
    return db.get(User, user_id)

def get_all_users(db: DBSession) -> list[User]:
    return list(db.execute(select(User).order_by(User.created_at)).scalars().all())

def update_user_role(db: DBSession, user_id: uuid.UUID, new_role: str) -> bool:
    user = db.get(User, user_id)
    if user:
        user.role = new_role
        db.commit()
        return True
    return False

def get_system_metrics(db: DBSession) -> dict:
    total_users = db.execute(select(func.count(User.id))).scalar()
    total_sessions = db.execute(select(func.count(Session.id))).scalar()
    total_tool_calls = db.execute(select(func.count(ToolCall.id))).scalar()
    
    # Среднее время выполнения операций (в мс)
    avg_duration = db.execute(select(func.avg(ToolCall.duration_ms))).scalar() or 0
    
    likes = db.execute(select(func.count(Feedback.id)).where(Feedback.rating == 1)).scalar()
    dislikes = db.execute(select(func.count(Feedback.id)).where(Feedback.rating == -1)).scalar()
    
    return {
        "users": total_users,
        "sessions": total_sessions,
        "tool_calls": total_tool_calls,
        "avg_duration_ms": round(float(avg_duration), 2),
        "likes": likes,
        "dislikes": dislikes
    }

def get_or_create_user_by_phone(
    db: DBSession, phone: str, full_name: Optional[str] = None
) -> User:
    user = db.execute(select(User).where(User.phone == phone)).scalar_one_or_none()
    if user:
        return user
    return create_user(db, phone=phone, full_name=full_name)


# ---------- Session ----------
def create_session(db: DBSession, user_id: uuid.UUID, channel: str = "web") -> Session:
    sess = Session(user_id=user_id, channel=channel, status="active")
    db.add(sess)
    db.commit()
    db.refresh(sess)
    return sess


def end_session(db: DBSession, session_id: uuid.UUID) -> None:
    sess = db.get(Session, session_id)
    if sess and sess.status == "active":
        sess.status = "closed"
        sess.ended_at = _now()
        db.commit()


def get_user_sessions(
    db: DBSession, user_id: uuid.UUID, limit: int = 50
) -> list[Session]:
    stmt = (
        select(Session)
        .where(Session.user_id == user_id)
        .order_by(desc(Session.started_at))
        .limit(limit)
    )
    return list(db.execute(stmt).scalars().all())

def get_user_by_login(db: DBSession, login: str) -> Optional[User]:
    """Ищет пользователя по телефону или email."""
    user = db.execute(select(User).where(User.phone == login)).scalar_one_or_none()
    if not user:
        user = db.execute(select(User).where(User.email == login)).scalar_one_or_none()
    return user

def register_user(db: DBSession, login: str, password_hash: str, role: str = "user", full_name: str = "Клиент") -> User:
    """Регистрирует нового пользователя."""
    is_email = "@" in login
    user = User(
        phone=None if is_email else login,
        email=login if is_email else None,
        hashed_password=password_hash,
        role=role,
        full_name=full_name
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user

def delete_session(db: DBSession, session_id: uuid.UUID) -> bool:
    """Удаляет сессию и все связанные с ней данные (каскадно)."""
    sess = db.get(Session, session_id)
    if sess:
        db.delete(sess)
        db.commit()
        return True
    return False


# ---------- Message ----------
def add_message(
    db: DBSession,
    session_id: uuid.UUID,
    role: str,
    content: str,
    intent_id: Optional[uuid.UUID] = None,
    tokens_used: Optional[int] = None,
) -> Message:
    msg = Message(
        session_id=session_id,
        role=role,
        content=content,
        intent_id=intent_id,
        tokens_used=tokens_used,
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg


def get_session_messages(db: DBSession, session_id: uuid.UUID) -> list[Message]:
    stmt = (
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at)
    )
    return list(db.execute(stmt).scalars().all())


# ---------- Intent ----------
def get_or_create_intent(
    db: DBSession, name: str, description: Optional[str] = None
) -> Intent:
    intent = db.execute(select(Intent).where(Intent.name == name)).scalar_one_or_none()
    if intent:
        return intent
    intent = Intent(name=name, description=description)
    db.add(intent)
    db.commit()
    db.refresh(intent)
    return intent


# ---------- ToolCall ----------
def add_tool_call(
    db: DBSession,
    message_id: uuid.UUID,
    tool_name: str,
    parameters: Optional[dict] = None,
    result: Optional[dict] = None,
    status: str = "success",
    duration_ms: Optional[int] = None,
) -> ToolCall:
    tc = ToolCall(
        message_id=message_id,
        tool_name=tool_name,
        parameters=parameters,
        result=result,
        status=status,
        duration_ms=duration_ms,
    )
    db.add(tc)
    db.commit()
    db.refresh(tc)
    return tc


# ---------- Feedback ----------
def add_feedback(
    db: DBSession,
    message_id: uuid.UUID,
    rating: int,
    comment: Optional[str] = None,
) -> Feedback:
    fb = Feedback(message_id=message_id, rating=rating, comment=comment)
    db.add(fb)
    db.commit()
    db.refresh(fb)
    return fb


# ---------- Documents / Chunks ----------
def create_document(
    db: DBSession, title: str, source: str, version: Optional[str] = None
) -> Document:
    doc = Document(title=title, source=source, version=version)
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


def add_chunk(
    db: DBSession,
    document_id: uuid.UUID,
    content: str,
    chunk_index: int,
    embedding_id: Optional[str] = None,
) -> Chunk:
    chunk = Chunk(
        document_id=document_id,
        content=content,
        chunk_index=chunk_index,
        embedding_id=embedding_id,
    )
    db.add(chunk)
    db.commit()
    db.refresh(chunk)
    return chunk