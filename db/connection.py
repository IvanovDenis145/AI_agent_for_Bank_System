import os
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

def get_database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        Path("data").mkdir(exist_ok=True)
        url = "sqlite:///data/bank_agent.db"
    return url

def _engine_kwargs(url: str) -> dict:
    if url.startswith("sqlite"):
        # Streamlit работает в нескольких потоках — для SQLite нужно отключить проверку потока
        return {"connect_args": {"check_same_thread": False}}
    return {}

engine = create_engine(get_database_url(), echo=False, **_engine_kwargs(get_database_url()))
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)