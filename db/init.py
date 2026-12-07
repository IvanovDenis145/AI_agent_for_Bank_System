from db.base import Base
from db.connection import engine, get_database_url
import db.models

def init_db() -> None:
    Base.metadata.create_all(engine)
    print(f"БД инициализирована: {get_database_url()}")

if __name__ == "__main__":
    init_db()
