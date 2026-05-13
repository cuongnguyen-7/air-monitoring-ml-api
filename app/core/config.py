from sqlmodel import Field, Session, SQLModel, create_engine
from dotenv import load_dotenv
import os

load_dotenv(override=True)
class Settings:
    SECRET_KEY: str = os.getenv("SECRET_KEY")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES"))
    OPCUA_SERVER_URL: str = os.getenv("OPCUA_SERVER_URL")
    DATABASE_URL: str = os.getenv("DATABASE_URL")
    ALGORITHM: str = "HS256"

settings = Settings()
connect_args = {"check_same_thread": False}
engine = create_engine(
    settings.DATABASE_URL,
    echo=False,
    connect_args=connect_args,
    pool_pre_ping=True,
)

with engine.connect() as conn:
    conn.exec_driver_sql("PRAGMA journal_mode=WAL;")
    conn.exec_driver_sql("PRAGMA synchronous=NORMAL;")

def create_db_and_tables():
    SQLModel.metadata.create_all(engine)

# Tạo session kết nối DB
def get_session():
    with Session(engine) as session:
        yield session