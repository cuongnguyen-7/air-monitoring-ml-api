from sqlmodel import SQLModel, Field
from typing import Optional
from datetime import datetime
import uuid

class ChatMessage(SQLModel, table=True):
    __tablename__ = "chat_messages"
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    user_id: int = Field(foreign_key="user.id")
    role: str
    content: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    conversation_id: Optional[str] = Field(default="default")
