from typing import Optional
from pydantic import BaseModel

class ChatMessageBase(BaseModel):
    role: str
    content: str

class ChatMessageCreate(ChatMessageBase):
    user_id: int

class ChatMessageRead(ChatMessageBase):
    id: str
    created_at: str
