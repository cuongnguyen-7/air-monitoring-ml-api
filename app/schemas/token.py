from typing import Optional
from pydantic import BaseModel

class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    username: str | None = None

class TokenWithInfo(BaseModel):
    access_token: str
    token_type: str
    full_name: str
    role: str