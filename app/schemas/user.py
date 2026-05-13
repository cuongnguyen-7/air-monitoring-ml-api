from typing import Optional
from pydantic import BaseModel

class UserBase(BaseModel):
    username: str
    email: Optional[str] = None
    full_name: Optional[str] = None
    disabled: Optional[bool] = None
    role: Optional[str] = None

class UserCreate(BaseModel):
    username: str
    password: str
    email: str = None
    full_name: str = None

class UserRead(UserBase):
    id: int

class UserInDB(UserBase):
    hashed_password: str
