from fastapi import APIRouter, Depends
from typing import Annotated
from app.models.schemas import User
from typing import Optional
from app.core.deps import require_roles
router = APIRouter(prefix="/guest", tags=["guest"])

@router.get("/info")
async def welcome():
    return {"message": "This is a public information area."}
