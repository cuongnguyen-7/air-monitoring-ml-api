from fastapi import APIRouter, Depends
from typing import Annotated
from app.models.schemas import User
from app.core.deps import require_roles
router = APIRouter(prefix="/staff", tags=["staff"])

@router.get("/dashboard")
async def staff_dashboard(current_user: Annotated[User, Depends(require_roles("admin", "staff"))]):
    return {"message": f"Hello {current_user.username} (staff). You can manage operations and reports."}
