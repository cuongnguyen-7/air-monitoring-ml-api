from fastapi import APIRouter, Depends
from typing import Annotated
from app.models.schemas import User
from app.core.deps import require_roles
router = APIRouter(prefix="/customer", tags=["customer"])

@router.get("/dashboard")
async def customer_dashboard(current_user: Annotated[User, Depends(require_roles("admin", "staff", "customer"))]):
    return {"message": f"hello {current_user.username} (customer)."}

