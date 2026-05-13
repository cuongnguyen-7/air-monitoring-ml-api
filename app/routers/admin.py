from fastapi import APIRouter, Depends, HTTPException
from typing import Annotated, List
from datetime import datetime
from sqlmodel import Session, select
import platform
from app.models.user import User as UserModel
from app.models.schemas import User
from app.core.deps import require_roles
from app.core.config import get_session
from app.services.user_service import get_user_by_username

router = APIRouter(prefix="/admin", tags=["admin"])

ALLOWED_ROLES = ["admin", "staff", "customer", "guest"]

@router.get("/dashboard")
async def admin_dashboard(
    current_user: Annotated[User, Depends(require_roles("admin"))],
):
    print(current_user)
    return {
        "message": f"Hello {current_user.full_name} (admin)",
        "permissions": "FULL_ACCESS"
    }

@router.get("/users", response_model=List[User])
async def view_all_users(
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(require_roles("admin"))],
):
    users = session.exec(select(UserModel)).all()
    if not users:
        raise HTTPException(status_code=404, detail="No users found")
    return users

@router.get("/users/{username}", response_model=User)
async def get_user_detail(
    username: str,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(require_roles("admin"))],
):
    user = get_user_by_username(session, username)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.post("/promote/{username}")
async def promote_user(
    username: str,
    new_role: str,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(require_roles("admin"))],
):
    if new_role not in ALLOWED_ROLES:
        raise HTTPException(status_code=400, detail=f"Invalid role '{new_role}'")

    if username == current_user.username:
        raise HTTPException(status_code=400, detail="You cannot change your own role")

    user = get_user_by_username(session, username)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    old_role = user.role
    user.role = new_role

    session.add(user)
    session.commit()
    session.refresh(user)

    return {
        "message": f"Role updated successfully",
        "from": old_role,
        "to": new_role,
        "user": user.username
    }

@router.get("/roles")
async def get_roles(
    current_user: Annotated[User, Depends(require_roles("admin"))],
):
    return {"roles": ALLOWED_ROLES}

@router.patch("/users/{username}/lock")
async def lock_user(
    username: str,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(require_roles("admin"))],
):
    user = get_user_by_username(session, username)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    user.disabled = True
    session.commit()

    return {"message": f"User '{username}' has been locked"}

@router.patch("/users/{username}/unlock")
async def unlock_user(
    username: str,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(require_roles("admin"))],
):
    user = get_user_by_username(session, username)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    user.disabled = False
    session.commit()

    return {"message": f"User '{username}' has been unlocked"}

@router.delete("/users/{username}")
async def delete_user(
    username: str,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(require_roles("admin"))],
):
    if username == current_user.username:
        raise HTTPException(status_code=400, detail="You cannot delete yourself")

    user = get_user_by_username(session, username)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    session.delete(user)
    session.commit()

    return {"message": f"User '{username}' deleted successfully"}

@router.get("/system-info")
async def system_info(
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(require_roles("admin"))],
):
    users = session.exec(select(UserModel)).all()

    return {
        "server_time": datetime.utcnow(),
        "total_users": len(users),
        "roles": list(set(u.role for u in users)),
        "platform": platform.system(),
        "python_version": platform.python_version(),
    }
