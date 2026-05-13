from datetime import timedelta
from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
import jwt
from sqlmodel import Session
from app.schemas.token import Token, TokenWithInfo
from app.schemas.user import UserCreate, UserRead
from app.services.user_service import authenticate_user
from app.services.user_service import create_user
from app.core.security import create_access_token
from app.core.config import get_session
from app.core.config import settings

router = APIRouter(tags=["auth"])

@router.post("/token", response_model=TokenWithInfo)
async def login_for_access_token(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
    session: Annotated[Session, Depends(get_session)],
):
    user = authenticate_user(session, form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token_expires = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)

    access_token = create_access_token(
        data={
            "sub": user.username,
            "role": user.role
        },
        expires_delta=access_token_expires,
    )
    print(jwt.decode(access_token, settings.SECRET_KEY, algorithms=["HS256"]))

    return TokenWithInfo(
        access_token=access_token,
        token_type="bearer",
        full_name=user.full_name,
        role=user.role
    )


@router.post("/register", response_model=UserRead, tags=["auth"])
async def register_user(user_in: UserCreate, session: Annotated[Session, Depends(get_session)]):
    from app.services.user_service import get_user_by_username
    existing = get_user_by_username(session, user_in.username)
    if existing:
        raise HTTPException(status_code=400, detail="Username already exists")
    # Chặn role với vai trò cao
    # allowed_roles = ["customer", "viewer", "guest"]
    # if user_in.role and user_in.role not in allowed_roles:
    #     raise HTTPException(
    #        status_code=403,
    #        detail="You cannot register as admin/staff directly"
    #      )
    new_user = create_user(
        session=session,
        username=user_in.username,
        password=user_in.password,
        email=user_in.email,
        full_name=user_in.full_name,
    )
    return new_user