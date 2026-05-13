from sqlmodel import Session, select
from app.models.user import User
from app.core.security import get_password_hash, verify_password

ALLOWED_ROLES = ["admin", "staff", "customer", "guest"]

def get_user_by_username(session: Session, username: str):
    statement = select(User).where(User.username == username)
    return session.exec(statement).first()

def create_user(session: Session, username: str,password: str, email: str, full_name: str):
    #Tạo user mới, luôn gán role = 'customer'
    hashed = get_password_hash(password)
    user = User(
        username=username,
        hashed_password=hashed,
        email=email,
        full_name=full_name,
        role="customer",
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    return user

def authenticate_user(session: Session, username: str, password: str):
    user = get_user_by_username(session, username)
    if not user or not verify_password(password, user.hashed_password):
        return None
    return user
