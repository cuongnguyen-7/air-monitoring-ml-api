from sqlmodel import Session, select
from app.models.chat import ChatMessage

def save_message(session: Session, user_id: int, role: str, content: str):
    #Lưu 1 message vào DB
    msg = ChatMessage(
        user_id=user_id,
        role=role,
        content=content
    )
    session.add(msg)
    session.commit()
    session.refresh(msg)
    return msg

def get_messages_by_user(session: Session, user_id: int, limit: int = 20):
    #Lấy n tin nhắn mới nhất của user
    stmt = (
        select(ChatMessage)
        .where(ChatMessage.user_id == user_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(limit)
    )
    msgs = session.exec(stmt).all()
    # đảo thứ tự để ra từ cũ đến mới
    return list(reversed(msgs))


def delete_user_messages(session: Session, user_id: int):
    #Xoá toàn bộ lịch sử chat
    msgs = session.exec(
        select(ChatMessage).where(ChatMessage.user_id == user_id)
    ).all()
    for m in msgs:
        session.delete(m)
    session.commit()
