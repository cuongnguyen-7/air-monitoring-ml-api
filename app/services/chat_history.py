from sqlmodel import Session
from app.services.chat_service import save_message, get_messages_by_user

class ChatHistory:
    def __init__(self, session: Session, user_id: int, n: int = 10):
        self.session = session
        self.user_id = user_id
        self.n = n
        self.system_prompt = {
            "role": "system",
            "content": "You are a helpful assistant."
        }

    def add_user(self, content: str):
        save_message(self.session, self.user_id, "user", content)

    def add_ai(self, content: str):
        save_message(self.session, self.user_id, "assistant", content)

    def get_messages(self):
        msgs = get_messages_by_user(self.session, self.user_id, self.n)
        return [
            {
                "role": m.role,
                "content": [
                    {
                        "type": "input_text" if m.role == "user" else "output_text",
                        "text": m.content
                    }
                ]
            }
            for m in msgs
        ]
