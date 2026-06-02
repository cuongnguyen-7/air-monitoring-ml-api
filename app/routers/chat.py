# app/api/routes/chat.py
# Hoặc file router chat hiện tại của bạn

from __future__ import annotations

import os
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from openai import OpenAI
from pydantic import BaseModel
from sqlmodel import Session

from app.core.config import get_session
from app.core.deps import require_roles
from app.models.schemas import User
from app.services.chat_history import ChatHistory
from app.services.chat_service import (
    get_messages_by_user,
    delete_user_messages,
)

from app.llm.tool_executor import (
    run_with_tools,
    detect_output_mode_from_query,
    HTML_OUTPUT_RULES,
    MARKDOWN_OUTPUT_RULES,
)

# ============================================================
# ROUTER CONFIG
# ============================================================

router = APIRouter(prefix="/chat", tags=["chat"])

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is missing")

client = OpenAI(api_key=OPENAI_API_KEY)

DEFAULT_MODEL = os.getenv("OPENAI_MODEL")


# ============================================================
# REQUEST MODEL
# ============================================================

class Question(BaseModel):
    """Request body cho API chat."""
    query: str


# ============================================================
# TEMP MEMORY
# ============================================================

class MessageHistory:
    """
    Lưu history tạm trong RAM.

    Chỉ dùng cho route /chatwithmemory-temp.
    Không dùng cho nhiều user thật vì biến global sẽ dùng chung giữa user.
    Route chính /chatwithmemory đã dùng DB history.
    """

    def __init__(self, n: int = 10) -> None:
        self.history: list[dict[str, Any]] = []
        self.n = n

    def add_message(self, role: str, content: str) -> None:
        """
        Thêm message vào RAM history.

        role hợp lệ:
        - user
        - assistant
        """
        self.history.append({
            "role": role,
            "content": content,
        })

        # Giữ tối đa n message gần nhất.
        if len(self.history) > self.n:
            self.history.pop(0)

    def add_user_message(self, message: str) -> None:
        self.add_message("user", message)

    def add_ai_message(self, message: str) -> None:
        self.add_message("assistant", message)

    def get_messages(self) -> list[dict[str, Any]]:
        return self.history.copy()

    def clear(self) -> None:
        self.history.clear()


temp_message_history = MessageHistory(n=10)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_output_rules(output_mode: str) -> str:
    """
    Chọn luật output.

    Lưu ý:
    - NODE_SYSTEM_PROMPT đã nằm trong tool_executor.run_with_tools().
    - Ở router chỉ truyền luật format HTML/Markdown.
    """
    if output_mode == "html":
        return HTML_OUTPUT_RULES

    return MARKDOWN_OUTPUT_RULES


def build_user_message(query: str) -> dict[str, Any]:
    """
    Tạo message user theo format Responses API.

    Dùng input_text để ổn định với Responses API.
    """
    return {
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": query,
            }
        ],
    }


def normalize_history_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Chuẩn hóa history lấy từ DB/RAM về format model dễ hiểu.

    Hỗ trợ cả:
    - content dạng string
    - content dạng list input_text
    """
    normalized: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content", "")

        if role not in {"user", "assistant"}:
            continue

        if isinstance(content, list):
            normalized.append({
                "role": role,
                "content": content,
            })
            continue

        normalized.append({
            "role": role,
            "content": str(content),
        })

    return normalized


def get_system_root(request: Request) -> Any:
    """
    Lấy root system từ FastAPI app state.

    root là object chứa gateway/node.
    Tool executor sẽ dùng root để tìm node, đọc realtime, ghi actuator.
    """
    root = getattr(request.app.state, "root", None)

    if root is None:
        raise HTTPException(
            status_code=500,
            detail="System root is not initialized",
        )

    return root


def call_llm_with_node_tools(
    *,
    request: Request,
    query: str,
    message_history: list[dict[str, Any]],
    debug: bool = True,
) -> tuple[str, str]:
    """
    Gọi LLM + tool-calling cho hệ thống Node.

    Return:
    - ai_answer
    - output_mode
    """
    output_mode = detect_output_mode_from_query(query)
    instructions = get_output_rules(output_mode)
    root = get_system_root(request)

    ai_answer = run_with_tools(
        client=client,
        model=DEFAULT_MODEL,
        message_history=message_history,
        system=root,
        instructions=instructions,
        output_mode=output_mode,
        debug=debug,
    )

    return ai_answer, output_mode


# ============================================================
# ROUTES
# ============================================================

@router.post("/chatwithmemory-temp")
async def chat_temp(
    q: Question,
    request: Request,
    current_user: Annotated[
        User,
        Depends(require_roles("admin", "staff")),
    ],
):
    """
    Chat tạm có memory trong RAM.

    Dùng để test nhanh.
    Không phù hợp production nhiều user vì temp_message_history dùng chung.
    """
    temp_message_history.add_user_message(q.query)

    input_messages = normalize_history_messages(
        temp_message_history.get_messages()
    )

    ai_answer, output_mode = call_llm_with_node_tools(
        request=request,
        query=q.query,
        message_history=input_messages,
        debug=True,
    )

    temp_message_history.add_ai_message(ai_answer)

    return {
        "from": current_user.username,
        "answer": ai_answer,
        "format": output_mode,
        "mode": "temp-memory",
    }


@router.post("/chatwithmemory")
async def chat(
    q: Question,
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[
        User,
        Depends(require_roles("admin", "staff", "customer")),
    ],
):
    """
    Route chính:
    - Có lưu chat history vào DB.
    - Có tool-calling.
    - Có phân quyền.
    - Dùng root system để đọc/ghi Node realtime.
    """
    history = ChatHistory(
        session=session,
        user_id=current_user.id,
        n=10,
    )

    message_history = normalize_history_messages(
        history.get_messages()
    )

    message_history.append(
        build_user_message(q.query)
    )

    ai_answer, output_mode = call_llm_with_node_tools(
        request=request,
        query=q.query,
        message_history=message_history,
        debug=True,
    )

    # Chỉ lưu sau khi gọi LLM thành công.
    history.add_user(q.query)
    history.add_ai(ai_answer)

    return {
        "from": current_user.username,
        "answer": ai_answer,
        "format": output_mode,
        "mode": "db-memory",
    }


@router.get("/chatwithmemory-temp/history")
async def get_temp_history(
    current_user: Annotated[
        User,
        Depends(require_roles("admin", "staff")),
    ],
):
    """
    Xem temp history hiện tại.
    """
    return {
        "from": current_user.username,
        "messages": temp_message_history.get_messages(),
    }


@router.post("/chatwithmemory-temp/delete")
async def delete_temp_history(
    current_user: Annotated[
        User,
        Depends(require_roles("admin", "staff")),
    ],
):
    """
    Xóa temp history trong RAM.
    """
    temp_message_history.clear()

    return {
        "from": current_user.username,
        "status": "Success",
        "message": "Temp chat history deleted",
    }


@router.get("/history")
async def get_all_msg(
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[
        User,
        Depends(require_roles("admin", "staff", "customer")),
    ],
):
    """
    Lấy lịch sử chat đã lưu DB của user hiện tại.
    """
    msgs = get_messages_by_user(
        session=session,
        user_id=current_user.id,
        limit=20,
    )

    return {
        "from": current_user.username,
        "messages": msgs,
    }


@router.post("/delete-messages")
async def delete_messages(
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[
        User,
        Depends(require_roles("admin", "staff", "customer")),
    ],
):
    """
    Xóa toàn bộ chat history DB của user hiện tại.
    """
    delete_user_messages(
        session=session,
        user_id=current_user.id,
    )

    return {
        "from": current_user.username,
        "status": "Success",
        "message": "Chat history deleted",
    }