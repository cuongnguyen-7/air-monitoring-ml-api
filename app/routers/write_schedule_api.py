import asyncio
import time
from datetime import datetime
from typing import Annotated, Literal, Optional
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Request, FastAPI
from pydantic import BaseModel, Field

from app.core.deps import require_roles
from app.models.schemas import User

from app.scada.write_schedule_db import (
    init_schedule_db,
    create_schedule,
    get_schedule,
    list_schedules,
    delete_schedule,
    claim_due_schedules,
    mark_schedule_success,
    mark_schedule_failed,
)


router = APIRouter(prefix="/scada/schedules", tags=["scada-schedules"])

ScadaWriteUser = Annotated[
    User,
    Depends(require_roles("admin", "staff")),
]

LOCAL_TZ = ZoneInfo("Asia/Ho_Chi_Minh")


class CreateWriteScheduleBody(BaseModel):
    type: Literal["real", "sim", "simulation"] = Field(
        "real",
        description="real hoặc sim",
    )
    gw: str = Field(..., min_length=1, description="Tên gateway")
    node: str = Field(..., min_length=1, description="Tên node")
    tag: str = Field(..., min_length=1, description="Tag cần write")
    value: float = Field(..., description="Giá trị cần write")
    run_at: str = Field(
        ...,
        description="ISO datetime. Ví dụ: 2026-05-29T18:30:00+07:00 hoặc 2026-05-29T18:30:00",
    )
    daily: bool = Field(
        False,
        description="False: chạy 1 lần rồi xóa. True: chạy hằng ngày và không xóa.",
    )
    enabled: bool = True


def _normalize_type(type_: str) -> str:
    type_ = type_.lower().strip()

    if type_ == "simulation":
        return "sim"

    if type_ not in ("real", "sim"):
        raise HTTPException(400, "type must be real or sim")

    return type_


def _parse_run_at(run_at: str) -> tuple[float, str]:
    try:
        dt = datetime.fromisoformat(run_at.replace("Z", "+00:00"))
    except Exception:
        raise HTTPException(
            400,
            "run_at must be ISO datetime, example: 2026-05-29T18:30:00+07:00",
        )

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=LOCAL_TZ)

    return dt.timestamp(), dt.isoformat()


def _get_root(app: FastAPI):
    root = getattr(app.state, "root", None)

    if root is None:
        raise HTTPException(500, "SCADA root is not ready")

    return root


def _find_gateway_and_node(root, type_: str, gw: str, node: str):
    """
    Check gateway + node tồn tại trước khi tạo schedule và trước khi execute.
    """
    if type_ == "real":
        gateway = root.find_gateway(gw)
        node_obj = root.find_node(gw, node)
    else:
        gateway = root.find_gateway_sim(gw)
        node_obj = root.find_node_sim(gw, node)

    if not gateway:
        raise ValueError("Gateway not found")

    if not node_obj:
        raise ValueError("Node not found")

    return gateway, node_obj


@router.post("/write")
def create_write_schedule(
    body: CreateWriteScheduleBody,
    request: Request,
    current_user: ScadaWriteUser,
):
    """
    Tạo schedule chỉ cho lệnh write.

    - daily = false: chạy xong xóa khỏi SQLite.
    - daily = true: chạy xong giữ lại, tự dời sang ngày kế tiếp.
    """
    root = _get_root(request.app)

    type_ = _normalize_type(body.type)

    try:
        _find_gateway_and_node(root, type_, body.gw, body.node)
    except ValueError as e:
        raise HTTPException(404, str(e))

    run_at_ts, run_at_iso = _parse_run_at(body.run_at)

    schedule = create_schedule(
        type_=type_,
        gateway=body.gw,
        node=body.node,
        tag=body.tag,
        value=body.value,
        run_at_ts=run_at_ts,
        run_at_iso=run_at_iso,
        daily=body.daily,
        enabled=body.enabled,
    )

    return {
        "status": "success",
        "schedule": schedule,
    }


@router.get("")
def get_write_schedules(current_user: ScadaWriteUser):
    schedules = list_schedules()

    return {
        "count": len(schedules),
        "data": schedules,
    }


@router.get("/{schedule_id}")
def get_write_schedule(
    schedule_id: int,
    current_user: ScadaWriteUser,
):
    schedule = get_schedule(schedule_id)

    if not schedule:
        raise HTTPException(404, "Schedule not found")

    return schedule


@router.delete("/{schedule_id}")
def remove_write_schedule(
    schedule_id: int,
    current_user: ScadaWriteUser,
):
    deleted = delete_schedule(schedule_id)

    if deleted == 0:
        raise HTTPException(404, "Schedule not found")

    return {
        "status": "success",
        "deleted": deleted,
    }


async def _execute_schedule(app: FastAPI, schedule: dict):
    try:
        root = getattr(app.state, "root", None)

        if root is None:
            raise RuntimeError("SCADA root is not ready")

        gateway, _ = _find_gateway_and_node(
            root,
            schedule["type"],
            schedule["gateway"],
            schedule["node"],
        )

        gateway.write(
            f"{schedule['node']}/{schedule['tag']}",
            float(schedule["value"]),
        )

        mark_schedule_success(schedule)

    except Exception as e:
        mark_schedule_failed(schedule, str(e))


async def scada_write_schedule_worker(app: FastAPI):
    """
    Background loop.
    Mỗi 1 giây check schedule tới hạn.
    """
    init_schedule_db()

    while True:
        try:
            if not hasattr(app.state, "root"):
                await asyncio.sleep(1)
                continue

            now_ts = time.time()
            due_schedules = claim_due_schedules(now_ts)

            for schedule in due_schedules:
                await _execute_schedule(app, schedule)

        except Exception:
            pass

        await asyncio.sleep(1)


def register_scada_write_schedule(app: FastAPI):
    """
    Gọi trong main.py:

        from app.routers.write_schedule_api import register_scada_write_schedule

        register_scada_write_schedule(app)
    """
    init_schedule_db()
    app.include_router(router)

    @app.on_event("startup")
    async def _start_scada_write_schedule_worker():
        init_schedule_db()

        if not hasattr(app.state, "scada_write_schedule_task"):
            app.state.scada_write_schedule_task = asyncio.create_task(
                scada_write_schedule_worker(app)
            )

    @app.on_event("shutdown")
    async def _stop_scada_write_schedule_worker():
        task: Optional[asyncio.Task] = getattr(
            app.state,
            "scada_write_schedule_task",
            None,
        )

        if task:
            task.cancel()