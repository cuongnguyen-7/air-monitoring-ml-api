import os
import sqlite3
import time
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any


DB_PATH = os.getenv("SCADA_WRITE_SCHEDULE_DB", "scada_write_schedules.sqlite3")


def _connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return dict(row)


def ts_to_iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def init_schedule_db():
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scada_write_schedules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                type TEXT NOT NULL CHECK(type IN ('real', 'sim')),
                gateway TEXT NOT NULL,
                node TEXT NOT NULL,
                tag TEXT NOT NULL,
                value REAL NOT NULL,

                run_at_ts REAL NOT NULL,
                run_at_iso TEXT NOT NULL,

                daily INTEGER NOT NULL DEFAULT 0,
                enabled INTEGER NOT NULL DEFAULT 1,

                status TEXT NOT NULL DEFAULT 'pending',
                last_run_ts REAL,
                last_error TEXT,

                created_at_ts REAL NOT NULL,
                updated_at_ts REAL NOT NULL
            )
        """)
        conn.commit()


def create_schedule(
    *,
    type_: str,
    gateway: str,
    node: str,
    tag: str,
    value: float,
    run_at_ts: float,
    run_at_iso: str,
    daily: bool,
    enabled: bool = True,
) -> Dict[str, Any]:
    now = time.time()

    with _connect() as conn:
        cur = conn.execute("""
            INSERT INTO scada_write_schedules (
                type, gateway, node, tag, value,
                run_at_ts, run_at_iso,
                daily, enabled,
                status, created_at_ts, updated_at_ts
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
        """, (
            type_,
            gateway,
            node,
            tag,
            value,
            run_at_ts,
            run_at_iso,
            1 if daily else 0,
            1 if enabled else 0,
            now,
            now,
        ))
        conn.commit()

        return get_schedule(cur.lastrowid)


def get_schedule(schedule_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("""
            SELECT * FROM scada_write_schedules
            WHERE id = ?
        """, (schedule_id,)).fetchone()

    return _row_to_dict(row) if row else None


def list_schedules() -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute("""
            SELECT * FROM scada_write_schedules
            ORDER BY run_at_ts ASC, id ASC
        """).fetchall()

    return [_row_to_dict(r) for r in rows]


def delete_schedule(schedule_id: int) -> int:
    with _connect() as conn:
        cur = conn.execute("""
            DELETE FROM scada_write_schedules
            WHERE id = ?
        """, (schedule_id,))
        conn.commit()
        return cur.rowcount


def claim_due_schedules(now_ts: float, limit: int = 50) -> List[Dict[str, Any]]:
    """
    Lấy schedule đã tới giờ và đánh dấu running để tránh chạy trùng.
    """
    claimed = []

    with _connect() as conn:
        rows = conn.execute("""
            SELECT * FROM scada_write_schedules
            WHERE enabled = 1
              AND status = 'pending'
              AND run_at_ts <= ?
            ORDER BY run_at_ts ASC, id ASC
            LIMIT ?
        """, (now_ts, limit)).fetchall()

        for row in rows:
            cur = conn.execute("""
                UPDATE scada_write_schedules
                SET status = 'running',
                    updated_at_ts = ?
                WHERE id = ?
                  AND status = 'pending'
                  AND enabled = 1
            """, (time.time(), row["id"]))

            if cur.rowcount == 1:
                claimed.append(_row_to_dict(row))

        conn.commit()

    return claimed


def _next_daily_ts(current_run_ts: float, now_ts: float) -> float:
    next_ts = current_run_ts + 86400

    while next_ts <= now_ts:
        next_ts += 86400

    return next_ts


def mark_schedule_success(schedule: Dict[str, Any]):
    """
    Once: chạy xong thì xóa.
    Daily: không xóa, dời sang ngày kế tiếp.
    """
    now = time.time()
    schedule_id = schedule["id"]

    if schedule.get("daily"):
        next_ts = _next_daily_ts(schedule["run_at_ts"], now)

        with _connect() as conn:
            conn.execute("""
                UPDATE scada_write_schedules
                SET run_at_ts = ?,
                    run_at_iso = ?,
                    status = 'pending',
                    last_run_ts = ?,
                    last_error = NULL,
                    updated_at_ts = ?
                WHERE id = ?
            """, (
                next_ts,
                ts_to_iso(next_ts),
                now,
                now,
                schedule_id,
            ))
            conn.commit()
    else:
        delete_schedule(schedule_id)


def mark_schedule_failed(schedule: Dict[str, Any], error: str):
    """
    Once lỗi thì giữ lại để user xem lỗi rồi xóa thủ công.
    Daily lỗi thì ghi lỗi và dời sang ngày kế tiếp.
    """
    now = time.time()
    schedule_id = schedule["id"]
    error = error[:1000]

    if schedule.get("daily"):
        next_ts = _next_daily_ts(schedule["run_at_ts"], now)

        with _connect() as conn:
            conn.execute("""
                UPDATE scada_write_schedules
                SET run_at_ts = ?,
                    run_at_iso = ?,
                    status = 'pending',
                    last_run_ts = ?,
                    last_error = ?,
                    updated_at_ts = ?
                WHERE id = ?
            """, (
                next_ts,
                ts_to_iso(next_ts),
                now,
                error,
                now,
                schedule_id,
            ))
            conn.commit()
    else:
        with _connect() as conn:
            conn.execute("""
                UPDATE scada_write_schedules
                SET status = 'error',
                    enabled = 0,
                    last_run_ts = ?,
                    last_error = ?,
                    updated_at_ts = ?
                WHERE id = ?
            """, (
                now,
                error,
                now,
                schedule_id,
            ))
            conn.commit()