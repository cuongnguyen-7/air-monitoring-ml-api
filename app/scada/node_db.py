# app/scada/node_db.py

import sqlite3
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional
import pandas as pd

DB_PATH = Path("database.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_node_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS node_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        gateway TEXT NOT NULL,
        node TEXT NOT NULL,
        type TEXT NOT NULL,
        ts REAL NOT NULL,
        ts_iso TEXT NOT NULL,
        data TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE INDEX IF NOT EXISTS idx_node_logs_time
    ON node_logs(ts)
    """)

    cur.execute("""
    CREATE INDEX IF NOT EXISTS idx_node_logs_node_time
    ON node_logs(gateway, node, type, ts)
    """)

    conn.commit()
    conn.close()


def insert_node_log(gateway: str, node: str, type_: str, data: dict):
    now = datetime.now(timezone.utc)
    ts = now.timestamp()

    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO node_logs (gateway, node, type, ts, ts_iso, data)
    VALUES (?, ?, ?, ?, ?, ?)
    """, (
        gateway,
        node,
        type_,
        ts,
        now.isoformat(),
        json.dumps(data, ensure_ascii=False)
    ))

    conn.commit()
    conn.close()


def query_node_logs(
    gateway: Optional[str] = None,
    node: Optional[str] = None,
    type_: Optional[str] = None,
    start_ts: Optional[float] = None,
    end_ts: Optional[float] = None,
    limit: int = 1000,
):
    conn = get_conn()
    cur = conn.cursor()

    sql = "SELECT * FROM node_logs WHERE 1=1"
    params = []

    if gateway:
        sql += " AND gateway = ?"
        params.append(gateway)

    if node:
        sql += " AND node = ?"
        params.append(node)

    if type_:
        sql += " AND type = ?"
        params.append(type_)

    if start_ts:
        sql += " AND ts >= ?"
        params.append(start_ts)

    if end_ts:
        sql += " AND ts <= ?"
        params.append(end_ts)

    sql += " ORDER BY ts ASC LIMIT ?"
    params.append(limit)

    rows = cur.execute(sql, params).fetchall()
    conn.close()

    return [
        {
            "id": r["id"],
            "gateway": r["gateway"],
            "node": r["node"],
            "type": r["type"],
            "ts": r["ts"],
            "ts_iso": r["ts_iso"],
            "data": json.loads(r["data"]),
        }
        for r in rows
    ]


def timestamp_from_date(date_str: str):
    # date_str: "2026-04-26"
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    start = dt.replace(tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    return start.timestamp(), end.timestamp()


def timestamp_recent(minutes: int):
    now = datetime.now(timezone.utc)
    start = now - timedelta(minutes=minutes)
    return start.timestamp(), now.timestamp()

def delete_node_logs(
    gateway=None,
    node=None,
    type_=None,
    start_ts=None,
    end_ts=None,
):
    conn = get_conn()
    cur = conn.cursor()

    sql = "DELETE FROM node_logs WHERE 1=1"
    params = []

    if gateway:
        sql += " AND gateway = ?"
        params.append(gateway)

    if node:
        sql += " AND node = ?"
        params.append(node)

    if type_:
        sql += " AND type = ?"
        params.append(type_)

    if start_ts:
        sql += " AND ts >= ?"
        params.append(start_ts)

    if end_ts:
        sql += " AND ts <= ?"
        params.append(end_ts)

    cur.execute(sql, params)
    deleted = cur.rowcount

    conn.commit()
    conn.close()

    return deleted


def delete_all_node_logs():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("DELETE FROM node_logs")
    deleted = cur.rowcount

    conn.commit()
    conn.close()

    return deleted


def count_node_logs():
    conn = get_conn()
    cur = conn.cursor()

    rows = cur.execute("""
        SELECT gateway, node, type, COUNT(*) AS count
        FROM node_logs
        GROUP BY gateway, node, type
        ORDER BY gateway, node, type
    """).fetchall()

    conn.close()

    return [dict(r) for r in rows]


def get_latest_node_logs(limit: int = 20):
    conn = get_conn()
    cur = conn.cursor()

    rows = cur.execute("""
        SELECT *
        FROM node_logs
        ORDER BY ts DESC
        LIMIT ?
    """, (limit,)).fetchall()

    conn.close()

    return [
        {
            "id": r["id"],
            "gateway": r["gateway"],
            "node": r["node"],
            "type": r["type"],
            "ts": r["ts"],
            "ts_iso": r["ts_iso"],
            "data": json.loads(r["data"]),
        }
        for r in rows
    ]





def _safe_float(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value, default=None):
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _flatten_node_log_row(row):
    """
    Convert 1 dòng node_logs trong DB thành DataFrame row cho ML.

    Quy ước đơn giản:
    - ts_unix = thời gian app ghi DB, tức row["ts"]
    - Không dùng timestamp từ device
    - seq chỉ dùng để chống ghi/trùng packet
    """

    raw = json.loads(row["data"])

    telemetry = raw.get("telemetry", {})
    meta = raw.get("meta", {})

    if not isinstance(telemetry, dict):
        telemetry = {}

    if not isinstance(meta, dict):
        meta = {}

    app_ts = _safe_float(row["ts"])

    return {
        "id": row["id"],
        "gateway": row["gateway"],
        "node": row["node"],
        "type": row["type"],

        # Thời gian app ghi DB, dùng làm trục thời gian chính cho ML
        "ts_unix": app_ts,
        "ts_iso": row["ts_iso"],

        # Telemetry
        "temp": _safe_float(telemetry.get("temp", raw.get("temp"))),
        "hum": _safe_float(telemetry.get("hum", raw.get("hum"))),
        "co": _safe_float(telemetry.get("co", raw.get("co"))),
        "pm1": _safe_float(telemetry.get("pm1", raw.get("pm1"))),
        "pm25": _safe_float(telemetry.get("pm25", raw.get("pm25"))),
        "pm10": _safe_float(telemetry.get("pm10", raw.get("pm10"))),
        "rssi": _safe_float(telemetry.get("rssi", raw.get("rssi"))),
        "snr": _safe_float(telemetry.get("snr", raw.get("snr"))),

        # Packet info
        "seq": _safe_int(meta.get("seq", raw.get("seq")), default=0),
        "update_flag": _safe_int(
            meta.get("update_flag", raw.get("update_flag")),
            default=0
        ),
    }


def _add_time_gap_features(
    df: pd.DataFrame,
    max_gap_seconds: float = 60.0,
    timezone_name: str = "Asia/Ho_Chi_Minh",
):
    """
    Thêm feature thời gian và chia segment để tránh lag nối xuyên qua gap.

    Ví dụ:
    08:00 -> 08:01 -> 08:02 là cùng segment.
    08:02 -> 14:00 là gap lớn, bắt đầu segment mới.
    """

    df = df.copy()

    if df.empty:
        return df

    df = df.sort_values("ts_unix").reset_index(drop=True)

    # Khoảng thời gian giữa 2 mẫu liên tiếp
    df["dt_seconds"] = df["ts_unix"].diff()
    df["dt_seconds"] = df["dt_seconds"].fillna(0.0)

    # Nếu gap quá lớn hoặc timestamp bị lùi thì cắt segment
    df["is_gap"] = (
        (df["dt_seconds"] > max_gap_seconds)
        | (df["dt_seconds"] < 0)
    ).astype(int)

    df["segment_id"] = df["is_gap"].cumsum()

    # dt âm thì đưa về 0 để tránh model học giá trị sai
    df["dt_seconds"] = df["dt_seconds"].clip(lower=0.0)

    # Feature chu kỳ thời gian
    time_local = pd.to_datetime(
        df["ts_unix"],
        unit="s",
        utc=True,
        errors="coerce"
    ).dt.tz_convert(timezone_name)

    df["hour"] = time_local.dt.hour.fillna(0).astype(int)
    df["minute"] = time_local.dt.minute.fillna(0).astype(int)
    df["day_of_week"] = time_local.dt.dayofweek.fillna(0).astype(int)

    return df


def load_node_ml_dataframe(
    gateway: Optional[str] = None,
    node: Optional[str] = None,
    type_: Optional[str] = "real",
    limit: int = 1000,
    max_gap_seconds: float = 60.0,
):
    """
    Lấy dữ liệu từ DB ra để train/predict ML.

    - Lấy tối đa `limit` mẫu mới nhất.
    - Sort lại theo thời gian tăng dần.
    - Flatten JSON telemetry.
    - Lọc update_flag = 1.
    - Drop duplicate theo seq + ts_unix.
    - Thêm dt_seconds, is_gap, segment_id, hour, minute, day_of_week.
    """

    conn = get_conn()
    cur = conn.cursor()

    sql = """
        SELECT *
        FROM node_logs
        WHERE 1=1
    """

    params = []

    if gateway is not None:
        sql += " AND gateway = ?"
        params.append(gateway)

    if node is not None:
        sql += " AND node = ?"
        params.append(node)

    if type_ is not None:
        sql += " AND type = ?"
        params.append(type_)

    # Lấy mẫu mới nhất trước, sau đó sort ASC lại ở Python
    sql += " ORDER BY ts DESC LIMIT ?"
    params.append(limit)

    rows = cur.execute(sql, params).fetchall()
    conn.close()

    if not rows:
        return pd.DataFrame()

    records = [_flatten_node_log_row(r) for r in rows]
    df = pd.DataFrame(records)

    if df.empty:
        return df

    # Chỉ giữ mẫu fresh
    if "update_flag" in df.columns:
        df = df[df["update_flag"] == 1].copy()

    # Ép kiểu số
    numeric_cols = [
        "ts_unix",
        "temp",
        "hum",
        "co",
        "pm1",
        "pm25",
        "pm10",
        "rssi",
        "snr",
        "seq",
        "update_flag",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Các cột bắt buộc cho ML hiện tại
    required_cols = ["ts_unix", "pm1", "pm25", "pm10", "co", "temp", "hum"]
    df = df.dropna(subset=required_cols).copy()

    if df.empty:
        return df

    df = df.sort_values("ts_unix").reset_index(drop=True)

    # Drop duplicate:
    # Logger có thể ghi cùng 1 packet nhiều lần nếu node chưa update.
    if "seq" in df.columns and df["seq"].notna().any():
        df = df.drop_duplicates(subset=["seq"], keep="last")
    else:
        df = df.drop_duplicates(subset=["ts_unix"], keep="last")

    df = df.sort_values("ts_unix").reset_index(drop=True)

    df = _add_time_gap_features(
        df,
        max_gap_seconds=max_gap_seconds,
    )

    return df.reset_index(drop=True)


def count_node_ml_samples_after(
    gateway: Optional[str] = None,
    node: Optional[str] = None,
    type_: Optional[str] = "real",
    after_ts_unix: Optional[float] = None,
    max_gap_seconds: float = 60.0,
    scan_limit: int = 200000,
):
    """
    Đếm số mẫu ML mới sau lần train gần nhất.

    Dùng để quyết định:
    - cứ thêm 60 mẫu mới thì train lại
    - sau này bạn đổi 60 thành 300 là được
    """

    df = load_node_ml_dataframe(
        gateway=gateway,
        node=node,
        type_=type_,
        limit=scan_limit,
        max_gap_seconds=max_gap_seconds,
    )

    if df.empty:
        return 0

    if after_ts_unix is not None:
        df = df[df["ts_unix"] > float(after_ts_unix)].copy()

    return len(df)