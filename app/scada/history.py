from collections import deque
from typing import Deque, Dict, Any, List, Optional
from datetime import datetime, timezone
import time

# sai lệch thời gian khi truy vấn theo mốc,ví dụ: hỏi dữ liệu lúc 6h00, lấy mẫu gần nhất trong 5 phút
MAX_TIME_OFFSET = 5 * 60  # (seconds) 5 phút

class HistoryBuffer:
    """In-memory circular buffer for SCADA data history"""
    def __init__(self, maxlen: int = 60):
        #maxlen - số mẫu tối đa lưu trong bộ nhớ
        self._data: Deque[Dict[str, Any]] = deque(maxlen=maxlen)

    def add(self, **values):
        now_utc = datetime.now(timezone.utc)
        now_local = now_utc.astimezone()  # local timezone server

        self._data.append({
            "ts": now_utc.timestamp(),
            "ts_iso": now_utc.isoformat(),  # ISO UTC
            "ts_human": now_local.strftime("%d/%m/%Y %H:%M:%S"),
            **values
        })

    def get_all(self):
        return list(self._data)

    def to_list(self) -> List[Dict[str, Any]]:
        return list(self._data)

    def latest(self):
        return self._data[-1] if self._data else None #Lấy mẫu dữ liệu mới nhất

    def recent(self, minutes: float = 10) -> List[Dict[str, Any]]:
        #Lấy các mẫu trong 1 khoảng thời gian mới nhất
        now = time.time()
        threshold = now - minutes * 60
        return [d for d in self._data if d["ts"] >= threshold]

    def before_now(self, minutes: float):
        #Lấy 1 mẫu gần nhất tại thời điểm X phút trước hiện tại
        target_ts = time.time() - minutes * 60
        return self._nearest(target_ts)

    def at_time(self, time_iso: str):
        #lấy mẫu gần nhất tại một mốc thời gian cụ thể (ISO format)
        #.at_time("2025-12-16T06:00:00Z")
        #nếu không có dữ liệu trong ±5 phút - trả về none
        target_ts = datetime.fromisoformat(
            time_iso.replace("Z", "+00:00")
        ).timestamp()
        return self._nearest(target_ts)

    def to_dataframe(self):
        import pandas as pd
        if not self._data:
            return pd.DataFrame()
        return pd.DataFrame(list(self._data))

    def telemetry_dataframe(
            self,
            columns: Optional[List[str]] = None,
            only_fresh: bool = False,
    ):
        import pandas as pd

        if not self._data:
            return pd.DataFrame()

        df = pd.DataFrame(list(self._data))

        if only_fresh and "update_flag" in df.columns:
            df = df[df["update_flag"] == 1].copy()

        default_columns = [
            "ts",
            "ts_iso",
            "ts_human",
            "ts_device",
            "temp",
            "hum",
            "co",
            "pm1",
            "pm25",
            "pm10",
            "rssi",
            "snr",
            "update_flag",
            "seq",
            "ts_unix",
            "timestamp",
        ]

        selected = columns if columns is not None else default_columns
        selected = [c for c in selected if c in df.columns]

        return df[selected].copy()


    # INTERNAL METHOD
    def _nearest(self, target_ts: float):
        #tìm mẫu ghi có timestamp gần nhất với target_ts
        if not self._data:
            return None
        nearest = min(self._data, key=lambda d: abs(d["ts"] - target_ts))
        delta = abs(nearest["ts"] - target_ts)
        if delta > MAX_TIME_OFFSET:
            return None
        return nearest

    def clear(self):
        self._data.clear()


