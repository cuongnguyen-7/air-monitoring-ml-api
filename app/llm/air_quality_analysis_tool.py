# app/llm/air_quality_analysis_tool.py
from __future__ import annotations
import hashlib
import json
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from openai import OpenAI
from pydantic import BaseModel, Field
from app.scada.node_db import query_node_logs

TARGET_GATEWAY = "gateway_01"
TARGET_NODES = ["node_01", "node_02", "node_03"]

HISTORY_SAMPLE_INTERVAL_SECONDS = 30 * 60
HISTORY_SAMPLES_PER_NODE = 5
HISTORY_LOOKBACK_SECONDS = HISTORY_SAMPLE_INTERVAL_SECONDS * (HISTORY_SAMPLES_PER_NODE - 1)
HISTORY_QUERY_LIMIT_PER_NODE = 300
def _pick_interval_samples(
    rows: List[Dict[str, Any]],
    interval_seconds: int = HISTORY_SAMPLE_INTERVAL_SECONDS,
    samples: int = HISTORY_SAMPLES_PER_NODE,
) -> List[Dict[str, Any]]:
    if not rows:
        return []

    rows = [
        row for row in rows
        if row.get("ts") is not None
    ]

    rows.sort(key=lambda x: x.get("ts") or 0)

    if not rows:
        return []

    latest_ts = rows[-1].get("ts") or time.time()

    target_times = [
        latest_ts - i * interval_seconds
        for i in range(samples - 1, -1, -1)
    ]

    selected = []
    used_indexes = set()

    for target_ts in target_times:
        best_index = None
        best_distance = None

        for index, row in enumerate(rows):
            if index in used_indexes:
                continue

            row_ts = row.get("ts")
            if row_ts is None:
                continue

            distance = abs(float(row_ts) - float(target_ts))

            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_index = index

        if best_index is not None:
            used_indexes.add(best_index)
            selected.append(rows[best_index])

    selected.sort(key=lambda x: x.get("ts") or 0)
    return selected[-samples:]

class AiIssueModel(BaseModel):
    icon: str = Field(description="Short icon text, for example !, AI")
    title: str
    node: str
    message: str
    priority: Literal["Thấp", "Trung bình", "Cao"]
    level: Literal["low", "medium", "high"]


class AiAirQualityAnalysisModel(BaseModel):
    title: str
    confidence: int
    summary: str
    issues: List[AiIssueModel]


class MemoryCache:
    def __init__(self):
        self.lock = threading.Lock()
        self.result: Optional[Dict[str, Any]] = None
        self.payload_hash: Optional[str] = None
        self.created_at: Optional[float] = None


_CACHE = MemoryCache()


SYSTEM_PROMPT = """
Bạn là AI phân tích chất lượng không khí.

QUY TẮC BẮT BUỘC:
- Chỉ dựa trên JSON dữ liệu được cung cấp.
- Không bịa thêm gateway, node, cảm biến hoặc số liệu.
- Không tự bịa confidence. Dùng đúng analysis_confidence trong JSON.
- Trả về đúng schema.
- Viết ngắn gọn, phù hợp để hiển thị dashboard.
- Tập trung vào cảnh báo kỹ thuật/môi trường.
- Không đưa khuyến nghị y tế quá mức.
- Liệt kê 5 đến 8 vấn đề chính cần theo dõi.
- priority chỉ được là: Thấp, Trung bình, Cao.
- level chỉ được là: low, medium, high.
"""


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _iter_gateway_groups(system: Any):
    groups = [
        (getattr(system, "gateways", None), "real"),
        (getattr(system, "gateways_sim", None), "simulation"),
    ]

    for gateways, node_type in groups:
        if gateways is None:
            continue

        if isinstance(gateways, dict):
            items = gateways.items()
        else:
            items = [(getattr(gw, "name", ""), gw) for gw in gateways]

        for gateway_name, gateway_obj in items:
            gateway_name = getattr(gateway_obj, "name", None) or gateway_name
            yield gateway_name, gateway_obj, node_type


def _iter_nodes(gateway_obj: Any):
    nodes = getattr(gateway_obj, "nodes", None)

    if nodes is None:
        return

    if isinstance(nodes, dict):
        items = nodes.items()
    else:
        items = [(getattr(n, "name", ""), n) for n in nodes]

    for node_name, node_obj in items:
        node_name = getattr(node_obj, "name", None) or node_name
        yield node_name, node_obj


def _find_runtime_node(system: Any, gateway: str, node: str):
    for gateway_name, gateway_obj, node_type in _iter_gateway_groups(system):
        if gateway_name != gateway:
            continue

        for node_name, node_obj in _iter_nodes(gateway_obj):
            if node_name == node:
                return node_obj, node_type

    return None, "real"


def _compact_db_row(row: Dict[str, Any]) -> Dict[str, Any]:
    data = row.get("data") or {}

    telemetry = data.get("telemetry") or {}
    air_quality = data.get("air_quality") or {}
    ml_prediction = data.get("ml_prediction") or {}
    meta = data.get("meta") or {}

    return {
        "ts": row.get("ts") or data.get("ts"),
        "ts_iso": row.get("ts_iso") or data.get("ts_iso"),
        "temp": _safe_float(telemetry.get("temp")),
        "hum": _safe_float(telemetry.get("hum")),
        "co": _safe_float(telemetry.get("co")),
        "pm1": _safe_float(telemetry.get("pm1")),
        "pm25": _safe_float(telemetry.get("pm25")),
        "pm10": _safe_float(telemetry.get("pm10")),
        "aqi": _safe_float(air_quality.get("aqi")),
        "status": air_quality.get("status"),
        "comfort": air_quality.get("comfort"),
        "warning": meta.get("warning"),
        "alive": meta.get("alive"),
        "ml_available": ml_prediction.get("available"),
        "ml_summary": ml_prediction.get("summary"),
        "ml_risk_level": ml_prediction.get("risk_level"),
        "ml_anomaly": ml_prediction.get("anomaly"),
    }


def _compact_memory_history_item(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ts": item.get("timestamp") or item.get("ts_unix"),
        "ts_iso": item.get("ts_device"),
        "temp": _safe_float(item.get("temp")),
        "hum": _safe_float(item.get("hum")),
        "co": _safe_float(item.get("co")),
        "pm1": _safe_float(item.get("pm1")),
        "pm25": _safe_float(item.get("pm25")),
        "pm10": _safe_float(item.get("pm10")),
        "aqi": 0,
        "status": None,
        "comfort": None,
        "warning": None,
        "alive": None,
        "ml_available": None,
        "ml_summary": None,
        "ml_risk_level": None,
        "ml_anomaly": None,
    }


def _get_history_rows(system: Any, gateway: str, node: str) -> List[Dict[str, Any]]:
    runtime_node, node_type = _find_runtime_node(system, gateway, node)

    rows: List[Dict[str, Any]] = []

    now = time.time()
    start_ts = now - HISTORY_LOOKBACK_SECONDS - 10 * 60

    try:
        db_rows = query_node_logs(
            gateway=gateway,
            node=node,
            type_=node_type,
            start_ts=start_ts,
            end_ts=now,
            limit=HISTORY_QUERY_LIMIT_PER_NODE,
        )

        rows = [_compact_db_row(row) for row in db_rows]
        rows.sort(key=lambda x: x.get("ts") or 0)
    except Exception:
        rows = []

    if rows:
        return _pick_interval_samples(rows)

    if runtime_node is not None and hasattr(runtime_node, "history_to_list"):
        try:
            memory_rows = runtime_node.history_to_list()
            rows = [_compact_memory_history_item(x) for x in memory_rows]
            rows.sort(key=lambda x: x.get("ts") or 0)
            return _pick_interval_samples(rows)
        except Exception:
            return []

    return []


def _get_latest_runtime_data(system: Any, gateway: str, node: str) -> Dict[str, Any]:
    runtime_node, node_type = _find_runtime_node(system, gateway, node)

    if runtime_node is None:
        return {
            "gateway": gateway,
            "node": node,
            "type": node_type,
            "telemetry": {},
            "air_quality": {},
            "ml_prediction": {},
            "meta": {},
        }

    if hasattr(runtime_node, "to_dict") and callable(runtime_node.to_dict):
        data = runtime_node.to_dict()
    else:
        data = {}

    data["gateway"] = gateway
    data["node"] = node
    data.setdefault("type", node_type)

    return data


def _compute_trend(rows: List[Dict[str, Any]], key: str) -> str:
    if len(rows) < 2:
        return "stable"

    first = _safe_float(rows[0].get(key))
    last = _safe_float(rows[-1].get(key))
    delta = last - first

    if delta > 2:
        return "up"

    if delta < -2:
        return "down"

    return "stable"


def _aqi_level(aqi: float) -> str:
    if aqi <= 50:
        return "Tốt"
    if aqi <= 100:
        return "Trung bình"
    if aqi <= 150:
        return "Kém"
    if aqi <= 200:
        return "Xấu"
    if aqi <= 300:
        return "Rất xấu"
    return "Nguy hại"


def _summarize_one_node(system: Any, gateway: str, node: str) -> Dict[str, Any]:
    latest_runtime = _get_latest_runtime_data(system, gateway, node)
    rows = _get_history_rows(system, gateway, node)

    latest_row = rows[-1] if rows else {}

    telemetry = latest_runtime.get("telemetry") or {}
    air_quality = latest_runtime.get("air_quality") or {}
    ml_prediction = latest_runtime.get("ml_prediction") or {}
    meta = latest_runtime.get("meta") or {}

    latest_aqi = _safe_float(
        air_quality.get("aqi"),
        default=_safe_float(latest_row.get("aqi")),
    )

    latest_pm25 = _safe_float(
        telemetry.get("pm25"),
        default=_safe_float(latest_row.get("pm25")),
    )

    latest_pm10 = _safe_float(
        telemetry.get("pm10"),
        default=_safe_float(latest_row.get("pm10")),
    )

    latest_co = _safe_float(
        telemetry.get("co"),
        default=_safe_float(latest_row.get("co")),
    )

    latest_temp = _safe_float(
        telemetry.get("temp"),
        default=_safe_float(latest_row.get("temp")),
    )

    latest_hum = _safe_float(
        telemetry.get("hum"),
        default=_safe_float(latest_row.get("hum")),
    )

    return {
        "gateway": gateway,
        "node": node,
        "type": latest_runtime.get("type", "real"),
        "sample_count": len(rows),
        "latest": {
            "ts": latest_runtime.get("ts") or latest_row.get("ts"),
            "ts_iso": latest_runtime.get("ts_iso") or latest_row.get("ts_iso"),
            "aqi": latest_aqi,
            "aqi_level": _aqi_level(latest_aqi),
            "pm25": latest_pm25,
            "pm10": latest_pm10,
            "co": latest_co,
            "temp": latest_temp,
            "hum": latest_hum,
            "warning": meta.get("warning"),
            "alive": meta.get("alive"),
            "air_quality_status": air_quality.get("status") or latest_row.get("status"),
            "comfort": air_quality.get("comfort") or latest_row.get("comfort"),
            "ml_prediction": {
                "available": ml_prediction.get("available"),
                "summary": ml_prediction.get("summary"),
                "risk_level": ml_prediction.get("risk_level"),
                "anomaly": ml_prediction.get("anomaly"),
                "items": ml_prediction.get("items", []),
            },
        },
        "trend": {
            "aqi": _compute_trend(rows, "aqi"),
            "pm25": _compute_trend(rows, "pm25"),
            "pm10": _compute_trend(rows, "pm10"),
            "co": _compute_trend(rows, "co"),
            "temp": _compute_trend(rows, "temp"),
            "hum": _compute_trend(rows, "hum"),
        },
        "history": rows,
    }


def _compute_analysis_confidence(nodes: List[Dict[str, Any]]) -> int:
    if not nodes:
        return 0

    score = 0

    valid_latest_count = 0
    enough_history_count = 0
    alive_count = 0
    has_aqi_count = 0

    for node in nodes:
        latest = node.get("latest") or {}

        if (
            latest.get("pm25") is not None
            and latest.get("pm10") is not None
            and latest.get("co") is not None
            and latest.get("temp") is not None
            and latest.get("hum") is not None
        ):
            valid_latest_count += 1

        if _safe_int(node.get("sample_count")) >= 10:
            enough_history_count += 1

        if latest.get("alive") is True:
            alive_count += 1

        if _safe_float(latest.get("aqi")) > 0:
            has_aqi_count += 1

    node_count = len(nodes)

    score += round(35 * valid_latest_count / node_count)
    score += round(25 * enough_history_count / node_count)
    score += round(20 * has_aqi_count / node_count)
    score += round(20 * alive_count / node_count)

    return max(0, min(100, score))


def _build_payload(system: Any) -> Dict[str, Any]:
    nodes = [
        _summarize_one_node(system, TARGET_GATEWAY, node)
        for node in TARGET_NODES
    ]

    valid_aqi_nodes = [
        n for n in nodes
        if _safe_float((n.get("latest") or {}).get("aqi")) > 0
    ]

    if valid_aqi_nodes:
        highest_node = max(
            valid_aqi_nodes,
            key=lambda x: _safe_float((x.get("latest") or {}).get("aqi")),
        )

        average_aqi = sum(
            _safe_float((x.get("latest") or {}).get("aqi"))
            for x in valid_aqi_nodes
        ) / len(valid_aqi_nodes)
    else:
        highest_node = None
        average_aqi = 0

    confidence = _compute_analysis_confidence(nodes)

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "system": "air_quality_monitoring",
        "gateway": TARGET_GATEWAY,
        "analysis_confidence": confidence,
        "summary_stats": {
            "node_count": len(nodes),
            "average_aqi": round(average_aqi, 2),
            "average_aqi_level": _aqi_level(average_aqi),
            "highest_aqi_node": highest_node.get("node") if highest_node else None,
            "highest_aqi": (
                _safe_float((highest_node.get("latest") or {}).get("aqi"))
                if highest_node
                else 0
            ),
        },
        "nodes": nodes,
    }


def _payload_hash(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _fallback_analysis(payload: Dict[str, Any]) -> Dict[str, Any]:
    stats = payload.get("summary_stats") or {}
    nodes = payload.get("nodes") or []

    highest_node_name = stats.get("highest_aqi_node") or "--"
    highest_aqi = _safe_float(stats.get("highest_aqi"))
    average_level = stats.get("average_aqi_level") or "Không rõ"
    confidence = _safe_int(payload.get("analysis_confidence"))

    issues = []

    if highest_node_name != "--":
        issues.append({
            "icon": "!",
            "title": "Node có AQI cao nhất",
            "node": highest_node_name,
            "message": (
                f"{highest_node_name} có AQI {highest_aqi:.0f}, "
                "cần ưu tiên theo dõi trong gateway."
            ),
            "priority": "Cao" if highest_aqi >= 100 else "Trung bình",
            "level": "high" if highest_aqi >= 100 else "medium",
        })

    for node in nodes:
        name = node.get("node") or "--"
        trend = node.get("trend") or {}
        latest = node.get("latest") or {}

        if trend.get("pm25") == "up" or trend.get("pm10") == "up":
            issues.append({
                "icon": "AI",
                "title": "Xu hướng bụi tăng",
                "node": name,
                "message": (
                    f"{name} có xu hướng PM2.5 hoặc PM10 tăng trong dữ liệu lịch sử."
                ),
                "priority": "Trung bình",
                "level": "medium",
            })

        if latest.get("alive") is False:
            issues.append({
                "icon": "!",
                "title": "Node không còn cập nhật",
                "node": name,
                "message": f"{name} có trạng thái alive=false, cần kiểm tra kết nối.",
                "priority": "Cao",
                "level": "high",
            })

    if not issues:
        issues.append({
            "icon": "!",
            "title": "Dữ liệu ổn định",
            "node": payload.get("gateway") or TARGET_GATEWAY,
            "message": "Chưa phát hiện vấn đề nổi bật từ dữ liệu lịch sử hiện có.",
            "priority": "Thấp",
            "level": "low",
        })

    return {
        "title": "Phân tích từ AI",
        "confidence": confidence,
        "summary": (
            f"AI đánh giá chất lượng không khí hiện tại ở mức {average_level}. "
            f"Node có AQI cao nhất là {highest_node_name} với AQI {highest_aqi:.0f}."
        ),
        "issues": issues[:5],
    }


def _call_openai_analysis(
    client: OpenAI,
    model: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    response = client.responses.parse(
        model=model,
        input=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": json.dumps(payload, ensure_ascii=False),
            },
        ],
        text_format=AiAirQualityAnalysisModel,
    )

    parsed: AiAirQualityAnalysisModel = response.output_parsed
    result = parsed.model_dump()

    # Không cho model tự bịa confidence.
    result["confidence"] = _safe_int(payload.get("analysis_confidence"))

    return result


def analyze_air_quality_history_cached(
    client: OpenAI,
    model: str,
    system: Any,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    Tool chính cho AI Analytics.

    - force_refresh=False: nếu đã có kết quả trong RAM thì trả lại, không gọi OpenAI.
    - force_refresh=True: lấy lại lịch sử và gọi OpenAI phân tích lại.
    - Không lưu DB.
    """

    with _CACHE.lock:
        if not force_refresh and _CACHE.result is not None:
            cached_result = dict(_CACHE.result)
            cached_result["cached"] = True
            cached_result["cache_status"] = "returned_previous_analysis"
            cached_result["cache_created_at"] = _CACHE.created_at
            return cached_result

    payload = _build_payload(system)
    current_hash = _payload_hash(payload)

    try:
        analysis = _call_openai_analysis(
            client=client,
            model=model,
            payload=payload,
        )
        source = "openai"
    except Exception as exc:
        analysis = _fallback_analysis(payload)
        analysis["error"] = str(exc)
        source = "fallback_rule"

    result = {
        "status": "ok",
        "cached": False,
        "source": source,
        "payload_hash": current_hash,
        "analyzed_at": datetime.now().isoformat(timespec="seconds"),
        "input": {
            "gateway": payload.get("gateway"),
            "analysis_confidence": payload.get("analysis_confidence"),
            "summary_stats": payload.get("summary_stats"),
        },
        "analysis": analysis,
    }

    with _CACHE.lock:
        _CACHE.result = result
        _CACHE.payload_hash = current_hash
        _CACHE.created_at = time.time()

    return result


def get_cached_air_quality_analysis() -> Dict[str, Any]:
    with _CACHE.lock:
        if _CACHE.result is None:
            return {
                "status": "empty",
                "message": "No AI analysis has been created yet.",
            }

        cached_result = dict(_CACHE.result)
        cached_result["cached"] = True
        cached_result["cache_status"] = "returned_previous_analysis"
        cached_result["cache_created_at"] = _CACHE.created_at
        return cached_result


def clear_air_quality_analysis_cache() -> Dict[str, Any]:
    with _CACHE.lock:
        _CACHE.result = None
        _CACHE.payload_hash = None
        _CACHE.created_at = None

    return {
        "status": "ok",
        "message": "AI analysis cache cleared.",
    }