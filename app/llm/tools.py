# app/llm/tools.py
from __future__ import annotations

from typing import Any, Dict, Optional

from app.scada.write_schedule_db import (
    create_schedule,
)
from app.scada.node_db import (
    count_node_logs,
    query_node_logs,
    timestamp_from_date,
    timestamp_recent,
)
from datetime import datetime
# This module defines the tools that the LLM can use to interact with the SCADA node system.

# User must specify exactly one gateway and one node.
# - Không cho phép hỏi tất cả node cùng lúc.
# - Lý do hệ thống có thể có vài trăm node, response sẽ rất lớn và tốn token.
# - Vì vậy mọi tool đọc realtime hoặc lịch sử đều bắt buộc có gateway + node.
REQUIRE_ONE_NODE_MESSAGE = (
    "Bạn chỉ được hỏi cụ thể một node. "
    "Vui lòng nhập rõ gateway và node, ví dụ: gateway_01 node_01."
)

# - Nếu user không yêu cầu số mẫu cụ thể thì lấy mặc định 20 mẫu.
DEFAULT_HISTORY_LIMIT = 20

# - Không cho lấy quá 50 mẫu/lần để tránh response quá dài.
MAX_HISTORY_LIMIT = 50


# - Không cho hỏi kiểu "dữ liệu gần đây" quá 120 phút.
MAX_HISTORY_RECENT_MINUTES = 120

# - Không cho query range quá 24 giờ/lần.
MAX_HISTORY_RANGE_SECONDS = 24 * 60 * 60


# ============================================================
# VALID FIELDS
# ============================================================

# Actuators that the LLM is allowed to write.
# - Chỉ các trường trong danh sách này mới được ghi.
# - Telemetry tuyệt đối không được ghi vì đó là dữ liệu cảm biến.
# - relay1, relay2 chỉ nhận 0/1.
# - motor PWM chỉ nhận 0..100.
VALID_ACTUATORS = {
    "relay1": {"type": "int", "min": 0, "max": 1},
    "relay2": {"type": "int", "min": 0, "max": 1},
    "motor1_pwm": {"type": "int", "min": 0, "max": 100},
    "motor2_pwm": {"type": "int", "min": 0, "max": 100},
}

# Sections that can be returned when reading realtime node data.
# - all: lấy toàn bộ dữ liệu node.
# - telemetry: dữ liệu cảm biến.
# - actuator: trạng thái relay/motor.
# - meta: trạng thái phụ như alive, warning, timestamp.
# - limits: ngưỡng cảnh báo.
# - alerts: danh sách cảnh báo.
# - air_quality: AQI/fuzzy.
# - ml_prediction: kết quả dự đoán ML.
VALID_NODE_SECTIONS = {
    "all",
    "telemetry",
    "actuator",
    "meta",
    "limits",
    "alerts",
    "air_quality",
    "ml_prediction",
}

tools = [
    {
        "type": "function",
        "name": "get_node_schema",
        "description": (
            "Return a short description of the node structure. "
            "Use this when the user asks what data a node has: telemetry, "
            "actuator, limits, alerts, AQI, or ML prediction. "
            "This tool is read-only."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "type": "function",
        "name": "get_realtime_nodes",
        "description": (
            "Read realtime data from one specific node. "
            "gateway and node are required. "
            "Do not use this tool to read all nodes at once because the data can be very large. "
            "This tool is read-only."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "gateway": {
                    "type": "string",
                    "description": "Required gateway name.",
                },
                "node": {
                    "type": "string",
                    "description": "Required node name.",
                },
                "section": {
                    "type": "string",
                    "enum": list(VALID_NODE_SECTIONS),
                    "description": (
                        "Data section to read. "
                        "all = full node; telemetry = sensor data; actuator = relay/motor; "
                        "meta = status metadata; limits = warning limits; alerts = alarms; "
                        "air_quality = AQI/fuzzy; ml_prediction = ML result."
                    ),
                },
            },
            "required": ["gateway", "node"],
        },
    },
    {
        "type": "function",
        "name": "analyze_node_history",
        "description": (
            "Read database history from one specific node. "
            "gateway and node are required. "
            "Do not read history from all nodes at once. "
            f"Default limit is {DEFAULT_HISTORY_LIMIT}, maximum limit is {MAX_HISTORY_LIMIT}. "
            "This tool is read-only."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "gateway": {
                    "type": "string",
                    "description": "Required gateway name.",
                },
                "node": {
                    "type": "string",
                    "description": "Required node name.",
                },
                "type_": {
                    "type": "string",
                    "enum": ["real", "simulation"],
                    "description": "Node type. Default is real.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["latest", "recent", "date", "range", "count"],
                    "description": (
                        "latest = latest sample; recent = last N minutes; "
                        "date = data from date YYYY-MM-DD; "
                        "range = data from start_ts to end_ts; "
                        "count = count logs for the specified node."
                    ),
                },
                "minutes": {
                    "type": "number",
                    "description": (
                        f"Number of recent minutes when mode=recent. "
                        f"Maximum is {MAX_HISTORY_RECENT_MINUTES}."
                    ),
                },
                "date": {
                    "type": "string",
                    "description": "Date in YYYY-MM-DD format when mode=date.",
                },
                "start_ts": {
                    "type": "number",
                    "description": "Start Unix timestamp when mode=range.",
                },
                "end_ts": {
                    "type": "number",
                    "description": "End Unix timestamp when mode=range.",
                },
                "limit": {
                    "type": "integer",
                    "description": (
                        f"Maximum rows returned. Default is {DEFAULT_HISTORY_LIMIT}, "
                        f"maximum is {MAX_HISTORY_LIMIT}."
                    ),
                },
            },
            "required": ["gateway", "node", "mode"],
        },
    },
    {
        "type": "function",
        "name": "write_node_actuator",
        "description": (
            "Write actuator value to a node. "
            "Only use this when the user asks to turn relay on/off or change motor PWM. "
            "Do not use this tool to modify telemetry."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "gateway": {
                    "type": "string",
                    "description": "Gateway that contains the node.",
                },
                "node": {
                    "type": "string",
                    "description": "Target node name.",
                },
                "actuator": {
                    "type": "string",
                    "enum": list(VALID_ACTUATORS.keys()),
                    "description": "Actuator field to write.",
                },
                "value": {
                    "description": "Value to write.",
                },
            },
            "required": ["gateway", "node", "actuator", "value"],
        },
    },
    {
        "type": "function",
        "name": "write_sim_node",
        "description": (
            "Write simulation node parameters. "
            "Only for simulation nodes in gateway_02 or gateway_03. "
    
            "Supported tags:\n"
            "- TSET\n"
    
            "- HEATER_FAN/MODE\n"
            "- HEATER_FAN/START\n"
            "- HEATER_FAN/STOP\n"
            "- HEATER_FAN/RESET\n"
            "- HEATER_FAN/SET_SPEED\n"
    
            "- CHILLER_FAN/MODE\n"
            "- CHILLER_FAN/START\n"
            "- CHILLER_FAN/STOP\n"
            "- CHILLER_FAN/RESET\n"
            "- CHILLER_FAN/SET_SPEED"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "gateway": {"type": "string"},
                "node": {"type": "string"},
                "tag": {"type": "string"},
                "value": {}
            },
            "required": [
                "gateway",
                "node",
                "tag",
                "value"
            ]
        }
    },
    {
        "type": "function",
        "name": "create_write_schedule",
        "description": (
            "Create a write schedule for real or simulation nodes. "
            "IMPORTANT:\n"
            "- Always use a future datetime."
            "- Never create schedules in the past."
            "- Use the current date and time as reference."
            "- run_at MUST be a full ISO datetime.\n"
            "- Do NOT use '07:00', '7am', '7h sáng', 'tomorrow morning'.\n"
            "- Always convert natural language time into ISO datetime.\n"
            "- Use Asia/Ho_Chi_Minh timezone (+07:00).\n"
    
            "Examples:\n"
            "- 7h sáng ngày mai -> 2026-06-02T07:00:00+07:00\n"
            "- 18h hôm nay -> 2026-06-01T18:00:00+07:00\n"
            "- 22h30 tối nay -> 2026-06-01T22:30:00+07:00\n"
            "Real node writable fields:\n"
            "- relay1\n"
            "- relay2\n"
            "- motor1_pwm\n"
            "- motor2_pwm\n"
    
            "Simulation writable fields:\n"
            "- TSET\n"
            "- HEATER_FAN/MODE\n"
            "- HEATER_FAN/START\n"
            "- HEATER_FAN/STOP\n"
            "- HEATER_FAN/RESET\n"
            "- HEATER_FAN/SET_SPEED\n"
            "- CHILLER_FAN/MODE\n"
            "- CHILLER_FAN/START\n"
            "- CHILLER_FAN/STOP\n"
            "- CHILLER_FAN/RESET\n"
            "- CHILLER_FAN/SET_SPEED"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "type_": {
                    "type": "string"
                },
                "gateway": {
                    "type": "string"
                },
                "node": {
                    "type": "string"
                },
                "tag": {
                    "type": "string"
                },
                "value": {},
                "run_at": {
                    "type": "string"
                },
                "daily": {
                    "type": "boolean"
                }
            },
            "required": [
                "type_",
                "gateway",
                "node",
                "tag",
                "value",
                "run_at"
            ]
        }
    },
]



# HELPER FUNCTIONS
def _normalize_gateway_node(
    gateway: Optional[str],
    node: Optional[str],
) -> tuple[str, str, Optional[Dict[str, Any]]]:
    gateway_name = str(gateway or "").strip()
    node_name = str(node or "").strip()

    if gateway_name and node_name:
        return gateway_name, node_name, None

    error = {
        "status": "error",
        "message": REQUIRE_ONE_NODE_MESSAGE,
        "required": ["gateway", "node"],
        "example": {
            "gateway": "gateway_01",
            "node": "node_01",
        },
    }

    return gateway_name, node_name, error


def _iter_gateway_groups(system: Any):

    gateway_groups = [
        (getattr(system, "gateways", None), "real"),
        (getattr(system, "gateways_sim", None), "simulation"),
    ]

    for gateways, node_type in gateway_groups:
        if gateways is None:
            continue

        if isinstance(gateways, dict):
            gateway_items = gateways.items()
        else:
            gateway_items = [
                (getattr(gw, "name", ""), gw)
                for gw in gateways
            ]

        for gateway_key, gateway_obj in gateway_items:
            gateway_name = getattr(gateway_obj, "name", None) or gateway_key
            yield gateway_name, gateway_obj, node_type


def _iter_nodes(gateway_obj: Any):
    nodes = getattr(gateway_obj, "nodes", None)

    if nodes is None:
        return

    if isinstance(nodes, dict):
        node_items = nodes.items()
    else:
        node_items = [
            (getattr(node_obj, "name", ""), node_obj)
            for node_obj in nodes
        ]

    for node_key, node_obj in node_items:
        node_name = getattr(node_obj, "name", None) or node_key
        yield node_name, node_obj


def _node_to_dict(
    node_obj: Any,
    gateway_name: str,
    node_name: str,
    node_type: str,
) -> Dict[str, Any]:
    if hasattr(node_obj, "to_dict") and callable(node_obj.to_dict):
        data = node_obj.to_dict()
    else:
        data = {
            "type": node_type,
            "name": node_name,
            "telemetry": {
                "temp": getattr(node_obj, "temp", None),
                "hum": getattr(node_obj, "hum", None),
                "co": getattr(node_obj, "co", None),
                "pm1": getattr(node_obj, "pm1", None),
                "pm25": getattr(node_obj, "pm25", None),
                "pm10": getattr(node_obj, "pm10", None),
                "rssi": getattr(node_obj, "rssi", None),
                "snr": getattr(node_obj, "snr", None),
            },
            "actuator": {
                "relay1": getattr(node_obj, "relay1", None),
                "relay2": getattr(node_obj, "relay2", None),
                "motor1_pwm": getattr(node_obj, "motor1_pwm", None),
                "motor2_pwm": getattr(node_obj, "motor2_pwm", None),
            },
            "meta": {
                "seq": getattr(node_obj, "seq", None),
                "update_flag": getattr(node_obj, "update_flag", None),
                "last_update": getattr(node_obj, "last_update", None),
                "warning": getattr(node_obj, "warning", None),
                "alive": getattr(node_obj, "alive", None),
            },
            "limits": {
                "temp": {
                    "min": getattr(node_obj, "limit_temp_min", None),
                    "max": getattr(node_obj, "limit_temp_max", None),
                },
                "hum": {
                    "min": getattr(node_obj, "limit_hum_min", None),
                    "max": getattr(node_obj, "limit_hum_max", None),
                },
                "co": {
                    "min": getattr(node_obj, "limit_co_min", None),
                    "max": getattr(node_obj, "limit_co_max", None),
                },
                "pm1": {
                    "min": getattr(node_obj, "limit_pm1_min", None),
                    "max": getattr(node_obj, "limit_pm1_max", None),
                },
                "pm25": {
                    "min": getattr(node_obj, "limit_pm25_min", None),
                    "max": getattr(node_obj, "limit_pm25_max", None),
                },
                "pm10": {
                    "min": getattr(node_obj, "limit_pm10_min", None),
                    "max": getattr(node_obj, "limit_pm10_max", None),
                },
                "rssi": {
                    "min": getattr(node_obj, "limit_rssi_min", None),
                    "max": getattr(node_obj, "limit_rssi_max", None),
                },
                "snr": {
                    "min": getattr(node_obj, "limit_snr_min", None),
                    "max": getattr(node_obj, "limit_snr_max", None),
                },
            },
        }
    data["gateway"] = gateway_name
    data["node"] = node_name
    data.setdefault("name", node_name)
    data.setdefault("type", node_type)
    return data

def _filter_node_section(data: Dict[str, Any], section: str) -> Dict[str, Any]:
    if section == "all":
        return data

    return {
        "gateway": data.get("gateway"),
        "node": data.get("node"),
        "type": data.get("type"),
        "name": data.get("name"),
        "ts": data.get("ts"),
        section: data.get(section),
    }


def _normalize_history_limit(limit: Any) -> tuple[int, Optional[Dict[str, Any]]]:
    try:
        normalized_limit = int(limit or DEFAULT_HISTORY_LIMIT)
    except (TypeError, ValueError):
        normalized_limit = DEFAULT_HISTORY_LIMIT

    if normalized_limit < 1:
        normalized_limit = DEFAULT_HISTORY_LIMIT

    if normalized_limit <= MAX_HISTORY_LIMIT:
        return normalized_limit, None

    error = {
        "status": "error",
        "message": (
            f"Limit quá lớn. "
            f"Mỗi lần chỉ được lấy tối đa {MAX_HISTORY_LIMIT} mẫu dữ liệu."
        ),
        "max_limit": MAX_HISTORY_LIMIT,
        "current_limit": normalized_limit,
    }

    return normalized_limit, error


def _normalize_node_type(type_: str) -> tuple[str, Optional[Dict[str, Any]]]:

    node_type = str(type_ or "real").strip().lower()

    if node_type == "sim":
        node_type = "simulation"

    if node_type in {"real", "simulation"}:
        return node_type, None

    return node_type, {
        "status": "error",
        "message": "type_ must be 'real' or 'simulation'",
    }

def _get_history_time_window(
    mode: str,
    minutes: Optional[float],
    date: Optional[str],
    start_ts: Optional[float],
    end_ts: Optional[float],
) -> tuple[Optional[float], Optional[float], Optional[Dict[str, Any]]]:
    """
    Convert history mode into start/end timestamps.
    - latest: không cần start_ts/end_ts.
    - recent: tính khoảng thời gian từ N phút gần đây.
    - date: tính timestamp theo ngày YYYY-MM-DD.
    - range: dùng start_ts/end_ts user truyền vào.
    """

    if mode == "latest":
        return None, None, None

    if mode == "recent":
        try:
            minutes_value = int(minutes or 10)
        except (TypeError, ValueError):
            minutes_value = 10

        if minutes_value < 1:
            minutes_value = 10

        if minutes_value > MAX_HISTORY_RECENT_MINUTES:
            return None, None, {
                "status": "error",
                "message": (
                    f"Khoảng recent quá lớn. "
                    f"Mỗi lần chỉ được hỏi tối đa {MAX_HISTORY_RECENT_MINUTES} phút gần đây."
                ),
                "max_minutes": MAX_HISTORY_RECENT_MINUTES,
                "current_minutes": minutes_value,
            }

        recent_start_ts, recent_end_ts = timestamp_recent(minutes_value)
        return recent_start_ts, recent_end_ts, None

    if mode == "date":
        if not date:
            return None, None, {
                "status": "error",
                "message": "date is required when mode='date'",
            }

        date_start_ts, date_end_ts = timestamp_from_date(date)
        return date_start_ts, date_end_ts, None

    if mode == "range":
        if start_ts is None or end_ts is None:
            return None, None, {
                "status": "error",
                "message": "start_ts and end_ts are required when mode='range'",
            }

        try:
            range_start_ts = float(start_ts)
            range_end_ts = float(end_ts)
        except (TypeError, ValueError):
            return None, None, {
                "status": "error",
                "message": "start_ts and end_ts must be numbers",
            }

        if range_end_ts <= range_start_ts:
            return None, None, {
                "status": "error",
                "message": "end_ts must be greater than start_ts",
            }

        if range_end_ts - range_start_ts > MAX_HISTORY_RANGE_SECONDS:
            return None, None, {
                "status": "error",
                "message": (
                    "Khoảng thời gian quá lớn. "
                    "Mỗi lần chỉ được hỏi tối đa 24 giờ dữ liệu."
                ),
                "max_range_seconds": MAX_HISTORY_RANGE_SECONDS,
                "current_range_seconds": range_end_ts - range_start_ts,
            }

        return range_start_ts, range_end_ts, None

    return None, None, {
        "status": "error",
        "message": f"Invalid mode '{mode}'",
    }


def _compact_history_row(row: Dict[str, Any]) -> Dict[str, Any]:
    data = row.get("data", {}) or {}
    telemetry = data.get("telemetry", {}) or {}
    actuator = data.get("actuator", {}) or {}
    meta = data.get("meta", {}) or {}
    air_quality = data.get("air_quality", {}) or {}
    ml_prediction = data.get("ml_prediction", {}) or {}

    return {
        "id": row.get("id"),
        "gateway": row.get("gateway"),
        "node": row.get("node"),
        "type": row.get("type"),
        "ts": row.get("ts"),
        "ts_iso": row.get("ts_iso"),
        "telemetry": telemetry,
        "actuator": actuator,
        "meta": {
            "warning": meta.get("warning"),
            "alive": meta.get("alive"),
        },
        "air_quality": {
            "aqi": air_quality.get("aqi"),
            "status": air_quality.get("status"),
            "comfort": air_quality.get("comfort"),
        },
        "ml_prediction": {
            "available": ml_prediction.get("available"),
            "status": ml_prediction.get("status"),
            "summary": ml_prediction.get("summary"),
            "model": ml_prediction.get("model"),
            "risk_level": ml_prediction.get("risk_level"),
            "anomaly": ml_prediction.get("anomaly"),
            "items": ml_prediction.get("items", []),
        },
    }


def _find_gateway(system: Any, gateway: str) -> Optional[Any]:
    for gateway_name, gateway_obj, _node_type in _iter_gateway_groups(system):
        if gateway_name == gateway:
            return gateway_obj

    return None

def _find_node(gateway_obj: Any, node: str) -> Optional[Any]:
    """
    Find one node object inside a gateway.

    - Dùng chung cho tool ghi actuator.
    - Nếu gateway.nodes là dict thì tìm theo key.
    - Nếu gateway.nodes là list thì tìm theo node.name.
    """

    for node_name, node_obj in _iter_nodes(gateway_obj):
        if node_name == node:
            return node_obj

    return None


def _normalize_actuator_value(actuator: str, value: Any) -> tuple[Any, Optional[Dict[str, Any]]]:
    spec = VALID_ACTUATORS.get(actuator)

    if spec is None:
        return None, {
            "status": "error",
            "message": f"Invalid actuator '{actuator}'",
        }

    if spec["type"] == "bool":
        if isinstance(value, bool):
            value_checked = value
        elif isinstance(value, (int, float)):
            value_checked = value != 0
        elif isinstance(value, str):
            value_checked = value.strip().lower() in {
                "1",
                "true",
                "on",
                "yes",
                "enable",
                "enabled",
            }
        else:
            value_checked = bool(value)

        return value_checked, None

    try:
        value_checked = int(value)
    except (TypeError, ValueError):
        return None, {
            "status": "error",
            "message": f"Invalid value for {actuator}",
        }

    min_v = spec["min"]
    max_v = spec["max"]

    if not (min_v <= value_checked <= max_v):
        return None, {
            "status": "error",
            "message": f"{actuator} must be in range {min_v}..{max_v}",
        }

    return value_checked, None


def _dispatch_actuator_command(
    gateway_obj: Any,
    node: str,
    actuator: str,
    value: Any,
) -> Dict[str, Any]:

    dispatch = {
        "dispatch": "local_only",
        "reason": "gateway command method not found",
    }

    command_methods = [
        ("write", (f"{node}/{actuator}", value)),
        ("write_node", (node, actuator, value)),
        ("send_cmd", (node, actuator, value)),
        ("publish_cmd", (node, actuator, value)),
        ("publish_node_cmd", (node, actuator, value)),
    ]

    for method_name, args in command_methods:
        method = getattr(gateway_obj, method_name, None)

        if not callable(method):
            continue

        try:
            method(*args)
            return {
                "dispatch": "gateway",
                "method": method_name,
            }

        except TypeError:
            continue

        except Exception as exc:
            return {
                "dispatch": "failed",
                "method": method_name,
                "error": str(exc),
            }

    return dispatch


# ============================================================
# TOOL 1: GET NODE SCHEMA

def get_node_schema() -> Dict[str, Any]:
    """
    Return a short description of the node structure.

    - Tool này không đọc node thật.
    - Chỉ dùng để LLM hiểu hệ thống có những nhóm dữ liệu nào.
    - Đây là tool read-only.
    """
    return {
        "status": "ok",
        "system": "node_air_quality_monitoring",
        "telemetry": [
            "temp",
            "hum",
            "co",
            "pm1",
            "pm25",
            "pm10",
            "rssi",
            "snr",
        ],
        "actuator": {
            "relay1": "0/1",
            "relay2": "0/1",
            "motor1_pwm": "0..100",
            "motor2_pwm": "0..100",
        },
        "meta": [
            "alive",
            "warning",
            "ts_unix",
        ],
        "limits": [
            "limit_temp_min",
            "limit_temp_max",
            "limit_hum_min",
            "limit_hum_max",
            "limit_co_min",
            "limit_co_max",
            "limit_pm1_min",
            "limit_pm1_max",
            "limit_pm25_min",
            "limit_pm25_max",
            "limit_pm10_min",
            "limit_pm10_max",
            "limit_rssi_min",
            "limit_rssi_max",
            "limit_snr_min",
            "limit_snr_max",
        ],
        "analysis": [
            "alerts",
            "air_quality",
            "ml_prediction",
        ],
        "rule": "Only write actuator or limit fields. Never write telemetry.",
    }

# TOOL 2: GET REALTIME NODE DATA

def get_realtime_nodes(
    system: Any,
    gateway: Optional[str] = None,
    node: Optional[str] = None,
    section: str = "all",
) -> Dict[str, Any]:
    """
    Read realtime data from one specific node.

    Flow tiếng Việt:
    1. Chuẩn hóa gateway/node.
    2. Kiểm tra bắt buộc phải có gateway + node.
    3. Chuẩn hóa section.
    4. Duyệt cả gateway thật và gateway mô phỏng.
    5. Tìm đúng gateway và node.
    6. Convert node object thành dict.
    7. Nếu user chỉ yêu cầu 1 section thì lọc gọn response.
    8. Nếu không tìm thấy thì trả lỗi rõ ràng.
    """

    gateway, node, error = _normalize_gateway_node(gateway, node)
    if error is not None:
        return error

    section = section or "all"
    if section not in VALID_NODE_SECTIONS:
        section = "all"

    result = []

    for gateway_name, gateway_obj, node_type in _iter_gateway_groups(system):
        if gateway_name != gateway:
            continue

        for node_name, node_obj in _iter_nodes(gateway_obj):
            if node_name != node:
                continue

            data = _node_to_dict(
                node_obj=node_obj,
                gateway_name=gateway_name,
                node_name=node_name,
                node_type=node_type,
            )

            data = _filter_node_section(data, section)
            result.append(data)

    if not result:
        return {
            "status": "error",
            "message": f"Node '{node}' not found in gateway '{gateway}'",
        }

    return {
        "status": "ok",
        "count": len(result),
        "nodes": result,
    }


# TOOL 3: ANALYZE NODE HISTORY

def analyze_node_history(
    gateway: Optional[str] = None,
    node: Optional[str] = None,
    type_: str = "real",
    mode: str = "latest",
    minutes: Optional[float] = None,
    date: Optional[str] = None,
    start_ts: Optional[float] = None,
    end_ts: Optional[float] = None,
    limit: int = DEFAULT_HISTORY_LIMIT,
) -> Dict[str, Any]:
    """
    Read database history from one specific node.

    Flow tiếng Việt:
    1. Chuẩn hóa gateway/node.
    2. Kiểm tra bắt buộc phải có gateway + node.
    3. Chuẩn hóa mode.
    4. Chuẩn hóa limit và chặn limit quá lớn.
    5. Chuẩn hóa type_: real/simulation.
    6. Nếu mode=count thì chỉ đếm log.
    7. Nếu mode cần thời gian thì tính start_ts/end_ts.
    8. Query database.
    9. Rút gọn từng dòng log.
    10. Sort tăng dần theo timestamp.
    11. Nếu mode=latest thì trả 1 dòng cuối cùng.
    """

    gateway, node, error = _normalize_gateway_node(gateway, node)
    if error is not None:
        return error

    mode = str(mode or "latest").strip().lower()

    limit, error = _normalize_history_limit(limit)
    if error is not None:
        return error

    type_, error = _normalize_node_type(type_)
    if error is not None:
        return error

    if mode == "count":
        return {
            "status": "ok",
            "gateway": gateway,
            "node": node,
            "data": count_node_logs(
                gateway=gateway,
                node=node,
                type_=type_,
            ),
        }

    start_ts, end_ts, error = _get_history_time_window(
        mode=mode,
        minutes=minutes,
        date=date,
        start_ts=start_ts,
        end_ts=end_ts,
    )
    if error is not None:
        return error

    rows = query_node_logs(
        gateway=gateway,
        node=node,
        type_=type_,
        start_ts=start_ts,
        end_ts=end_ts,
        limit=limit,
    )

    compact_rows = [_compact_history_row(row) for row in rows]

    # - Sort tăng dần để dòng mới nhất luôn nằm cuối list.
    # - Nhờ vậy mode=latest chỉ cần lấy compact_rows[-1].
    compact_rows.sort(key=lambda item: item.get("ts") or 0)

    if mode == "latest":
        latest = compact_rows[-1] if compact_rows else None

        return {
            "status": "ok",
            "samples": 1 if latest else 0,
            "data": latest,
        }

    return {
        "status": "ok",
        "samples": len(compact_rows),
        "data": compact_rows,
    }


# TOOL 4: WRITE NODE ACTUATOR

def write_node_actuator(
    system: Any,
    gateway: str,
    node: str,
    actuator: str,
    value: Any,
) -> Dict[str, Any]:
    """
    Write actuator value to one node.

    Flow tiếng Việt:
    1. Chuẩn hóa gateway/node/actuator.
    2. Kiểm tra actuator có được phép ghi không.
    3. Chuẩn hóa value và kiểm tra range.
    4. Tìm gateway trong system.
    5. Tìm node trong gateway.
    6. Cập nhật local object để UI thấy trạng thái mới ngay.
    7. Thử gửi command ra gateway nếu gateway có method phù hợp.
    8. Trả kết quả gồm status, gateway, node, actuator, value và dispatch.
    """

    gateway = str(gateway).strip()
    node = str(node).strip()
    actuator = str(actuator).strip()

    value_checked, error = _normalize_actuator_value(actuator, value)
    if error is not None:
        return error

    gateway_obj = _find_gateway(system, gateway)
    if gateway_obj is None:
        return {
            "status": "error",
            "message": f"Gateway '{gateway}' not found",
        }

    node_obj = _find_node(gateway_obj, node)
    if node_obj is None:
        return {
            "status": "error",
            "message": f"Node '{node}' not found in gateway '{gateway}'",
        }
    # - Cập nhật local object trước để UI realtime thấy thay đổi ngay.
    # - Sau đó mới thử gửi command ra gateway thật.
    setattr(node_obj, actuator, value_checked)

    dispatch = _dispatch_actuator_command(
        gateway_obj=gateway_obj,
        node=node,
        actuator=actuator,
        value=value_checked,
    )

    return {
        "status": "ok",
        "gateway": gateway,
        "node": node,
        "actuator": actuator,
        "value": value_checked,
        "dispatch": dispatch,
    }

def write_sim_node(
    system,
    gateway,
    node,
    tag,
    value,
):
    gw = _find_gateway(system, gateway)

    if gw is None:
        return {
            "status": "error",
            "message": f"Gateway '{gateway}' not found"
        }

    node_obj = _find_node(gw, node)

    if node_obj is None:
        return {
            "status": "error",
            "message": f"Node '{node}' not found"
        }

    try:
        node_obj.write(tag, value)

        return {
            "status": "ok",
            "gateway": gateway,
            "node": node,
            "tag": tag,
            "value": value
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

def create_write_schedule_tool(
    gateway,
    node,
    type_,
    tag,
    value,
    run_at,
    daily=False,
):
    if type_ == "simulation":
        type_ = "sim"
    schedule = create_schedule(
        type_=type_,
        gateway=gateway,
        node=node,
        tag=tag,
        value=value,
        run_at_ts=datetime.fromisoformat(run_at).timestamp(),
        run_at_iso=run_at,
        daily=daily,
        enabled=True,
    )
    print("SCHEDULE RESULT =", schedule)

    if schedule is None:
        return {
            "status": "error",
            "message": "Failed to create schedule"
        }

    return {
        "status": "ok",
        "schedule": schedule,
    }
# ============================================================
# MAIN DISPATCHER
# ============================================================

def execute_tool(
    system: Any,
    tool_name: str,
    arguments: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Execute one LLM tool by name.

    Flow tiếng Việt:
    1. Nhận tool_name từ LLM.
    2. Nhận arguments do LLM truyền vào.
    3. So sánh tool_name với danh sách tool hỗ trợ.
    4. Gọi đúng function tương ứng.
    5. Nếu tool không tồn tại thì trả lỗi Unknown tool.

    Lưu ý:
    - Dispatcher không xử lý logic chi tiết.
    - Logic chi tiết nằm ở từng tool phía trên.
    """

    arguments = arguments or {}

    if tool_name == "get_node_schema":
        return get_node_schema()

    if tool_name == "get_realtime_nodes":
        return get_realtime_nodes(
            system=system,
            gateway=arguments.get("gateway"),
            node=arguments.get("node"),
            section=arguments.get("section", "all"),
        )

    if tool_name == "analyze_node_history":
        return analyze_node_history(
            gateway=arguments.get("gateway"),
            node=arguments.get("node"),
            type_=arguments.get("type_", "real"),
            mode=arguments.get("mode", "latest"),
            minutes=arguments.get("minutes"),
            date=arguments.get("date"),
            start_ts=arguments.get("start_ts"),
            end_ts=arguments.get("end_ts"),
            limit=arguments.get("limit", DEFAULT_HISTORY_LIMIT),
        )

    if tool_name == "write_node_actuator":
        return write_node_actuator(
            system=system,
            gateway=arguments["gateway"],
            node=arguments["node"],
            actuator=arguments["actuator"],
            value=arguments["value"],
        )

    if tool_name == "write_sim_node":
        return write_sim_node(
            system=system,
            gateway=arguments["gateway"],
            node=arguments["node"],
            tag=arguments["tag"],
            value=arguments["value"],
        )

    if tool_name == "create_write_schedule":
        print("CREATE SCHEDULE ARGS =", arguments)
        return create_write_schedule_tool(
            gateway=arguments["gateway"],
            node=arguments["node"],
            type_=arguments["type_"],
            tag=arguments["tag"],
            value=arguments["value"],
            run_at=arguments["run_at"],
            daily=arguments.get("daily", False),
        )

    return {
        "status": "error",
        "message": f"Unknown tool: {tool_name}",
    }
