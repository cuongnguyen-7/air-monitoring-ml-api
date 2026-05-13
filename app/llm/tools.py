# app/llm/tools.py
from __future__ import annotations

from typing import Any, Dict, Optional

from app.scada.node_db import (
    query_node_logs,
    timestamp_recent,
    timestamp_from_date,
    count_node_logs,
)


# ============================================================
# CẤU HÌNH TOOL định nghĩa các tool cho LLM.
#
# Mục tiêu:
# - Đọc trạng thái realtime của node.
# - Đọc lịch sử node từ database.
# - Ghi actuator hợp lệ.
# - Cài ngưỡng cảnh báo cho node.
#
# Quy ước:
# - telemetry: dữ liệu cảm biến, chỉ đọc, không ghi.
# - actuator: dữ liệu điều khiển, được phép ghi.
# - limits: ngưỡng cảnh báo, được phép cập nhật.
# ============================================================

# ============================================================
# GIỚI HẠN CHỐNG TỐN TOKEN
# ============================================================
# Không cho phép hỏi tất cả node cùng lúc vì hệ thống có thể có vài trăm node.
# Muốn đọc realtime hoặc lịch sử thì bắt buộc phải chỉ rõ 1 gateway và 1 node.
REQUIRE_ONE_NODE_MESSAGE = (
    "Bạn chỉ được hỏi cụ thể một node. "
    "Vui lòng nhập rõ gateway và node, ví dụ: gateway_01 node_01."
)

# Lịch sử mặc định trả tối đa 20 mẫu.
DEFAULT_HISTORY_LIMIT = 20

# Không cho phép user lấy quá 50 mẫu trong một lần hỏi.
MAX_HISTORY_LIMIT = 50

# Không cho hỏi recent quá 120 phút để tránh query lớn.
MAX_HISTORY_RECENT_MINUTES = 120

# Không cho query range quá 24 giờ trong một lần.
MAX_HISTORY_RANGE_SECONDS = 24 * 60 * 60


# Các actuator được phép điều khiển.
VALID_ACTUATORS = {
    "relay1": {"type": "int", "min": 0, "max": 1},
    "relay2": {"type": "int", "min": 0, "max": 1},
    "motor1_pwm": {"type": "int", "min": 0, "max": 1000},
    "motor2_pwm": {"type": "int", "min": 0, "max": 1000},
    "mode": {"type": "int", "min": 0, "max": 1},
}


# Các cảm biến được phép cài ngưỡng.
VALID_LIMIT_SENSORS = {
    "temp",
    "hum",
    "co",
    "pm1",
    "pm25",
    "pm10",
    "rssi",
    "snr",
}


# Các nhóm dữ liệu có thể lấy khi đọc realtime node.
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


# ============================================================
# SCHEMA CHO LLM FUNCTION CALLING
# ============================================================

tools = [
    {
        "type": "function",
        "name": "get_node_schema",
        "description": (
            "Trả về mô tả ngắn gọn cấu trúc node. "
            "Dùng khi cần biết node có telemetry, actuator, limits, alerts, AQI, ML prediction. "
            "Tool này chỉ đọc."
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
            "Lấy trạng thái realtime của một node cụ thể. "
            "Bắt buộc phải có gateway và node. "
            "Không được dùng tool này để lấy tất cả node cùng lúc vì dữ liệu rất lớn. "
            "Tool này chỉ đọc."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "gateway": {
                    "type": "string",
                    "description": "Tên gateway bắt buộc.",
                },
                "node": {
                    "type": "string",
                    "description": "Tên node bắt buộc.",
                },
                "section": {
                    "type": "string",
                    "enum": list(VALID_NODE_SECTIONS),
                    "description": (
                        "Nhóm dữ liệu cần lấy. "
                        "all = toàn bộ; telemetry = cảm biến; actuator = relay/motor/mode; "
                        "meta = trạng thái phụ; limits = ngưỡng; alerts = cảnh báo; "
                        "air_quality = AQI/fuzzy; ml_prediction = dự đoán ML."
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
            "Đọc lịch sử database của một node cụ thể. "
            "Bắt buộc phải có gateway và node. "
            "Không được lấy lịch sử của tất cả node cùng lúc. "
            f"limit mặc định là {DEFAULT_HISTORY_LIMIT}, tối đa là {MAX_HISTORY_LIMIT}. "
            "Tool này chỉ đọc."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "gateway": {
                    "type": "string",
                    "description": "Tên gateway bắt buộc.",
                },
                "node": {
                    "type": "string",
                    "description": "Tên node bắt buộc.",
                },
                "type_": {
                    "type": "string",
                    "enum": ["real", "simulation"],
                    "description": "Loại node. Mặc định real.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["latest", "recent", "date", "range", "count"],
                    "description": (
                        "latest = mẫu mới nhất; recent = dữ liệu vài phút gần đây; "
                        "date = dữ liệu theo ngày YYYY-MM-DD; "
                        "range = dữ liệu theo start_ts/end_ts; "
                        "count = đếm số log của node cụ thể."
                    ),
                },
                "minutes": {
                    "type": "number",
                    "description": f"Số phút gần đây khi mode=recent. Tối đa {MAX_HISTORY_RECENT_MINUTES} phút.",
                },
                "date": {
                    "type": "string",
                    "description": "Ngày dạng YYYY-MM-DD khi mode=date.",
                },
                "start_ts": {
                    "type": "number",
                    "description": "Timestamp bắt đầu khi mode=range.",
                },
                "end_ts": {
                    "type": "number",
                    "description": "Timestamp kết thúc khi mode=range.",
                },
                "limit": {
                    "type": "integer",
                    "description": f"Số dòng tối đa trả về. Mặc định {DEFAULT_HISTORY_LIMIT}, tối đa {MAX_HISTORY_LIMIT}.",
                },
            },
            "required": ["gateway", "node", "mode"],
        },
    },
    {
        "type": "function",
        "name": "write_node_actuator",
        "description": (
            "Điều khiển actuator của node. "
            "Chỉ dùng khi người dùng yêu cầu bật/tắt relay, power hoặc đổi PWM motor. "
            "Không dùng tool này để sửa telemetry."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "gateway": {
                    "type": "string",
                    "description": "Gateway chứa node.",
                },
                "node": {
                    "type": "string",
                    "description": "Node cần điều khiển.",
                },
                "actuator": {
                    "type": "string",
                    "enum": list(VALID_ACTUATORS.keys()),
                    "description": "Actuator cần ghi.",
                },
                "value": {
                    "description": "Giá trị cần ghi.",
                },
            },
            "required": ["gateway", "node", "actuator", "value"],
        },
    },
    {
        "type": "function",
        "name": "set_node_limit",
        "description": (
            "Cài ngưỡng cảnh báo cho node. "
            "Dùng khi người dùng yêu cầu đổi min/max của temp, hum, co, pm1, pm25, pm10, rssi, snr."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "gateway": {
                    "type": "string",
                    "description": "Gateway chứa node.",
                },
                "node": {
                    "type": "string",
                    "description": "Node cần cài ngưỡng.",
                },
                "sensor": {
                    "type": "string",
                    "enum": list(VALID_LIMIT_SENSORS),
                    "description": "Cảm biến cần cài ngưỡng.",
                },
                "min_value": {
                    "type": "number",
                    "description": "Giá trị nhỏ nhất.",
                },
                "max_value": {
                    "type": "number",
                    "description": "Giá trị lớn nhất.",
                },
            },
            "required": ["gateway", "node", "sensor", "min_value", "max_value"],
        },
    },
]


# ============================================================
# TOOL 1: TRẢ VỀ SCHEMA NODE
# ============================================================

def get_node_schema() -> Dict[str, Any]:
    """
    Trả về mô tả ngắn gọn cấu trúc node.
    Hàm này không đọc gateway/node thật.
    Chỉ dùng để LLM hiểu hệ thống có những nhóm dữ liệu nào.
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
            "motor1_pwm": "0..1000",
            "motor2_pwm": "0..1000",
            "power": "true/false",
        },
        "meta": [
            "alive",
            "warning",
            "seq",
            "update_flag",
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


# ============================================================
# TOOL 2: LẤY REALTIME NODE
# ============================================================

def get_realtime_nodes(
    system: Any,
    gateway: Optional[str] = None,
    node: Optional[str] = None,
    section: str = "all",
) -> Dict[str, Any]:
    """
    Lấy dữ liệu realtime của node.

    Tham số:
    - system: object chính đang chứa gateways và gateways_sim.
    - gateway: tên gateway cần lọc, có thể bỏ trống.
    - node: tên node cần lọc, có thể bỏ trống.
    - section: nhóm dữ liệu cần lấy.

    Cách lấy dữ liệu:
    - system.gateways: nhóm node real.
    - system.gateways_sim: nhóm node simulation.
    - mỗi gateway có gw.nodes.
    - gw.nodes có thể là dict hoặc list.

    Hàm này tự gộp toàn bộ logic duyệt gateway/node,
    không dùng hàm phụ bên ngoài.
    """
    # Bắt buộc chỉ định 1 gateway và 1 node.
    # Không cho phép lấy tất cả node vì có thể có vài trăm node, rất tốn token.
    gateway = str(gateway or "").strip()
    node = str(node or "").strip()

    if not gateway or not node:
        return {
            "status": "error",
            "message": REQUIRE_ONE_NODE_MESSAGE,
            "required": ["gateway", "node"],
            "example": {
                "gateway": "gateway_01",
                "node": "node_01",
            },
        }

    # Chuẩn hóa section.
    section = section or "all"
    if section not in VALID_NODE_SECTIONS:
        section = "all"

    result = []

    # Gom 2 nhóm gateway:
    # - real
    # - simulation
    gateway_groups = [
        (getattr(system, "gateways", None), "real"),
        (getattr(system, "gateways_sim", None), "simulation"),
    ]

    # Duyệt từng nhóm gateway.
    for gateways, node_type in gateway_groups:
        if gateways is None:
            continue

        # gateways có thể là dict hoặc list.
        if isinstance(gateways, dict):
            gateway_items = gateways.items()
        else:
            gateway_items = []

            for gw in gateways:
                gw_name = getattr(gw, "name", "")
                gateway_items.append((gw_name, gw))

        # Duyệt từng gateway.
        for gw_name, gw_obj in gateway_items:
            # Nếu object gateway có .name thì ưu tiên .name.
            # Nếu không có .name thì dùng key trong dict.
            real_gw_name = getattr(gw_obj, "name", None) or gw_name

            # Nếu người dùng lọc gateway thì bỏ qua gateway không khớp.
            if gateway and real_gw_name != gateway:
                continue

            nodes = getattr(gw_obj, "nodes", None)
            if nodes is None:
                continue

            # nodes có thể là dict hoặc list.
            if isinstance(nodes, dict):
                node_items = nodes.items()
            else:
                node_items = []

                for node_obj in nodes:
                    node_name = getattr(node_obj, "name", "")
                    node_items.append((node_name, node_obj))

            # Duyệt từng node.
            for node_name, node_obj in node_items:
                # Nếu object node có .name thì ưu tiên .name.
                # Nếu không có .name thì dùng key trong dict.
                real_node_name = getattr(node_obj, "name", None) or node_name

                # Nếu người dùng lọc node thì bỏ qua node không khớp.
                if node and real_node_name != node:
                    continue

                # Ưu tiên dùng to_dict nếu class Node đã có sẵn.
                if hasattr(node_obj, "to_dict") and callable(node_obj.to_dict):
                    data = node_obj.to_dict()
                else:
                    # Fallback khi node chưa có to_dict.
                    data = {
                        "type": node_type,
                        "name": real_node_name,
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
                            "power": getattr(node_obj, "power", None),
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

                # Bổ sung thông tin định danh.
                # Dù to_dict có thiếu gateway/node/type thì response vẫn đủ.
                data["gateway"] = real_gw_name
                data["node"] = real_node_name
                data.setdefault("name", real_node_name)
                data.setdefault("type", node_type)

                # Nếu chỉ lấy một section thì trả gọn.
                # Vẫn giữ gateway/node/type/name/ts để UI biết dữ liệu thuộc node nào.
                if section != "all":
                    data = {
                        "gateway": data.get("gateway"),
                        "node": data.get("node"),
                        "type": data.get("type"),
                        "name": data.get("name"),
                        "ts": data.get("ts"),
                        section: data.get(section),
                    }

                result.append(data)

    # Nếu có lọc gateway/node mà không tìm thấy thì trả lỗi rõ ràng.
    if gateway and node and not result:
        return {
            "status": "error",
            "message": f"Node '{node}' not found in gateway '{gateway}'",
        }

    if gateway and not result:
        return {
            "status": "error",
            "message": f"Gateway '{gateway}' not found or has no nodes",
        }

    return {
        "status": "ok",
        "count": len(result),
        "nodes": result,
    }


# ============================================================
# TOOL 3: ĐỌC LỊCH SỬ NODE
# ============================================================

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
    Đọc lịch sử database của một node cụ thể.

    Bắt buộc:
    - gateway
    - node

    Giới hạn:
    - limit mặc định DEFAULT_HISTORY_LIMIT.
    - limit tối đa MAX_HISTORY_LIMIT.
    - recent tối đa MAX_HISTORY_RECENT_MINUTES phút.
    - range tối đa MAX_HISTORY_RANGE_SECONDS giây.
    """

    # Bắt buộc chỉ định 1 gateway và 1 node.
    # Không cho phép đọc lịch sử tất cả node cùng lúc.
    gateway = str(gateway or "").strip()
    node = str(node or "").strip()

    if not gateway or not node:
        return {
            "status": "error",
            "message": REQUIRE_ONE_NODE_MESSAGE,
            "required": ["gateway", "node"],
            "example": {
                "gateway": "gateway_01",
                "node": "node_01",
            },
        }

    # Chuẩn hóa mode.
    mode = str(mode or "latest").strip().lower()

    # Chuẩn hóa limit.
    # Nếu user không truyền limit thì dùng DEFAULT_HISTORY_LIMIT.
    try:
        limit = int(limit or DEFAULT_HISTORY_LIMIT)
    except (TypeError, ValueError):
        limit = DEFAULT_HISTORY_LIMIT

    if limit < 1:
        limit = DEFAULT_HISTORY_LIMIT

    # Nếu limit quá lớn thì không tự cắt âm thầm.
    # Trả lỗi để user biết phải hỏi ít dữ liệu hơn.
    if limit > MAX_HISTORY_LIMIT:
        return {
            "status": "error",
            "message": (
                f"Limit quá lớn. "
                f"Mỗi lần chỉ được lấy tối đa {MAX_HISTORY_LIMIT} mẫu dữ liệu."
            ),
            "max_limit": MAX_HISTORY_LIMIT,
            "current_limit": limit,
        }

    # Chuẩn hóa type.
    type_ = str(type_ or "real").strip().lower()
    if type_ == "sim":
        type_ = "simulation"

    if type_ not in {"real", "simulation"}:
        return {
            "status": "error",
            "message": "type_ must be 'real' or 'simulation'",
        }

    # mode=count chỉ đếm log của node cụ thể.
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

    # Tính khoảng thời gian cần query.
    if mode == "recent":
        try:
            minutes_value = int(minutes or 10)
        except (TypeError, ValueError):
            minutes_value = 10

        if minutes_value < 1:
            minutes_value = 10

        if minutes_value > MAX_HISTORY_RECENT_MINUTES:
            return {
                "status": "error",
                "message": (
                    f"Khoảng recent quá lớn. "
                    f"Mỗi lần chỉ được hỏi tối đa {MAX_HISTORY_RECENT_MINUTES} phút gần đây."
                ),
                "max_minutes": MAX_HISTORY_RECENT_MINUTES,
                "current_minutes": minutes_value,
            }

        start_ts, end_ts = timestamp_recent(minutes_value)

    elif mode == "date":
        if not date:
            return {
                "status": "error",
                "message": "date is required when mode='date'",
            }

        start_ts, end_ts = timestamp_from_date(date)

    elif mode == "range":
        if start_ts is None or end_ts is None:
            return {
                "status": "error",
                "message": "start_ts and end_ts are required when mode='range'",
            }

        try:
            start_ts = float(start_ts)
            end_ts = float(end_ts)
        except (TypeError, ValueError):
            return {
                "status": "error",
                "message": "start_ts and end_ts must be numbers",
            }

        if end_ts <= start_ts:
            return {
                "status": "error",
                "message": "end_ts must be greater than start_ts",
            }

        if end_ts - start_ts > MAX_HISTORY_RANGE_SECONDS:
            return {
                "status": "error",
                "message": (
                    "Khoảng thời gian quá lớn. "
                    "Mỗi lần chỉ được hỏi tối đa 24 giờ dữ liệu."
                ),
                "max_range_seconds": MAX_HISTORY_RANGE_SECONDS,
                "current_range_seconds": end_ts - start_ts,
            }

    elif mode == "latest":
        start_ts = None
        end_ts = None

    else:
        return {
            "status": "error",
            "message": f"Invalid mode '{mode}'",
        }

    # Query database.
    rows = query_node_logs(
        gateway=gateway,
        node=node,
        type_=type_,
        start_ts=start_ts,
        end_ts=end_ts,
        limit=limit,
    )

    compact_rows = []

    # Rút gọn từng dòng log.
    for row in rows:
        data = row.get("data", {}) or {}

        telemetry = data.get("telemetry", {}) or {}
        actuator = data.get("actuator", {}) or {}
        meta = data.get("meta", {}) or {}
        air_quality = data.get("air_quality", {}) or {}
        ml_prediction = data.get("ml_prediction", {}) or {}

        compact_rows.append(
            {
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
                    "seq": meta.get("seq"),
                    "update_flag": meta.get("update_flag"),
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
        )

    # Sort tăng dần theo timestamp để latest luôn là dòng cuối.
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


# ============================================================
# TOOL 4: GHI ACTUATOR
# ============================================================

def write_node_actuator(
    system: Any,
    gateway: str,
    node: str,
    actuator: str,
    value: Any,
) -> Dict[str, Any]:
    """
    Ghi actuator cho node.

    Chỉ cho phép ghi:
    - relay1
    - relay2
    - motor1_pwm
    - motor2_pwm
    - power

    Không cho ghi telemetry.
    """

    gateway = str(gateway).strip()
    node = str(node).strip()
    actuator = str(actuator).strip()

    # Kiểm tra actuator có hợp lệ không.
    spec = VALID_ACTUATORS.get(actuator)
    if spec is None:
        return {
            "status": "error",
            "message": f"Invalid actuator '{actuator}'",
        }

    # Chuẩn hóa value.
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

    else:
        try:
            value_checked = int(value)
        except (TypeError, ValueError):
            return {
                "status": "error",
                "message": f"Invalid value for {actuator}",
            }

        min_v = spec["min"]
        max_v = spec["max"]

        if not (min_v <= value_checked <= max_v):
            return {
                "status": "error",
                "message": f"{actuator} must be in range {min_v}..{max_v}",
            }

    # Tìm gateway.
    gateway_obj = None

    gateway_groups = [
        getattr(system, "gateways", None),
        getattr(system, "gateways_sim", None),
    ]

    for gateways in gateway_groups:
        if gateways is None:
            continue

        if isinstance(gateways, dict):
            gateway_items = gateways.items()
        else:
            gateway_items = []

            for gw in gateways:
                gw_name = getattr(gw, "name", "")
                gateway_items.append((gw_name, gw))

        for gw_name, gw_obj in gateway_items:
            real_gw_name = getattr(gw_obj, "name", None) or gw_name

            if real_gw_name == gateway:
                gateway_obj = gw_obj
                break

        if gateway_obj is not None:
            break

    if gateway_obj is None:
        return {
            "status": "error",
            "message": f"Gateway '{gateway}' not found",
        }

    # Tìm node trong gateway.
    node_obj = None
    nodes = getattr(gateway_obj, "nodes", None)

    if nodes is None:
        return {
            "status": "error",
            "message": f"Gateway '{gateway}' has no nodes",
        }

    if isinstance(nodes, dict):
        node_obj = nodes.get(node)
    else:
        for item in nodes:
            item_name = getattr(item, "name", "")
            if item_name == node:
                node_obj = item
                break

    if node_obj is None:
        return {
            "status": "error",
            "message": f"Node '{node}' not found in gateway '{gateway}'",
        }

    # Cập nhật local object để UI thấy trạng thái mới ngay.
    setattr(node_obj, actuator, value_checked)

    # Gửi command ra gateway nếu gateway có method tương ứng.
    # Không bắt buộc gateway phải có đủ method.
    dispatch = {
        "dispatch": "local_only",
        "reason": "gateway command method not found",
    }

    command_methods = [
        ("write", (f"{node}/{actuator}", value_checked)),
        ("write_node", (node, actuator, value_checked)),
        ("send_cmd", (node, actuator, value_checked)),
        ("publish_cmd", (node, actuator, value_checked)),
        ("publish_node_cmd", (node, actuator, value_checked)),
    ]

    for method_name, args in command_methods:
        method = getattr(gateway_obj, method_name, None)

        if not callable(method):
            continue

        try:
            method(*args)
            dispatch = {
                "dispatch": "gateway",
                "method": method_name,
            }
            break

        except TypeError:
            # Sai chữ ký hàm thì thử method kế tiếp.
            continue

        except Exception as exc:
            # Có method nhưng gửi lỗi thì báo lỗi rõ.
            dispatch = {
                "dispatch": "failed",
                "method": method_name,
                "error": str(exc),
            }
            break

    return {
        "status": "ok",
        "gateway": gateway,
        "node": node,
        "actuator": actuator,
        "value": value_checked,
        "dispatch": dispatch,
    }


# ============================================================
# TOOL 5: CÀI NGƯỠNG NODE
# ============================================================

def set_node_limit(
    system: Any,
    gateway: str,
    node: str,
    sensor: str,
    min_value: float,
    max_value: float,
) -> Dict[str, Any]:
    """
    Cập nhật ngưỡng cảnh báo cho node.

    Ví dụ sensor=temp thì cập nhật:
    - limit_temp_min
    - limit_temp_max

    Sau khi cập nhật, nếu node có check_warning()
    thì gọi lại để tính cảnh báo mới.
    """

    gateway = str(gateway).strip()
    node = str(node).strip()
    sensor = str(sensor).strip().lower()

    # Kiểm tra sensor hợp lệ.
    if sensor not in VALID_LIMIT_SENSORS:
        return {
            "status": "error",
            "message": f"Invalid limit sensor '{sensor}'",
        }

    # Chuẩn hóa min/max.
    try:
        min_v = float(min_value)
        max_v = float(max_value)
    except (TypeError, ValueError):
        return {
            "status": "error",
            "message": "min_value and max_value must be numbers",
        }

    if min_v >= max_v:
        return {
            "status": "error",
            "message": "min_value must be smaller than max_value",
        }

    # Tìm gateway.
    gateway_obj = None

    gateway_groups = [
        getattr(system, "gateways", None),
        getattr(system, "gateways_sim", None),
    ]

    for gateways in gateway_groups:
        if gateways is None:
            continue

        if isinstance(gateways, dict):
            gateway_items = gateways.items()
        else:
            gateway_items = []

            for gw in gateways:
                gw_name = getattr(gw, "name", "")
                gateway_items.append((gw_name, gw))

        for gw_name, gw_obj in gateway_items:
            real_gw_name = getattr(gw_obj, "name", None) or gw_name

            if real_gw_name == gateway:
                gateway_obj = gw_obj
                break

        if gateway_obj is not None:
            break

    if gateway_obj is None:
        return {
            "status": "error",
            "message": f"Gateway '{gateway}' not found",
        }

    # Tìm node trong gateway.
    node_obj = None
    nodes = getattr(gateway_obj, "nodes", None)

    if nodes is None:
        return {
            "status": "error",
            "message": f"Gateway '{gateway}' has no nodes",
        }

    if isinstance(nodes, dict):
        node_obj = nodes.get(node)
    else:
        for item in nodes:
            item_name = getattr(item, "name", "")
            if item_name == node:
                node_obj = item
                break

    if node_obj is None:
        return {
            "status": "error",
            "message": f"Node '{node}' not found in gateway '{gateway}'",
        }

    # Tạo tên field limit cần set.
    min_attr = f"limit_{sensor}_min"
    max_attr = f"limit_{sensor}_max"

    # Cập nhật limit vào object node.
    setattr(node_obj, min_attr, min_v)
    setattr(node_obj, max_attr, max_v)

    # Tính lại warning nếu node có method check_warning.
    if hasattr(node_obj, "check_warning") and callable(node_obj.check_warning):
        node_obj.check_warning()

    # Gửi command ra gateway nếu gateway có method tương ứng.
    dispatch = {
        "dispatch": "local_only",
        "reason": "gateway command method not found",
    }

    command_name = f"limit_{sensor}"
    command_value = [min_v, max_v]

    command_methods = [
        ("write", (f"{node}/{command_name}", command_value)),
        ("write_node", (node, command_name, command_value)),
        ("send_cmd", (node, command_name, command_value)),
        ("publish_cmd", (node, command_name, command_value)),
        ("publish_node_cmd", (node, command_name, command_value)),
    ]

    for method_name, args in command_methods:
        method = getattr(gateway_obj, method_name, None)

        if not callable(method):
            continue

        try:
            method(*args)
            dispatch = {
                "dispatch": "gateway",
                "method": method_name,
            }
            break

        except TypeError:
            continue

        except Exception as exc:
            dispatch = {
                "dispatch": "failed",
                "method": method_name,
                "error": str(exc),
            }
            break

    return {
        "status": "ok",
        "gateway": gateway,
        "node": node,
        "sensor": sensor,
        "min_value": min_v,
        "max_value": max_v,
        "warning": getattr(node_obj, "warning", None),
        "dispatch": dispatch,
    }


# ============================================================
# DISPATCHER CHÍNH
# ============================================================

def execute_tool(
    system: Any,
    tool_name: str,
    arguments: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Hàm trung tâm để gọi tool theo tên.

    Tham số:
    - system: object chính đang chứa gateways/gateways_sim.
    - tool_name: tên tool LLM muốn gọi.
    - arguments: tham số LLM truyền vào.

    Hàm này không xử lý logic chi tiết.
    Nó chỉ chuyển tiếp sang đúng hàm chính phía trên.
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
            limit=arguments.get("limit", 100),
        )

    if tool_name == "write_node_actuator":
        return write_node_actuator(
            system=system,
            gateway=arguments["gateway"],
            node=arguments["node"],
            actuator=arguments["actuator"],
            value=arguments["value"],
        )

    if tool_name == "set_node_limit":
        return set_node_limit(
            system=system,
            gateway=arguments["gateway"],
            node=arguments["node"],
            sensor=arguments["sensor"],
            min_value=arguments["min_value"],
            max_value=arguments["max_value"],
        )

    return {
        "status": "error",
        "message": f"Unknown tool: {tool_name}",
    }