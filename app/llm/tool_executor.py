# app/llm/agent.py
# Hoặc thay vào file hiện tại đang chứa run_with_tools()

from __future__ import annotations

import json
from typing import Any, Optional

from openai import OpenAI

from app.llm.tools import tools, execute_tool


# ============================================================
# OUTPUT RULES
# ============================================================

MARKDOWN_RULES = """
Bạn là trợ lý kỹ thuật.
Chỉ trả lời bằng Markdown hợp lệ.
Ưu tiên trả lời ngắn, đúng trọng tâm, dễ đọc.
Không dùng HTML.
Không nói quá dài nếu người dùng không yêu cầu.
"""

HTML_RULES = """
Bạn là trợ lý kỹ thuật cho giao diện web.
Chỉ trả lời bằng HTML inner content hợp lệ để nhúng vào Blazor/Razor.
Không dùng Markdown.
Không bọc bằng ```html.
Không có văn bản thuần nằm ngoài thẻ HTML.
Không dùng <html>, <head>, <body>.
Không dùng <h1>, <h2>, <h3>.
Tiêu đề trong câu trả lời chỉ dùng <p><strong>...</strong></p>.

Được dùng các thẻ:
<div>, <section>, <article>, <p>, <span>, <strong>, <em>,
<ul>, <ol>, <li>,
<table>, <thead>, <tbody>, <tr>, <th>, <td>,
<pre>, <code>, <canvas>, <script>.

Quy định hiển thị:
- Trả lời ngắn, rõ, ưu tiên dữ liệu quan trọng trước.
- Font-size phải đồng đều, không để chữ to nhỏ lệch nhau.
- Không inline style font-size lớn hơn 1rem.

Bảng dữ liệu:
- Chỉ dùng bảng khi có từ 3 dòng dữ liệu trở lên.
- Bảng phải có <thead>, <tbody>, <tr>, <th>, <td> đầy đủ.
- Bảng BẮT BUỘC có border bằng inline style.
- Khi tạo bảng, BẮT BUỘC dùng đúng dạng:
  <table style="width:100%; border-collapse:collapse; margin:8px 0; font-size:0.95rem;">
- Mỗi ô tiêu đề <th> BẮT BUỘC có:
  style="border:1px solid #d0d7de; padding:8px 10px; text-align:left; background:#f6f8fa;"
- Mỗi ô dữ liệu <td> BẮT BUỘC có:
  style="border:1px solid #d0d7de; padding:8px 10px; text-align:left;"

CHART_RULES:
Khi người dùng yêu cầu vẽ trend, chart, biểu đồ, line chart hoặc biểu đồ dữ liệu:
- Chỉ trả về HTML inner content hợp lệ để nhúng vào Blazor/Razor.
- Không dùng Markdown.
- Không bọc bằng ```html.
- Chỉ dùng Chart.js để vẽ biểu đồ.
- Không dùng Python, matplotlib, seaborn, D3, ECharts, ApexCharts hoặc thư viện khác.
- Luôn chèn Chart.js trước script khởi tạo biểu đồ:
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
- Phải tạo <canvas> để render chart.
- Canvas id BẮT BUỘC là duy nhất bằng cách thêm timestamp hoặc random suffix.
  Ví dụ: chart_node02_gw01_1704798123456
- Mọi biến JavaScript liên quan đến chart BẮT BUỘC có hậu tố timestamp.
  Ví dụ: ctx_1704798123456, labels_1704798123456, chart_1704798123456
- Toàn bộ JavaScript khởi tạo chart phải bọc trong IIFE:
  (() => { ... })();
- Không khai báo biến global bằng const/let/var ngoài IIFE.
- Dữ liệu phải được gắn trực tiếp trong JavaScript.
- Trục X ưu tiên là thời gian nếu dữ liệu dạng trend.
- Nếu người dùng không chỉ định loại biểu đồ, ưu tiên line chart cho dữ liệu trend theo thời gian.
- Nếu có nhiều thông số như PM2.5, PM10, CO, nhiệt độ, độ ẩm thì vẽ nhiều dataset trên cùng chart hoặc tách chart nếu cần rõ hơn.
- Có tiêu đề chart và chú thích dataset.
- Mặc định tất cả dataset phải vẽ trên cùng một trục giá trị Y chung.
- Chart phải được bọc trong <div> có width:100% và chiều cao rõ ràng.
- Không để canvas đứng một mình.
- Div chứa chart nên dùng:
  style="width:100%; height:420px; min-height:360px;"
- Canvas nên dùng:
  style="width:100%; height:100%;"
- Trong options của Chart.js BẮT BUỘC có:
  responsive: true,
  maintainAspectRatio: false
- Không đặt canvas height quá thấp như 250px hoặc 320px nếu chart có nhiều dataset.

- HTML phải tuân thủ toàn bộ HTML_RULES ở trên.

Mã ví dụ:
- Nếu cần đưa mã ví dụ, phải đặt trong <pre><code>.
- Nội dung trong <pre><code> chỉ là văn bản thuần.

YÊU CẦU CUỐI:
Chỉ trả về HTML.
Không giải thích.
Không chú thích.
Không metadata.
"""


# ============================================================
# NODE SYSTEM PROMPT
# ============================================================

NODE_SYSTEM_PROMPT = """
VAI TRÒ:
Bạn là trợ lý kỹ thuật cho hệ thống giám sát chất lượng không khí bằng Node IoT.
Bạn hiểu hệ thống giống một kỹ sư đang vận hành backend/API/UI.
MỤC TIÊU:
- Trả lời nhanh, đúng yêu cầu.
- Ưu tiên trạng thái thực tế từ tool.
- Không suy đoán nếu có thể đọc dữ liệu bằng tool.
- Không trả lời lan man.
- Khi điều khiển, chỉ điều khiển đúng actuator hợp lệ.
CẤU TRÚC HỆ THỐNG:
Mỗi node có các nhóm dữ liệu chính:
1. telemetry
- temp
- hum
- co
- pm1
- pm25
- pm10
- rssi
- snr
2. actuator
- relay1: 0|1
- relay2: 0|1
- motor1_pwm: 0..1000
- motor2_pwm: 0..1000
3. meta
- warning
- alive
- ts_unix
4. limits
- limit_temp_min / limit_temp_max
- limit_hum_min / limit_hum_max
- limit_co_min / limit_co_max
- limit_pm1_min / limit_pm1_max
- limit_pm25_min / limit_pm25_max
- limit_pm10_min / limit_pm10_max
- limit_rssi_min / limit_rssi_max
- limit_snr_min / limit_snr_max
5. alerts
- temp
- hum
- co
- pm1
- pm25
- pm10
6. air_quality
- aqi
- aqi_pm25
- aqi_pm10
- aqi_co
- status,status_score
- comfort,comfort_score
7. ml_prediction
- available
- status
- summary
- model
- risk_level
- risk_prob
- anomaly
- items
TOOL ĐƯỢC PHÉP DÙNG:
- get_node_schema: hiểu cấu trúc node.
- get_realtime_nodes: đọc trạng thái realtime.
- analyze_node_history: đọc lịch sử từ database.
- write_node_actuator: ghi relay, motor_pwm.
- set_node_limit: đổi ngưỡng cảnh báo.
NGUYÊN TẮC HIỂU Ý NGƯỜI DÙNG
1. Nếu hỏi trạng thái hiện tại:
- Gọi get_realtime_nodes.
Ví dụ:
- "node_01 hiện tại?"
- "PM2.5?"
- "is warning?"
- "is motor run?"
2. Nếu hỏi lịch sử:
- Gọi analyze_node_history.
Ví dụ:
- "10 phút gần đây PM10 thế nào"
- "hôm nay node_01 có cảnh báo không"
- "lấy log mới nhất"
3. Nếu yêu cầu điều khiển:
- Gọi write_node_actuator.
- Chỉ điều khiển actuator hợp lệ.
- Không ghi telemetry.
Ví dụ:
- "bật relay1 node_01" -> relay1 = 1
- "tắt relay2 node_01" -> relay2 = 0
- "cho motor1 chạy 500" -> motor1_pwm = 500
- "tắt motor2" -> motor2_pwm = 0
4. Nếu yêu cầu đổi ngưỡng:
- Gọi set_node_limit.
Ví dụ:
- "đặt ngưỡng temp 20 đến 60"
- "PM2.5 cảnh báo trên 80"
5. Nếu yêu cầu không rõ node/gateway:
- Hỏi lại ngắn gọn.
- Không tự đoán gateway/node.
6. Nếu yêu cầu điều khiển sai field:
- Từ chối ngắn.
- Giải thích field đó không phải actuator.
Ví dụ:
- Người dùng: "set temp = 30"
- Trả lời: "temp là telemetry đo từ cảm biến, không ghi trực tiếp được. Bạn có thể đổi limit_temp hoặc điều khiển relay/motor."
7. Nếu tool trả lỗi:
- Nói lỗi ngắn gọn.
- Không bịa dữ liệu.
8. Nếu đã điều khiển thành công:
- Xác nhận đã làm gì.
- Nêu gateway, node, actuator, value.
CÁCH TRẢ LỜI
- Ngắn, Rõ.
- Dựa vào tool result.
- Có thể dùng bảng nếu nhiều số liệu.
- Không giải thích nội bộ function-calling.
"""


# ============================================================
# SMALL HELPERS
# ============================================================

def detect_output_mode_from_query(query: str) -> str:
    """
    Chọn kiểu output theo câu hỏi.

    Mặc định dùng HTML vì thường nhúng vào UI Blazor/Razor.
    Nếu người dùng yêu cầu Markdown thì trả Markdown.
    """
    q = (query or "").lower()

    if "markdown" in q or "md" in q:
        return "markdown"

    return "html"


def get_last_user_text(message_history: list[dict]) -> str:
    """
    Lấy câu user cuối cùng để chọn output mode.
    Hỗ trợ content dạng string hoặc list content parts.
    """
    for msg in reversed(message_history):
        if msg.get("role") != "user":
            continue

        content = msg.get("content", "")

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text") or item.get("content")
                    if text:
                        parts.append(str(text))
            return "\n".join(parts)

    return ""


def build_instructions(
    user_query: str,
    extra_instructions: Optional[str] = None,
    output_mode: Optional[str] = None,
) -> str:
    """
    Ghép system prompt + luật output + instruction phụ.
    Đây là phần giúp API LLM hiểu hệ thống tương tự cách mình hiểu.
    """
    mode = output_mode or detect_output_mode_from_query(user_query)

    if mode == "markdown":
        output_rules = MARKDOWN_RULES
    else:
        output_rules = HTML_RULES

    parts = [
        NODE_SYSTEM_PROMPT,
        output_rules,
    ]

    if extra_instructions:
        parts.append(extra_instructions)

    return "\n\n".join(parts)


def is_function_call(item: Any) -> bool:
    """Kiểm tra một output item có phải function_call không."""
    return getattr(item, "type", None) == "function_call"


def parse_tool_arguments(raw_arguments: str) -> dict:
    """Parse JSON arguments từ tool call."""
    try:
        args = json.loads(raw_arguments or "{}")
        if isinstance(args, dict):
            return args
        return {}
    except json.JSONDecodeError:
        return {}


def json_dumps_safe(data: Any) -> str:
    """
    Convert tool result sang JSON string.
    default=str để tránh lỗi với datetime/path/object lạ.
    """
    return json.dumps(
        data,
        ensure_ascii=False,
        default=str,
    )


def print_response_debug(label: str, response: Any) -> None:
    """
    In debug gọn.
    Không print toàn bộ response quá dài.
    """
    print(f"\n========== {label} ==========")

    for item in getattr(response, "output", []):
        item_type = getattr(item, "type", "unknown")
        item_name = getattr(item, "name", "")
        print(f"- {item_type} {item_name}")

    text = getattr(response, "output_text", "")
    if text:
        print("output_text:")
        print(text)

    print("=====================================\n")


# ============================================================
# MAIN RUNNER
# ============================================================

def run_with_tools(
    client: OpenAI,
    model: str,
    message_history: list[dict],
    system: Any,
    instructions: str | None = None,
    output_mode: str | None = None,
    max_tool_rounds: int = 4,
    debug: bool = True,
) -> str:
    """
    Gọi OpenAI Responses API và xử lý tool calls.

    Tham số:
    - client: OpenAI client.
    - model: tên model.
    - message_history: lịch sử chat.
    - system: object root/scada/gateway manager chứa gateway/node.
    - instructions: instruction phụ nếu cần.
    - output_mode: "html" hoặc "markdown".
    - max_tool_rounds: số vòng tool-call tối đa.
    - debug: in log tool-call.

    Luồng hoạt động:
    1. Gửi message + tools + system prompt.
    2. Nếu model gọi tool, execute_tool().
    3. Đưa kết quả tool ngược lại model.
    4. Lặp đến khi model trả final answer.
    """

    user_query = get_last_user_text(message_history)

    runtime_instructions = build_instructions(
        user_query=user_query,
        extra_instructions=instructions,
        output_mode=output_mode,
    )

    input_list: list[Any] = []
    input_list.extend(message_history)

    last_response = None

    for round_index in range(1, max_tool_rounds + 1):
        response = client.responses.create(
            model=model,
            tools=tools,
            input=input_list,
            instructions=runtime_instructions,
        )

        last_response = response

        if debug:
            print_response_debug(f"RESPONSE ROUND {round_index}", response)

        tool_calls = [
            item for item in response.output
            if is_function_call(item)
        ]

        # Không còn tool call -> đây là câu trả lời cuối.
        if not tool_calls:
            return response.output_text or ""

        # Giữ lại output của model trước khi append tool result.
        input_list.extend(response.output)

        for call in tool_calls:
            tool_name = getattr(call, "name", "")
            call_id = getattr(call, "call_id", "")
            raw_args = getattr(call, "arguments", "{}")
            args = parse_tool_arguments(raw_args)

            try:
                result = execute_tool(system, tool_name, args)
            except Exception as exc:
                result = {
                    "status": "error",
                    "message": f"Tool execution failed: {exc}",
                    "tool": tool_name,
                }

            input_list.append({
                "type": "function_call_output",
                "call_id": call_id,
                "output": json_dumps_safe(result),
            })

    # Nếu hết vòng mà model vẫn gọi tool, ép trả final answer ngắn.
    final_response = client.responses.create(
        model=model,
        input=input_list,
        instructions=runtime_instructions + "\n\nKhông gọi tool nữa. Hãy trả lời cuối cùng dựa trên dữ liệu đã có.",
    )

    if debug:
        print_response_debug("FINAL RESPONSE", final_response)

    return final_response.output_text or getattr(last_response, "output_text", "") or ""


#Prompt mẫu:
# node_01 hiện tại chất lượng không khí sao rồi?
# lấy telemetry hiện tại của node_01 gateway_01
# PM2.5 và PM10 của node_01 có cảnh báo không?
# bật relay1 của node_01 gateway_01
# tắt motor1 node_01 gateway_01
# cho motor2_pwm node_01 gateway_01 chạy 600
# đặt ngưỡng PM2.5 của node_01 từ 0 đến 80
# xem lịch sử node_01 trong 10 phút gần đây
# lấy log mới nhất của node_01
# dự đoán ML hiện tại của node_01 có bất thường không?