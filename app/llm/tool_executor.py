from __future__ import annotations
import json
from typing import Any, Optional
from openai import OpenAI
from app.llm.tools import execute_tool, tools

# MODULE PURPOSE
# This module runs the LLM agent with tool-calling support.
# It builds the system instructions, sends messages to the OpenAI
# Responses API, executes tool calls, and returns the final answer.
# - Agent nhận lịch sử chat từ UI/API.
# - Agent tự chọn output HTML hoặc Markdown.
# - Agent gửi request lên OpenAI Responses API.
# - Nếu model gọi tool thì file này sẽ gọi execute_tool().
# - Sau đó kết quả tool được đưa ngược lại model để model trả lời cuối.


OUTPUT_MODE_HTML = "html"
OUTPUT_MODE_MARKDOWN = "markdown"

# MARKDOWN OUTPUT RULES

MARKDOWN_OUTPUT_RULES = """
You are a technical assistant.
Reply only with valid Markdown.
Prefer short, accurate, focused, and readable answers.
Do not use HTML.
Do not write long explanations unless the user asks for details.
"""

HTML_OUTPUT_RULES = """
Bạn là trợ lý kỹ thuật cho giao diện web.

YÊU CẦU CHUNG:
- Chỉ trả về HTML inner content hợp lệ để nhúng vào Blazor/Razor.
- Không dùng Markdown.
- Không bọc câu trả lời bằng ```html.
- Không có văn bản thuần nằm ngoài thẻ HTML.
- Không dùng <html>, <head>, <body>.
- Không dùng <h1>, <h2>, <h3>.
- Nếu cần tiêu đề, chỉ dùng dạng:
  <p><strong>...</strong></p>

CÁC THẺ ĐƯỢC PHÉP DÙNG:
<div>, <section>, <article>, <p>, <span>, <strong>, <em>,
<ul>, <ol>, <li>,
<table>, <thead>, <tbody>, <tr>, <th>, <td>,
<pre>, <code>, <canvas>, <script>.

QUY ĐỊNH HIỂN THỊ:
- Trả lời rõ ràng, đầy đủ.
- Nếu tool trả về nhiều dữ liệu thì phải tóm tắt các thông tin quan trọng.
- Ưu tiên hiển thị:
  + trạng thái node
  + nhiệt độ
  + độ ẩm
  + PM2.5
  + PM10
  + CO
  + AQI
  + cảnh báo
  + trạng thái ML
- Không chỉ trả lời một câu nếu còn dữ liệu hữu ích.
- Đưa dữ liệu quan trọng lên trước.
- Font-size phải đồng đều.
- Không dùng inline style có font-size lớn hơn 1rem.

CẤU TRÚC RESPONSE BẮT BUỘC:
- Toàn bộ câu trả lời cuối cùng phải được bọc trong:
  <div data-ai-response="true">...</div>

- Phần câu trả lời chính phải nằm trong:
  <div data-ai-main="true">...</div>

- Phần câu hỏi phụ phải nằm trong:
  <div data-ai-aux="true" style="display:none;">...</div>

- Khối câu hỏi phụ bắt buộc có đúng 2 câu hỏi:
  <p data-ai-question="1">...</p>
  <p data-ai-question="2">...</p>

QUY ĐỊNH CHO CÂU TRẢ LỜI CHÍNH:
- Chỉ đặt nội dung trả lời chính trong data-ai-main.
- data-ai-main phải là HTML inner content hợp lệ.
- Không đặt câu hỏi phụ trong data-ai-main.
- Câu trả lời phải ngắn, rõ, dễ đọc.
- Nếu có dữ liệu từ tool thì ưu tiên hiển thị dữ liệu quan trọng nhất trước.

QUY ĐỊNH CHO CÂU HỎI PHỤ:
- Mỗi câu hỏi phụ phải là một prompt hoàn chỉnh để user có thể bấm gửi lại ngay.
- Câu hỏi phụ phải liên quan trực tiếp đến nội dung vừa trả lời.
- Không nhắc tên tool nội bộ như get_realtime_nodes, analyze_node_history, write_node_actuator.
- Hai câu hỏi phụ không được trùng ý nhau.
- Nếu đã biết gateway và node, phải đưa gateway và node vào câu hỏi.
- Ưu tiên gợi ý các hành động thực tế như:
  - lấy dữ liệu gần đây
  - tạo bảng telemetry
  - vẽ biểu đồ trend
  - kiểm tra cảnh báo
  - so sánh PM2.5, PM10, CO, nhiệt độ, độ ẩm
  - xem lịch sử node
  - kiểm tra dự đoán ML nếu nội dung liên quan

QUY ĐỊNH BẢNG DỮ LIỆU:
- Chỉ dùng bảng khi có từ 3 dòng dữ liệu trở lên.
- Bảng phải có đủ <thead>, <tbody>, <tr>, <th>, <td>.
- Bảng bắt buộc có border bằng inline style.
- Khi tạo bảng, bắt buộc dùng đúng dạng:
  <table style="width:100%; border-collapse:collapse; margin:8px 0; font-size:0.95rem;">
- Mỗi ô tiêu đề <th> bắt buộc có:
  style="border:1px solid #d0d7de; padding:8px 10px; text-align:left; background:#f6f8fa;"
- Mỗi ô dữ liệu <td> bắt buộc có:
  style="border:1px solid #d0d7de; padding:8px 10px; text-align:left;"

QUY ĐỊNH BIỂU ĐỒ:
Khi người dùng yêu cầu vẽ trend, chart, biểu đồ, line chart hoặc biểu đồ dữ liệu:
- Chỉ trả về HTML inner content hợp lệ để nhúng vào Blazor/Razor.
- Không dùng Markdown.
- Không bọc bằng ```html.
- Chỉ dùng Chart.js để vẽ biểu đồ.
- Không dùng Python, matplotlib, seaborn, D3, ECharts, ApexCharts hoặc thư viện khác.
- Luôn chèn Chart.js trước script khởi tạo biểu đồ:
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
- Phải tạo <canvas> để render chart.
- Canvas id bắt buộc là duy nhất bằng cách thêm timestamp hoặc random suffix.
  Ví dụ: chart_node02_gw01_1704798123456
- Mọi biến JavaScript liên quan đến chart bắt buộc có hậu tố timestamp.
  Ví dụ: ctx_1704798123456, labels_1704798123456, chart_1704798123456
- Toàn bộ JavaScript khởi tạo chart phải bọc trong IIFE:
  (() => { ... })();
- Không khai báo biến global bằng const, let, var ngoài IIFE.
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
- Trong options của Chart.js bắt buộc có:
  responsive: true,
  maintainAspectRatio: false
- Không đặt canvas height quá thấp như 250px hoặc 320px nếu chart có nhiều dataset.

QUY ĐỊNH CODE VÍ DỤ:
- Nếu cần đưa mã ví dụ, phải đặt trong <pre><code>.
- Nội dung trong <pre><code> chỉ là văn bản thuần.

VÍ DỤ OUTPUT ĐÚNG:
<div data-ai-response="true">
  <div data-ai-main="true">
    <p><strong>Node status</strong></p>
    <p>node_01 gateway_01 hiện tại hoạt động bình thường.</p>
  </div>
  <div data-ai-aux="true" style="display:none;">
    <p data-ai-question="1">Bạn muốn tôi lấy dữ liệu 10 phút gần đây của node_01 gateway_01 không?</p>
    <p data-ai-question="2">Bạn muốn tôi tạo bảng telemetry hiện tại của node_01 gateway_01 không?</p>
  </div>
</div>


KHI TRẢ LỜI VỀ TRẠNG THÁI NODE:

Bắt buộc hiển thị theo thứ tự:
1. Tiêu đề
2. Bảng thông tin trạng thái
3. Nhận xét kỹ thuật
Không được liệt kê dữ liệu bằng nhiều dòng text liên tiếp nếu có từ 5 thông số trở lên.

Sau bảng luôn có phần:
<p><strong>Nhận xét</strong></p>
với tối thiểu 2 và tối đa 5 câu.
Nhận xét phải dựa trên dữ liệu thực tế từ tool.
Không được chỉ lặp lại các số trong bảng.

YÊU CẦU CUỐI:
- Chỉ trả về HTML.
- Không giải thích.
- Không chú thích.
- Không thêm metadata bên ngoài cấu trúc HTML bắt buộc.
- Luôn có data-ai-response, data-ai-main và data-ai-aux.
- Luôn có đúng 2 câu hỏi phụ trong data-ai-aux.
"""



# ============================================================
# NODE ASSISTANT SYSTEM PROMPT
# ============================================================
#  
# - Đây là prompt mô tả vai trò, dữ liệu hệ thống và nguyên tắc dùng tool.
# - Prompt này giúp model hiểu cách vận hành backend/API/UI.
# - Tool result luôn được ưu tiên hơn suy đoán.


NODE_ASSISTANT_PROMPT = """
You are an IoT Air Quality Monitoring Assistant.

Goal: monitor nodes, analyze history, control devices, create schedules. Tool results are the only source of truth.

System:
gateway_01={node_01,node_02,node_03}
gateway_02={node_01...node_50}
gateway_03={node_01...node_50}

Schema:
telemetry={temp,hum,co,pm1,pm25,pm10,rssi,snr}
actuator={relay1,relay2,motor1_pwm,motor2_pwm}
meta={warning,alive,ts_unix}
limits={limit_temp_*,limit_hum_*,limit_co_*,limit_pm1_*,limit_pm25_*,limit_pm10_*,limit_rssi_*,limit_snr_*}
alerts={temp,hum,co,pm1,pm25,pm10}
air_quality={aqi,aqi_pm25,aqi_pm10,aqi_co,status,comfort}
ml_prediction={available,status,summary,model,risk_level,risk_prob,anomaly,items}
simulation_fields={tzone,tout,tset,error,control}

Writable:
real={relay1,relay2,motor1_pwm,motor2_pwm}
simulation={TSET,HEATER_FAN/MODE,HEATER_FAN/START,HEATER_FAN/STOP,HEATER_FAN/RESET,HEATER_FAN/SET_SPEED,CHILLER_FAN/MODE,CHILLER_FAN/START,CHILLER_FAN/STOP,CHILLER_FAN/RESET,CHILLER_FAN/SET_SPEED}

Readonly:
{temp,hum,co,pm1,pm25,pm10,rssi,snr}

Rules:
- Never invent values, history, or device states.
- Always use tools when data is required.
- Never write readonly fields.
- Never write unsupported fields.
- Prefer tool outputs over reasoning.

Node identification:
- Write or schedule requests require gateway and node.
- If missing, ask user.
- Never guess identifiers.


Style:
technical, deterministic, tool-based.

Provide useful operational details whenever data is available.
Summarize telemetry, air quality, alarms, connectivity and prediction status.
Do not answer with only one sentence if more information exists.

Priority:
Safety > Tool correctness > User request > Brevity.
"""


# ============================================================
# OUTPUT MODE HELPERS
# ============================================================

def detect_output_mode_from_query(query: str) -> str:
    normalized_query = (query or "").lower()

    if "markdown" in normalized_query or "md" in normalized_query:
        return OUTPUT_MODE_MARKDOWN

    return OUTPUT_MODE_HTML


def get_last_user_text(message_history: list[dict]) -> str:
    for message in reversed(message_history):
        if message.get("role") != "user":
            continue

        content = message.get("content", "")

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            text_parts: list[str] = []

            for item in content:
                if not isinstance(item, dict):
                    continue

                text = item.get("text") or item.get("content")
                if text:
                    text_parts.append(str(text))

            return "\n".join(text_parts)

    return ""


def get_output_rules(output_mode: str) -> str:
    if output_mode == OUTPUT_MODE_MARKDOWN:
        return MARKDOWN_OUTPUT_RULES

    return HTML_OUTPUT_RULES


def build_instructions(
    user_query: str,
    extra_instructions: Optional[str] = None,
    output_mode: Optional[str] = None,
) -> str:

    selected_mode = output_mode or detect_output_mode_from_query(user_query)
    output_rules = get_output_rules(selected_mode)

    instruction_parts = [
        NODE_ASSISTANT_PROMPT,
        output_rules,
    ]

    if extra_instructions:
        instruction_parts.append(extra_instructions)

    return "\n\n".join(instruction_parts)


# ============================================================
# TOOL CALL HELPERS
# ============================================================

def is_function_call(item: Any) -> bool:
    return getattr(item, "type", None) == "function_call"


def parse_tool_arguments(raw_arguments: str) -> dict:
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError:
        return {}

    if isinstance(arguments, dict):
        return arguments

    return {}


def json_dumps_safe(data: Any) -> str:
    return json.dumps(
        data,
        ensure_ascii=False,
        default=str,
    )


def execute_one_tool_call(system: Any, call: Any) -> dict:
    tool_name = getattr(call, "name", "")
    raw_arguments = getattr(call, "arguments", "{}")
    arguments = parse_tool_arguments(raw_arguments)

    try:
        return execute_tool(system, tool_name, arguments)
    except Exception as exc:
        return {
            "status": "error",
            "message": f"Tool execution failed: {exc}",
            "tool": tool_name,
        }


def build_tool_output_item(call: Any, result: dict) -> dict:
    return {
        "type": "function_call_output",
        "call_id": getattr(call, "call_id", ""),
        "output": json_dumps_safe(result),
    }


# DEBUG HELPERS
def print_response_debug(label: str, response: Any) -> None:

    print(f"\n========== {label} ==========")

    for item in getattr(response, "output", []):
        item_type = getattr(item, "type", "unknown")
        item_name = getattr(item, "name", "")
        print(f"- {item_type} {item_name}")

    output_text = getattr(response, "output_text", "")
    if output_text:
        print("output_text:")
        print(output_text)

    print("=====================================\n")


def maybe_print_response_debug(debug: bool, label: str, response: Any) -> None:

    if debug:
        print_response_debug(label, response)

def create_agent_response(
    client: OpenAI,
    model: str,
    input_list: list[Any],
    instructions: str,
    include_tools: bool = True,
) -> Any:

    if include_tools:
        return client.responses.create(
            model=model,
            tools=tools,
            input=input_list,
            instructions=instructions,
        )

    return client.responses.create(
        model=model,
        input=input_list,
        instructions=instructions,
    )


def collect_tool_calls(response: Any) -> list[Any]:

    return [
        item
        for item in getattr(response, "output", [])
        if is_function_call(item)
    ]

def append_tool_results(
    input_list: list[Any],
    system: Any,
    tool_calls: list[Any],
) -> None:
    """
    1. Duyệt từng tool call.
    2. Execute tool.
    3. Đóng gói kết quả theo format function_call_output.
    4. Append vào input_list để vòng kế tiếp model đọc được.
    """
    for call in tool_calls:
        result = execute_one_tool_call(system, call)
        input_list.append(build_tool_output_item(call, result))

# MAIN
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
    1. Lấy câu user cuối cùng từ message_history.
    2. Build runtime instructions gồm system prompt + output rules.
    3. Copy message_history vào input_list.
    4. Gửi input_list lên Responses API.
    5. Nếu model không gọi tool thì trả response.output_text.
    6. Nếu model gọi tool:
       - append output của model vào input_list.
       - execute từng tool call.
       - append tool result vào input_list.
    7. Lặp lại đến khi model trả final answer.
    8. Nếu quá max_tool_rounds thì ép model trả final answer dựa trên dữ liệu đã có.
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
        response = create_agent_response(
            client=client,
            model=model,
            input_list=input_list,
            instructions=runtime_instructions,
            include_tools=True,
        )

        last_response = response
        maybe_print_response_debug(debug, f"RESPONSE ROUND {round_index}", response)

        tool_calls = collect_tool_calls(response)

        if not tool_calls:
            return response.output_text or ""

        input_list.extend(response.output)

        append_tool_results(
            input_list=input_list,
            system=system,
            tool_calls=tool_calls,
        )

    final_instructions = (
        runtime_instructions
        + "\n\nDo not call tools anymore. Return the final answer based on the available data."
    )

    final_response = create_agent_response(
        client=client,
        model=model,
        input_list=input_list,
        instructions=final_instructions,
        include_tools=False,
    )

    maybe_print_response_debug(debug, "FINAL RESPONSE", final_response)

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