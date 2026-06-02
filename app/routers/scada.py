import asyncio

from fastapi.responses import StreamingResponse
from io import BytesIO
from openpyxl import Workbook
import json
from datetime import datetime
from typing import Optional, Annotated

from fastapi import (
    APIRouter,
    Request,
    HTTPException,
    WebSocket,
    Query,
    Depends,
)

from app.core.deps import require_roles
from app.models.schemas import User

from app.scada.node_db import (
    query_node_logs,
    timestamp_from_date,
    timestamp_recent,
    delete_node_logs,
    delete_all_node_logs,
    count_node_logs,
    get_latest_node_logs,
)

router = APIRouter(prefix="/scada", tags=["scada"])
ScadaWriteUser = Annotated[
    User,
    Depends(require_roles("admin", "staff")),
]
@router.get("/gateways/{gw}/nodes/{node}")
def get_node(gw: str, node: str, request: Request):
    root = request.app.state.root

    n = root.find_node(gw, node)
    if not n:
        raise HTTPException(404, "Node not found")

    return {
        "gateway": gw,
        "node": node,
        **n.to_dict()
    }

@router.post("/gateways/{gw}/nodes/{node}/write")
def write_node(gw: str, node: str, tag: str, value: float, request: Request, current_user: ScadaWriteUser):
    root = request.app.state.root

    gateway = root.find_gateway(gw)
    if not gateway:
        raise HTTPException(404, "Gateway not found")

    gateway.write(f"{node}/{tag}", value)

    return {"status": "success"}

@router.get("/gateways/nodes")
def get_all_nodes(request: Request):
    root = request.app.state.root

    result = []

    for gw in root.gateways:
        for node_name, n in gw.nodes.items():
            result.append({
                "gateway": gw.name,
                "node": node_name,
                **n.to_dict()
            })

    return {
        "count": len(result),
        "nodes": result
    }

@router.get("/sim/gateways/{gw}/nodes/{node}")
def get_node_sim(gw: str, node: str, request: Request):
    root = request.app.state.root

    n = root.find_node_sim(gw, node)
    if not n:
        raise HTTPException(404, "Node not found")

    return {
        "gateway": gw,
        "node": node,
        **n.to_dict()
    }

@router.post("/sim/gateways/{gw}/nodes/{node}/write")
def write_node_sim(gw: str, node: str, tag: str, value: float, request: Request, current_user: ScadaWriteUser):
    root = request.app.state.root

    gateway = root.find_gateway_sim(gw)
    if not gateway:
        raise HTTPException(404, "Gateway not found")

    gateway.write(f"{node}/{tag}", value)

    return {"status": "success"}

@router.get("/sim/gateways/nodes")
def get_all_nodes_sim(request: Request):
    root = request.app.state.root

    result = []

    for gw in root.gateways_sim:
        for node_name, n in gw.nodes.items():
            result.append({
                "gateway": gw.name,
                "node": node_name,
                **n.to_dict()
            })

    return {
        "count": len(result),
        "nodes": result
    }

@router.websocket("/ws")
async def ws(ws: WebSocket):
    await ws.accept()
    root = ws.app.state.root

    try:
        while True:
            result = []

            # REAL NODES
            for gw in root.gateways:
                for node_name, n in gw.nodes.items():
                    result.append({
                        "gateway": gw.name,
                        "node": node_name,
                        **n.to_dict()
                    })

            # SIM NODES
            for gw in root.gateways_sim:
                for node_name, n in gw.nodes.items():
                    result.append({
                        "gateway": gw.name,
                        "node": node_name,
                        **n.to_dict()
                    })

            await ws.send_json({
                "count": len(result),
                "nodes": result
            })

            await asyncio.sleep(1)   # 1s update

    except Exception:
        pass

@router.get("/logs")
def get_node_logs(
    gateway: Optional[str] = None,
    node: Optional[str] = None,
    type: Optional[str] = Query(None, description="real / simulation"),
    date: Optional[str] = Query(None, description="YYYY-MM-DD"),
    recent_minutes: Optional[int] = Query(None, description="10, 30, 60..."),
    start_ts: Optional[float] = None,
    end_ts: Optional[float] = None,
    limit: int = 1000,
):
    """
    Ví dụ:
    /scada/logs?date=2026-04-26
    /scada/logs?recent_minutes=10
    /scada/logs?gateway=gw1&node=node_01&recent_minutes=30
    """

    if date:
        start_ts, end_ts = timestamp_from_date(date)

    elif recent_minutes:
        start_ts, end_ts = timestamp_recent(recent_minutes)

    data = query_node_logs(
        gateway=gateway,
        node=node,
        type_=type,
        start_ts=start_ts,
        end_ts=end_ts,
        limit=limit,
    )

    return {
        "count": len(data),
        "data": data
    }

@router.delete("/logs")
def delete_logs(
    current_user: ScadaWriteUser,
    gateway: Optional[str] = None,
    node: Optional[str] = None,
    type: Optional[str] = Query(None, description="real / simulation"),
    date: Optional[str] = Query(None, description="YYYY-MM-DD"),
    recent_minutes: Optional[int] = None,
    start_ts: Optional[float] = None,
    end_ts: Optional[float] = None,

):
    """
    Xóa log theo điều kiện.

    Ví dụ:
    DELETE /scada/logs?date=2026-04-26
    DELETE /scada/logs?recent_minutes=30
    DELETE /scada/logs?gateway=gateway_01&node=node_01&type=real
    """

    if date:
        start_ts, end_ts = timestamp_from_date(date)

    elif recent_minutes:
        start_ts, end_ts = timestamp_recent(recent_minutes)

    deleted = delete_node_logs(
        gateway=gateway,
        node=node,
        type_=type,
        start_ts=start_ts,
        end_ts=end_ts,
    )

    return {
        "status": "success",
        "deleted": deleted
    }


@router.delete("/logs/all")
def delete_logs_all(current_user: ScadaWriteUser,):
    deleted = delete_all_node_logs()

    return {
        "status": "success",
        "deleted": deleted
    }


@router.get("/logs/count")
def get_logs_count():
    data = count_node_logs()

    return {
        "count": len(data),
        "data": data
    }


@router.get("/logs/latest")
def get_logs_latest(limit: int = 20):
    data = get_latest_node_logs(limit=limit)

    return {
        "count": len(data),
        "data": data
    }

@router.get("/logs/export/xlsx")
def export_logs_xlsx(
    gateway: Optional[str] = None,
    node: Optional[str] = None,
    type: Optional[str] = Query(None),
    date: Optional[str] = Query(None),
    recent_minutes: Optional[int] = None,
    limit: int = 5000,
):
    from fastapi.responses import StreamingResponse
    from io import BytesIO
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
    from openpyxl.utils import get_column_letter
    from datetime import datetime
    import json

    start_ts = None
    end_ts = None

    if date:
        start_ts, end_ts = timestamp_from_date(date)
    elif recent_minutes:
        start_ts, end_ts = timestamp_recent(recent_minutes)

    rows = query_node_logs(
        gateway=gateway,
        node=node,
        type_=type,
        start_ts=start_ts,
        end_ts=end_ts,
        limit=limit,
    )

    wb = Workbook()
    ws = wb.active
    ws.title = "Node Logs"

    headers = [
        "ID", "Gateway", "Node", "Type",
        "Date", "Time",
        "Temperature", "Humidity", "CO", "PM1", "PM2.5", "PM10", "RSSI", "SNR",
        "Relay1", "Relay2", "Motor1_pwm", "Motor2_pwm",
        "TZone", "Tout", "Tset", "Error", "Control",
        "Chiller Mode", "Chiller Speed", "Chiller Set", "Chiller Run", "Chiller Fault",
        "Heater Mode", "Heater Speed", "Heater Set", "Heater Run", "Heater Fault",
        "Warning", "Alive", "Seq",
        "Full JSON"
    ]

    ws.append(headers)

    for r in rows:
        data = r.get("data", {})
        telemetry = data.get("telemetry", {}) or {}
        actuator = data.get("actuator", {}) or {}
        meta = data.get("meta", {}) or {}

        dt_str = ""
        date_str = ""
        time_str = ""

        try:
            dt = datetime.fromisoformat(r["ts_iso"].replace("Z", "+00:00"))
            dt = dt.astimezone()
            date_str = dt.strftime("%d/%m/%Y")
            time_str = dt.strftime("%H:%M:%S")
        except Exception:
            dt_str = r.get("ts_iso", "")

        chiller = actuator.get("chiller", {}) or {}
        heater = actuator.get("heater", {}) or {}

        ws.append([
            r.get("id"),
            r.get("gateway"),
            r.get("node"),
            r.get("type"),
            date_str,
            time_str,

            telemetry.get("temp"),
            telemetry.get("hum"),
            telemetry.get("co"),
            telemetry.get("pm1"),
            telemetry.get("pm25"),
            telemetry.get("pm10"),
            telemetry.get("rssi"),
            telemetry.get("snr"),

            actuator.get("relay1"),
            actuator.get("relay2"),
            actuator.get("motor1_pwm"),
            actuator.get("motor2_pwm"),

            telemetry.get("temp") if r.get("type") == "simulation" else None,
            telemetry.get("tout"),
            telemetry.get("tset"),
            telemetry.get("error"),
            telemetry.get("control"),

            chiller.get("mode"),
            chiller.get("speed"),
            chiller.get("set_speed"),
            chiller.get("run"),
            chiller.get("fault"),

            heater.get("mode"),
            heater.get("speed"),
            heater.get("set_speed"),
            heater.get("run"),
            heater.get("fault"),

            meta.get("warning"),
            meta.get("alive"),
            meta.get("seq"),

            json.dumps(data, ensure_ascii=False),
        ])

    header_fill = PatternFill("solid", fgColor="D9EAF7")
    header_font = Font(bold=True, color="1F2937")
    thin = Side(style="thin", color="D0D7DE")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.border = border
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.border = border
            cell.alignment = Alignment(vertical="center")

    for col in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col)
        header = ws.cell(row=1, column=col).value

        if header in ["Full JSON"]:
            ws.column_dimensions[col_letter].width = 45
        elif header in ["Gateway", "Node"]:
            ws.column_dimensions[col_letter].width = 18
        elif header in ["Date", "Time"]:
            ws.column_dimensions[col_letter].width = 14
        elif header in ["Chiller Mode", "Chiller Speed", "Chiller Set", "Chiller Run", "Chiller Fault",
                        "Heater Mode", "Heater Speed", "Heater Set", "Heater Run", "Heater Fault"]:
            ws.column_dimensions[col_letter].width = 15
        else:
            ws.column_dimensions[col_letter].width = 11

    for row in ws.iter_rows(min_row=2):
        row[35].alignment = Alignment(wrap_text=True, vertical="top")

    for row_idx in range(1, ws.max_row + 1):
        ws.row_dimensions[row_idx].height = 22

    ws.row_dimensions[1].height = 28

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for col in range(7, 33):
        for row in range(2, ws.max_row + 1):
            ws.cell(row=row, column=col).number_format = "0.00"

    filename = f"node_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"

    stream = BytesIO()
    wb.save(stream)
    stream.seek(0)

    return StreamingResponse(
        stream,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": f"attachment; filename={filename}"
        }
    )