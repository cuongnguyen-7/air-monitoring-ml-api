from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from app.routers import auth, admin, staff, customer, guest, chat, scada
from app.core.config import settings
from app.scada.scada import SCADA
from app.scada.node import Node
from app.scada.gateway import Gateway
from app.scada.gateway_sim import GatewaySim
from app.scada.node_sim import NodeSim
from app.scada.node_db import init_node_db
from app.scada.node_logger import NodeDBLogger
from app.routers.ai_analysis import router as ai_analysis_router
from app.routers.write_schedule_api import register_scada_write_schedule

app = FastAPI(title="AI Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # nếu dùng live server ["http://127.0.0.1:5500"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
root = SCADA()
init_node_db()
register_scada_write_schedule(app)
app.state.root = root

node_logger = NodeDBLogger(root, interval=5.0)  # 5s/lần
node_logger.start()

app.state.node_logger = node_logger

gateway_1 = Gateway(
    name="gateway_01",
    brokers=[
        "192.168.10.1",     # Ethernet
        "192.168.137.1"     # WiFi hotspot
    ],
    port=1883,
    parent=root
)

node_01 = Node(
    name="node_01",
    sensor_data_topic="gateway_01/node_01/sensor/data",
    status_data_topic="gateway_01/node_01/status/data",
    cmd_topic="gateway_01/node_01/cmd"
)
node_02 = Node(
    name="node_02",
    sensor_data_topic="gateway_01/node_02/sensor/data",
    status_data_topic="gateway_01/node_02/status/data",
    cmd_topic="gateway_01/node_02/cmd"
)
node_03 = Node(
    name="node_03",
    sensor_data_topic="gateway_01/node_03/sensor/data",
    status_data_topic="gateway_01/node_03/status/data",
    cmd_topic="gateway_01/node_03/cmd"
)

root.add_gateway(gateway_1)
gateway_1.add_node(node_01)
gateway_1.add_node(node_02)
gateway_1.add_node(node_03)



# GATEWAY 02 - 50 SIM NODES
gateway_02 = GatewaySim(name="gateway_02", parent=root)
root.add_gateway_sim(gateway_02)

for i in range(1, 51):
    node = NodeSim(name=f"node_{i:02d}")
    gateway_02.add_node(node)

# GATEWAY 03 - 50 SIM NODES
gateway_03 = GatewaySim(name="gateway_03", parent=root)
root.add_gateway_sim(gateway_03)

for i in range(1, 51):
    node = NodeSim(name=f"node_{i:02d}")
    gateway_03.add_node(node)


# include routers
app.include_router(auth.router)
app.include_router(admin.router)
app.include_router(staff.router)
app.include_router(customer.router)
app.include_router(guest.router)
app.include_router(chat.router)
app.include_router(scada.router)
app.include_router(ai_analysis_router)

@app.get("/")
def root():
    return RedirectResponse(url="/docs")
