from app.scada.gateway import Gateway
from app.scada.node import Node

from app.scada.gateway_sim import GatewaySim
from app.scada.node_sim import NodeSim


class SCADA:
    def __init__(self):

        self.gateways: list[Gateway] = []
        self.nodes: list[Node] = []

        self.gateways_sim: list[GatewaySim] = []
        self.nodes_sim: list[NodeSim] = []

    def add_gateway(self, gateway: Gateway):
        self.gateways.append(gateway)

    def find_gateway(self, name: str) -> Gateway | None:
        return next((g for g in self.gateways if g.name == name), None)

    def add_node(self, node: Node):
        self.nodes.append(node)

    def find_node(self, gateway_name: str, node_name: str) -> Node | None:
        gateway = self.find_gateway(gateway_name)
        if not gateway:
            return None
        return gateway.nodes.get(node_name)



    def add_gateway_sim(self, gateway_sim: GatewaySim):
        self.gateways_sim.append(gateway_sim)

    def find_gateway_sim(self, name: str) -> GatewaySim | None:
        return next((g for g in self.gateways_sim if g.name == name), None)

    def add_node_sim(self, node_sim: NodeSim):
        self.nodes_sim.append(node_sim)

    def find_node_sim(self, gateway_name: str, node_name: str) -> NodeSim | None:
        gateway = self.find_gateway_sim(gateway_name)
        if not gateway:
            return None
        return gateway.nodes.get(node_name)
