from app.scada.node_sim import NodeSim

class GatewaySim:
    def __init__(self, name: str, parent):
        self.name = name
        self.parent = parent
        self.nodes: dict[str, NodeSim] = {}

    def add_node(self, node: NodeSim):
        self.nodes[node.name] = node

    def write(self, tagpath: str, value):
        try:
            node_name, tag = tagpath.split("/", 1)

            node = self.nodes.get(node_name)
            if not node:
                raise ValueError("Node not found")

            node.write(tag, value)

        except Exception as e:
            print(f"[ERR] {tagpath}: {e}")