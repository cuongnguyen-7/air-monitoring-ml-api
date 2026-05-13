import threading
import time
import paho.mqtt.client as mqtt
import json
class Gateway:
    def __init__(self, name: str, broker: str, port: int, parent):
        self.name = name
        self.broker = broker
        self.port = port
        self.parent = parent
        self.nodes = {}
        self.client = mqtt.Client(client_id=f"gateway-{name}")
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self._stop_event = threading.Event()
        self._mqtt_thread = threading.Thread(target=self._mqtt_loop,daemon=True)
        self._mqtt_thread.start()

    def add_node(self, node):
        self.nodes[node.name] = node

    def _on_connect(self, client, userdata, flags, rc):
        print(f"[MQTT][GATEWAY:{self.name}] connected rc={rc}")

        # sensor data
        client.subscribe(f"{self.name}/+/sensor/data")

        # status data
        client.subscribe(f"{self.name}/+/status/data")

        # command
        client.subscribe(f"{self.name}/+/cmd")

    def _on_message(self, client, userdata, msg):
        topic = msg.topic
        payload = msg.payload.decode()

        # topic:
        # gateway_01/node_01/sensor/data
        # gateway_01/node_01/status/data
        # gateway_01/node_01/cmd

        parts = topic.split("/")

        if len(parts) == 4:
            gateway_name, node_name, data_type, msg_type = parts

            node = self.nodes.get(node_name)
            if not node:
                print(f"[WARN] Node {node_name} not found")
                return

            if data_type == "sensor" and msg_type == "data":
                node.update_from_mqtt(payload)

            elif data_type == "status" and msg_type == "data":
                node.update_status_from_mqtt(payload)

        elif len(parts) == 3:
            gateway_name, node_name, msg_type = parts

            node = self.nodes.get(node_name)
            if not node:
                print(f"[WARN] Node {node_name} not found")
                return

            if msg_type == "cmd":
                node.handle_cmd(payload)

    def _mqtt_loop(self):
        while not self._stop_event.is_set():
            try:
                self.client.connect(self.broker, self.port, 60)
                self.client.loop_forever()
            except Exception as e:
                print(f"[GATEWAY:{self.name}] MQTT error: {e}")
                time.sleep(5)

    def write(self, tag: str, value):
        # tag format: node_01/relay1
        try:
            node_name, field = tag.split("/")
        except ValueError:
            print(f"[GATEWAY:{self.name}] Invalid tag: {tag}")
            return

        node = self.nodes.get(node_name)
        if not node:
            print(f"[GATEWAY:{self.name}] Node {node_name} not found")
            return

        payload = {
            "name": field,
            "value": value
        }

        self.client.publish(node.cmd_topic, json.dumps(payload))

    def stop(self):
        self._stop_event.set()
        self.client.disconnect()
