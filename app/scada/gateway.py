import threading
import time
import paho.mqtt.client as mqtt
import json


class Gateway:
    def __init__(self, name: str, brokers, port: int, parent):
        self.name = name
        self.brokers = brokers
        self.port = port
        self.parent = parent
        self.nodes = {}

        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self.clients = []

        for broker in self.brokers:
            client = mqtt.Client(client_id=f"server-{name}-{broker}")

            # Gắn broker vào client để log cho dễ biết IP nào connect
            client._broker_ip = broker

            client.on_connect = self._on_connect
            client.on_disconnect = self._on_disconnect
            client.on_message = self._on_message

            item = {
                "broker": broker,
                "client": client,
                "connected": False
            }

            self.clients.append(item)

            t = threading.Thread(
                target=self._mqtt_loop,
                args=(item,),
                daemon=True
            )
            t.start()

        self._cmd_thread = threading.Thread(
            target=self._command_loop,
            daemon=True
        )
        self._cmd_thread.start()

    def add_node(self, node):
        self.nodes[node.name] = node

    def _find_client_item(self, client):
        for item in self.clients:
            if item["client"] is client:
                return item
        return None

    def _on_connect(self, client, userdata, flags, rc):
        broker = getattr(client, "_broker_ip", "unknown")

        if rc == 0:
            print(f"[MQTT][GATEWAY:{self.name}] connected broker={broker}")

            item = self._find_client_item(client)
            if item:
                item["connected"] = True

            client.subscribe(f"{self.name}/+/sensor/data")
            client.subscribe(f"{self.name}/+/status/data")
            # client.subscribe(f"{self.name}/+/cmd")
        else:
            print(f"[MQTT][GATEWAY:{self.name}] connect failed broker={broker}, rc={rc}")

    def _on_disconnect(self, client, userdata, rc):
        broker = getattr(client, "_broker_ip", "unknown")

        item = self._find_client_item(client)
        if item:
            item["connected"] = False

        print(f"[MQTT][GATEWAY:{self.name}] disconnected broker={broker}, rc={rc}")

    def _on_message(self, client, userdata, msg):
        topic = msg.topic
        payload = msg.payload.decode()
        broker = getattr(client, "_broker_ip", "unknown")

        # topic:
        # gateway_01/node_01/sensor/data
        # gateway_01/node_01/status/data
        # gateway_01/node_01/cmd

        parts = topic.split("/")

        with self._lock:
            if len(parts) == 4:
                gateway_name, node_name, data_type, msg_type = parts

                node = self.nodes.get(node_name)
                if not node:
                    print(f"[WARN] Node {node_name} not found, broker={broker}")
                    return

                if data_type == "sensor" and msg_type == "data":
                    node.update_from_mqtt(payload)

                elif data_type == "status" and msg_type == "data":
                    node.update_status_from_mqtt(payload)

            # elif len(parts) == 3:
            #     gateway_name, node_name, msg_type = parts
            #
            #     node = self.nodes.get(node_name)
            #     if not node:
            #         print(f"[WARN] Node {node_name} not found, broker={broker}")
            #         return
            #
            #     if msg_type == "cmd":
            #         node.handle_cmd(payload)

    def _mqtt_loop(self, item):
        broker = item["broker"]
        client = item["client"]

        while not self._stop_event.is_set():
            try:
                #print(f"[GATEWAY:{self.name}] Connecting MQTT {broker}:{self.port}")
                client.connect(broker, self.port, 60)
                client.loop_forever()

            except Exception as e:
                item["connected"] = False
                #print(f"[GATEWAY:{self.name}] MQTT error broker={broker}: {e}")
                time.sleep(5)

    def write(self, tag: str, value):
        # tag format: node_01/relay1
        try:
            node_name, field = tag.split("/")
        except ValueError:
            print(f"[GATEWAY:{self.name}] Invalid tag: {tag}")
            return False

        node = self.nodes.get(node_name)
        if not node:
            print(f"[GATEWAY:{self.name}] Node {node_name} not found")
            return False

        payload = {
            "name": field,
            "value": value
        }

        data = json.dumps(payload)

        with self._lock:
            node.handle_cmd(data)

        print(
            f"[GATEWAY:{self.name}] CMD queued: "
            f"{node.cmd_topic} {data}"
        )

        return True

    def stop(self):
        self._stop_event.set()

        for item in self.clients:
            try:
                item["client"].disconnect()
            except Exception:
                pass

    def _get_connected_client(self):
        for item in self.clients:
            if item["connected"]:
                return item["client"], item["broker"]
        return None, None

    def _command_loop(self):
        while not self._stop_event.is_set():
            client, broker = self._get_connected_client()

            if client is None:
                time.sleep(0.1)
                continue

            with self._lock:
                for node in self.nodes.values():
                    node.process_command_queue(client)

            time.sleep(0.05)