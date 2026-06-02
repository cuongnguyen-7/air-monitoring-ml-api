import json
import time
from datetime import datetime
from app.scada.history import HistoryBuffer
from app.scada.air_quality_fuzzy import evaluate_air_quality
from app.ml.predictor import NodeMLPredictor
class Node:

    def __init__(self, name: str, sensor_data_topic: str, status_data_topic: str, cmd_topic: str):
        self.name = name
        self.sensor_data_topic = sensor_data_topic
        self.status_data_topic = status_data_topic
        self.cmd_topic = cmd_topic
        self.valid=0
        # telemetry
        self.temp = 0.0
        self.hum = 0.0
        self.co = 0.0
        self.pm1=0.0
        self.pm25=0.0
        self.pm10 = 0.0

        self.rssi=0.0
        self.snr=0.0
        self.update_flag=0
        # meta
        self.ts = ""
        self.ts_unix = 0
        self.seq = 0
        self.last_update = 0.0

        # command / state
        self.power = False
        self.relay1 = 0
        self.relay2 = 0
        self.motor1_pwm = 0
        self.motor2_pwm = 0
        self.mode = 0
        self.error =0
        self.sampling_rate = 200  # ms
        # LIMITS
        self.limit_temp_max = 60
        self.limit_temp_min = -10
        self.limit_hum_max = 100
        self.limit_hum_min = 0
        self.limit_co_max = 1000
        self.limit_co_min = 0
        self.limit_pm1_max = 500
        self.limit_pm1_min = 0
        self.limit_pm25_max = 500
        self.limit_pm25_min = 0
        self.limit_pm10_max = 600
        self.limit_pm10_min = 0
        self.limit_rssi_max = 0
        self.limit_rssi_min = -130
        self.limit_snr_max = 20
        self.limit_snr_min = -20

        self.quality = "good"  # good / bad / missing
        self.warning = False

        self.aqi = 0
        self.aqi_pm25 = 0
        self.aqi_pm10 = 0
        self.aqi_co = 0
        self.status = "Good"
        self.status_score = 0.0
        self.comfort = "Moderate"
        self.comfort_score = 0.0

        self.alerts = {
            "temp": False,
            "hum": False,
            "co": False,
            "pm1": False,
            "pm25": False,
            "pm10": False,
        }

        self.ml_last_train_seq = None
        self.history = HistoryBuffer(maxlen=200)

        self.ml_lags = 5
        self.ml_train_window = 60

        self.ml_prediction = {
            "available": False,
            "status": "no_prediction",
            "summary": "No forecast",
            "model": None,
            "risk_level": "unknown",
            "risk_prob": None,
            "anomaly": None,
            "items": [],
        }

        self.command_queue = []
        self.current_cmd = None
        self.cmd_timeout_sec = 10

        # command pending
        self.pending_cmds = []
        self.pending_count = 0

    def update_status_from_mqtt(self, payload: str):
        try:
            msg = json.loads(payload)
        except json.JSONDecodeError as e:
            print(f"[NODE:{self.name}] Invalid STATUS JSON: {e}")
            return

        data = msg.get("data", {})
        if not isinstance(data, dict):
            print(f"[NODE:{self.name}] Invalid STATUS 'data' field")
            return

        if "relay1" in data:
            self.relay1 = int(data["relay1"])

        if "relay2" in data:
            self.relay2 = int(data["relay2"])

        if "motor1_pwm" in data:
            self.motor1_pwm = int(data["motor1_pwm"])

        if "motor2_pwm" in data:
            self.motor2_pwm = int(data["motor2_pwm"])

        if "mode" in data:
            self.mode = int(data["mode"])

        if "error" in data:
            self.error = int(data["error"])

        if "sampling_rate" in data:
            self.sampling_rate = int(data["sampling_rate"])

        self.last_update = time.time()

        print(
            f"[NODE:{self.name}] STATUS "
            f"relay1={self.relay1} "
            f"relay2={self.relay2} "
            f"motor1_pwm={self.motor1_pwm} "
            f"motor2_pwm={self.motor2_pwm} "
            f"sampling_rate={self.sampling_rate} "
        )
        self.check_current_cmd_success()


    def update_from_mqtt(self, payload: str):
        try:
            msg = json.loads(payload)
        except json.JSONDecodeError as e:
            print(f"[NODE:{self.name}] Invalid JSON: {e}")
            return

        data = msg.get("data", {})
        if not isinstance(data, dict):
            print(f"[NODE:{self.name}] Invalid 'data' field")
            return

        update_flag = data.get("update_flag", self.update_flag)
        # Chỉ update dữ liệu khi update_flag = 1
        if update_flag != 1:
            return

        self.ts = msg.get("ts", self.ts)
        self.ts_unix = int(msg.get("ts_unix", self.ts_unix or 0))
        self.seq = int(msg.get("seq", self.seq or 0))
        self.temp = float(data.get("temp", self.temp))
        self.hum = float(data.get("hum", self.hum))
        self.co = float(data.get("co", self.co))
        self.pm1 = float(data.get("pm1", self.pm1))
        self.pm25 = float(data.get("pm25", self.pm25))
        self.pm10 = float(data.get("pm10", self.pm10))
        self.rssi = float(data.get("rssi", self.rssi))
        self.snr = float(data.get("snr", self.snr))
        self.update_flag = update_flag
        self.last_update = time.time()
        self.check_warning()

        self.history.add(
            temp=self.temp,
            hum=self.hum,
            co=self.co,
            pm1=self.pm1,
            pm25=self.pm25,
            pm10=self.pm10,
            rssi=self.rssi,
            snr=self.snr,
            update_flag=self.update_flag,
            ts_device=self.ts,
            ts_unix=self.ts_unix,
            seq=self.seq,
            timestamp=self.last_update,
        )

        self.calculate_air_quality()

    def handle_cmd(self, payload: str):
        try:
            cmd = json.loads(payload)
        except json.JSONDecodeError as e:
            print(f"[NODE:{self.name}] Invalid CMD JSON: {e}")
            return

        name = cmd.get("name")
        value = cmd.get("value")

        if name is None:
            return

        if name in ["relay1", "relay2", "motor1_pwm", "motor2_pwm", "mode","sampling_rate"]:
            value = int(value)

            self.command_queue.append({
                "name": name,
                "value": value,
            })

            # self.pending_cmds.append({
            #     "name": name,
            #     "value": value
            # })
            #
            pending_count = len(self.command_queue) + (1 if self.current_cmd else 0)

            print(
                f"[NODE:{self.name}] CMD REQUEST {name}={value}, "
                f"pending_count={pending_count}"
            )

            return

        # set LIMIT thì vẫn set trực tiếp, vì limit là cấu hình server
        elif name.startswith("limit_"):
            try:
                min_v, max_v = value

                if name == "limit_temp":
                    self.limit_temp_min = float(min_v)
                    self.limit_temp_max = float(max_v)

                elif name == "limit_hum":
                    self.limit_hum_min = float(min_v)
                    self.limit_hum_max = float(max_v)

                elif name == "limit_co":
                    self.limit_co_min = float(min_v)
                    self.limit_co_max = float(max_v)

                elif name == "limit_pm1":
                    self.limit_pm1_min = float(min_v)
                    self.limit_pm1_max = float(max_v)

                elif name == "limit_pm25":
                    self.limit_pm25_min = float(min_v)
                    self.limit_pm25_max = float(max_v)

                elif name == "limit_pm10":
                    self.limit_pm10_min = float(min_v)
                    self.limit_pm10_max = float(max_v)

                print(f"[NODE:{self.name}] SET {name}={min_v},{max_v}")

            except Exception:
                print(f"[NODE:{self.name}] Invalid limit value")

            return

        else:
            print(f"[NODE:{self.name}] Unknown CMD name={name}")

    def _check_pending_cmd_success(self):
        if not self.pending_cmds:
            self.pending_count = 0
            return

        cmd = self.pending_cmds[0]

        name = cmd["name"]
        value = cmd["value"]

        if not hasattr(self, name):
            return

        current_value = int(getattr(self, name))

        if current_value == int(value):
            print(f"[NODE:{self.name}] CMD SUCCESS {name}={value}")

            self.pending_cmds.pop(0)
            self.pending_count = len(self.pending_cmds)

            print(f"[NODE:{self.name}] pending_count={self.pending_count}")

    def check_current_cmd_success(self):

        if self.current_cmd is None:
            return

        name = self.current_cmd["name"]
        value = self.current_cmd["value"]

        if not hasattr(self, name):
            return

        current_value = int(getattr(self, name))

        if current_value == int(value):
            print(
                f"[NODE:{self.name}] CMD SUCCESS "
                f"{name}={value}"
            )

            self.current_cmd = None

    def process_command_queue(self, mqtt_client):

        # đang chờ ACK / trạng thái đạt / timeout
        if self.current_cmd is not None:
            elapsed = time.time() - self.current_cmd["ts"]

            if elapsed > self.cmd_timeout_sec:
                print(
                    f"[NODE:{self.name}] CMD TIMEOUT "
                    f"{self.current_cmd['name']}={self.current_cmd['value']}"
                )
                self.current_cmd = None

            return

        # không có cmd nào đang chờ
        if not self.command_queue:
            return

        # lấy cmd đầu queue
        cmd = self.command_queue.pop(0)
        cmd["ts"] = time.time()
        self.current_cmd = cmd

        payload = json.dumps({
            "name": cmd["name"],
            "value": cmd["value"]
        })

        mqtt_client.publish(self.cmd_topic, payload)

        print(
            f"[NODE:{self.name}] SEND CMD "
            f"{cmd['name']}={cmd['value']}"
        )

        # Nếu trạng thái hiện tại đã đúng rồi thì coi như success luôn
        name = cmd["name"]
        value = cmd["value"]

        if hasattr(self, name):
            current_value = int(getattr(self, name))

            if current_value == int(value):
                print(
                    f"[NODE:{self.name}] CMD ALREADY DONE "
                    f"{name}={value}"
                )
                self.current_cmd = None

    def to_dict_for_db(self):
        now = time.time()
        # to_dict cho DB ko ghi log quá nhiều
        return {
            "type": "real",
            "name": self.name,
            "ts": self.ts_unix or now,

            "telemetry": {
                "temp": self.temp,
                "hum": self.hum,
                "co": self.co,
                "pm1": self.pm1,
                "pm25": self.pm25,
                "pm10": self.pm10,
                "rssi": self.rssi,
                "snr": self.snr,
            },

            "actuator": {
                "relay1": self.relay1,
                "relay2": self.relay2,
                "motor1_pwm": self.motor1_pwm,
                "motor2_pwm": self.motor2_pwm,
                "sampling_rate": self.sampling_rate,
            },

            "meta": {
                "alive": (now - self.last_update) < 60,
                "seq": self.seq,
                "update_flag": self.update_flag,
                "ts_unix": self.ts_unix,
            },
            "ml_prediction": self.ml_prediction,
        }

    # {
    #     "telemetry": {
    #         "temp": 65,
    #         "hum": 40
    #     },
    #     "alerts": {
    #         "temp": true,
    #         "hum": false,
    #         "co": false,
    #         "pm1": false,
    #         "pm25": false,
    #         "pm10": false
    #     },
    #     "meta": {
    #         "warning": true
    #     }
    # }

    def to_dict(self):
        now = time.time()
        return {
            "type": "real",
            "name": self.name,
            "ts": self.ts_unix or now,
            "ts_iso": datetime.now().isoformat(),
            "telemetry": {
                "temp": self.temp,
                "hum": self.hum,
                "co": self.co,
                "pm1": self.pm1,
                "pm25": self.pm25,
                "pm10": self.pm10,
                "rssi": self.rssi,
                "snr": self.snr,
            },

            "actuator": {
                "mode": self.mode,
                "error": self.error,
                "relay1": self.relay1,
                "relay2": self.relay2,
                "motor1_pwm": self.motor1_pwm,
                "motor2_pwm": self.motor2_pwm,
                "sampling_rate": self.sampling_rate,
            },

            "meta": {
                "warning": self.warning,
                "alive": (now - self.last_update) < 60,
                "seq": self.seq,
                "update_flag": self.update_flag,
                "ts_unix": self.ts_unix,
            },
            "limits": {
                "temp_max": self.limit_temp_max,
                "temp_min": self.limit_temp_min,
                "hum_max": self.limit_hum_max,
                "hum_min": self.limit_hum_min,
                "co_max": self.limit_co_max,
                "co_min": self.limit_co_min,
                "pm1_max": self.limit_pm1_max,
                "pm1_min": self.limit_pm1_min,
                "pm25_max": self.limit_pm25_max,
                "pm25_min": self.limit_pm25_min,
                "pm10_max": self.limit_pm10_max,
                "pm10_min": self.limit_pm10_min,
                "rssi_max": self.limit_rssi_max,
                "rssi_min": self.limit_rssi_min,
                "snr_max": self.limit_snr_max,
                "snr_min": self.limit_snr_min,
            },
            "alerts": self.alerts,
            "air_quality": {
                "aqi": self.aqi,
                "aqi_pm25": self.aqi_pm25,
                "aqi_pm10": self.aqi_pm10,
                "aqi_co": self.aqi_co,
                "status": self.status,
                "status_score": self.status_score,
                "comfort": self.comfort,
                "comfort_score": self.comfort_score,
            },
            "ml_prediction": self.ml_prediction,
        }

    def history_to_list(self):
        return self.history.to_list()

    def history_to_dataframe(self):
        return self.history.to_dataframe()

    def history_telemetry_dataframe(self, only_fresh: bool = False):
        return self.history.telemetry_dataframe(only_fresh=only_fresh)

    def check_warning(self):
        self.alerts["temp"] = not (self.limit_temp_min <= self.temp <= self.limit_temp_max)
        self.alerts["hum"] = not (self.limit_hum_min <= self.hum <= self.limit_hum_max)
        self.alerts["co"] = not (self.limit_co_min <= self.co <= self.limit_co_max)
        self.alerts["pm1"] = not (self.limit_pm1_min <= self.pm1 <= self.limit_pm1_max)
        self.alerts["pm25"] = not (self.limit_pm25_min <= self.pm25 <= self.limit_pm25_max)
        self.alerts["pm10"] = not (self.limit_pm10_min <= self.pm10 <= self.limit_pm10_max)
        # tổng hợp
        self.warning = any(self.alerts.values())

    def interp_aqi(self, c, breakpoints):
        for c_low, c_high, i_low, i_high in breakpoints:
            if c_low <= c <= c_high:
                return round((i_high - i_low) / (c_high - c_low) * (c - c_low) + i_low)
        return 500

    def calculate_air_quality(self):
        result = evaluate_air_quality(
            temp=self.temp,
            hum=self.hum,
            co=self.co,
            pm1=self.pm1,
            pm25=self.pm25,
            pm10=self.pm10,
        )

        self.aqi = result["aqi"]
        self.aqi_pm25 = result["aqi_pm25"]
        self.aqi_pm10 = result["aqi_pm10"]
        self.aqi_co = result["aqi_co"]

        self.status = result["status"]
        self.status_score = result["status_score"]

        self.comfort = result["comfort"]
        self.comfort_score = result["comfort_score"]

#Nếu cảm biến hoặc MCU gửi CO theo ppm thì kết quả AQI và Status sẽ bị lệch.
#Nếu đang là ppm thì nên đổi trước khi gọi fuzzy, ví dụ gần đúng:
#co_mg_m3 = co_ppm * 1.145

# MQTT update node
# ↓
# Node cập nhật giá trị hiện tại
# ↓
# NodeDBLogger mỗi 5s lưu node.to_dict() vào DB
# ↓
# Sau khi lưu DB, logger đọc lại DB
# ↓
# Nếu có >= 60 mẫu hợp lệ thì train lần đầu
# ↓
# Sau đó cứ thêm 60 mẫu mới thì retrain
# ↓
# Mỗi lần train dùng tối đa 1000 mẫu gần nhất
# ↓
# Lag được tạo trong từng segment, không nối qua gap thời gian
#
# Sau này muốn đổi từ 60 lên 300 thì chỉ cần sửa trong NodeDBLogger:
#
# ml_min_samples=300,
# ml_retrain_every=300,

# XGBoost MAE thấp hơn, RMSE thấp hơn  -> chọn XGBoost
# LSTM MAE thấp hơn, RMSE thấp hơn     -> chọn LSTM
# MAE/RMSE trái ngược nhau             -> ưu tiên MAE, nhưng LSTM phải tốt hơn rõ rệt



# "air_quality": {
#           "aqi": 500,
#           "aqi_pm25": 57,
#           "aqi_pm10": 29,
#           "aqi_co": 500,
#           "status": "Dangerous",
#           "status_score": 3,
#           "comfort": "Bad",
#           "comfort_score": -0.4
#         },
#         "ml_prediction": {
#           "available": true,
#           "status": "full_predict",
#           "summary": "Anomaly detected",
#           "model": "xgboost",
#           "risk_level": "unknown",
#           "risk_prob": null,
#           "anomaly": true,
#           "items": [
#             {
#               "key": "pm25",
#               "current": 28,
#               "predicted": 36.42,
#               "delta": 8.42,
#               "trend": "up"
#             },
#             {
#               "key": "pm10",
#               "current": 29,
#               "predicted": 38.05,
#               "delta": 9.05,
#               "trend": "up"
#             },
#             {
#               "key": "co",
#               "current": 46,
#               "predicted": 52.12,
#               "delta": 6.12,
#               "trend": "up"
#             },
#             {
#               "key": "temp",
#               "current": 31.6,
#               "predicted": 33.58,
#               "delta": 1.98,
#               "trend": "up"
#             },
#             {
#               "key": "hum",
#               "current": 65.7,
#               "predicted": 53.05,
#               "delta": -12.65,
#               "trend": "down"
#             },
#             {
#               "key": "pm1",
#               "current": 27,
#               "predicted": 34.59,
#               "delta": 7.59,
#               "trend": "up"
#             }
#           ]
#         }