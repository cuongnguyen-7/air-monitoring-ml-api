# app/scada/node_logger.py

import time
import threading

from app.scada.node_db import (
    insert_node_log,
    load_node_ml_dataframe,
    count_node_ml_samples_after,
)

from app.ml.trainer import NodeMLTrainer
from app.ml.predictor import NodeMLPredictor


class NodeDBLogger:
    def __init__(
        self,
        root,
        interval: float = 30.0,

        # ML CONFIG
        ml_enabled: bool = True,
        ml_lags: int = 5,

        # Train khi có ít nhất 60 mẫu hợp lệ.
        # Sau này bạn đổi thành 300 ở đây.
        ml_min_samples: int = 60,
        ml_retrain_every: int = 60,

        # Mỗi lần train chỉ dùng tối đa 3000 mẫu gần nhất.
        ml_train_window: int = 3000,

        # Nếu khoảng cách 2 mẫu > 60s thì cắt segment.
        ml_max_gap_seconds: float = 60.0,

        # Thường chỉ nên train real node.
        # Nếu muốn train simulation thì đổi thành True.
        ml_train_simulation: bool = False,
    ):
        self.last_logged_key = {}
        self.root = root
        self.interval = interval
        self.running = False
        self.thread = None

        self.ml_enabled = ml_enabled
        self.ml_lags = ml_lags
        self.ml_min_samples = ml_min_samples
        self.ml_retrain_every = ml_retrain_every
        self.ml_train_window = ml_train_window
        self.ml_max_gap_seconds = ml_max_gap_seconds
        self.ml_train_simulation = ml_train_simulation

    def start(self):
        if self.running:
            return

        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                self.save_all_nodes()
            except Exception as e:
                print(f"[NODE_DB_LOGGER] Error: {e}")

            time.sleep(self.interval)

    def save_all_nodes(self):
        # REAL NODES
        for gw in self.root.gateways:
            for node_name, node in gw.nodes.items():

                # Chưa có packet thật thì bỏ qua
                if getattr(node, "update_flag", 0) != 1:
                    continue

                seq = getattr(node, "seq", 0)

                if seq <= 0:
                    continue

                # Chỉ check trùng bằng seq
                key_name = (gw.name, node_name, "real")

                if self.last_logged_key.get(key_name) == seq:
                    continue

                self.last_logged_key[key_name] = seq

                insert_node_log(
                    gateway=gw.name,
                    node=node_name,
                    type_="real",
                    data=node.to_dict_for_db(),
                )

                self._run_ml_after_insert(
                    gateway=gw.name,
                    node=node_name,
                    type_="real",
                    node_obj=node,
                )

        # SIM NODES
        for gw in self.root.gateways_sim:
            for node_name, node in gw.nodes.items():
                insert_node_log(
                    gateway=gw.name,
                    node=node_name,
                    type_="simulation",
                    data=node.to_dict(),
                )

                if self.ml_train_simulation:
                    self._run_ml_after_insert(
                        gateway=gw.name,
                        node=node_name,
                        type_="simulation",
                    )

    def _run_ml_after_insert(self, gateway: str, node: str, type_: str, node_obj=None):
        """
        Train/predict ML dựa trên dữ liệu trong DB.

        Logic:
        - DB có < 60 mẫu: chưa train.
        - DB có >= 60 mẫu: train lần đầu dù chưa đủ 1000.
        - Sau đó cứ thêm 60 mẫu mới thì train lại.
        - Mỗi lần train lấy tối đa 1000 mẫu mới nhất.
        """

        if not self.ml_enabled:
            return

        try:
            # Nếu bạn muốn tách model theo gateway/type thì đổi thành:
            # model_name = f"{gateway}_{node}_{type_}"
            model_name = node

            trainer = NodeMLTrainer(model_name)
            predictor = NodeMLPredictor(model_name)

            df = load_node_ml_dataframe(
                gateway=gateway,
                node=node,
                type_=type_,
                limit=self.ml_train_window,
                max_gap_seconds=self.ml_max_gap_seconds,
            )
            if df.empty:
                return

            # Bỏ qua node toàn giá trị 0 hoặc gần như không đổi
            value_cols = ["pm1", "pm25", "pm10", "co", "temp", "hum"]

            if all(col in df.columns for col in value_cols):
                nonzero_count = (df[value_cols].abs().sum(axis=1) > 0).sum()

                if nonzero_count < self.ml_min_samples:
                    print(
                        f"[ML:{gateway}/{node}/{type_}] waiting valid data: "
                        f"nonzero={nonzero_count}/{self.ml_min_samples}"
                    )
                    return

            sample_count = len(df)

            if sample_count < self.ml_min_samples:
                if not predictor.model_exists():
                    print(
                        f"[ML:{gateway}/{node}/{type_}] "
                        f"waiting data: {sample_count}/{self.ml_min_samples}"
                    )
                return

            state = trainer.load_state()
            last_train_ts = state.get("last_train_ts_unix")

            new_samples = count_node_ml_samples_after(
                gateway=gateway,
                node=node,
                type_=type_,
                after_ts_unix=last_train_ts,
                max_gap_seconds=self.ml_max_gap_seconds,
            )

            should_train = (
                not predictor.model_exists()
                or new_samples >= self.ml_retrain_every
            )

            if should_train:
                train_result = trainer.train(
                    df,
                    lags=self.ml_lags,
                    skip_if_exists=False,
                )

                latest_ts = float(df["ts_unix"].max())

                trainer.save_state(
                    last_train_ts_unix=latest_ts,
                    samples_in_window=sample_count,
                    new_samples_used=new_samples,
                    gateway=gateway,
                    node=node,
                    type_=type_,
                    train_result=train_result,
                )

                print(
                    f"[ML:{gateway}/{node}/{type_}] "
                    f"TRAINED samples={sample_count}, new={new_samples}, "
                    f"result={train_result}"
                )

            # Predict theo DB luôn
            if predictor.model_exists():
                pred = predictor.predict_full(df, lags=self.ml_lags)

                if node_obj is not None:
                    node_obj.ml_prediction = self._format_ml_prediction_for_ui(
                        node_obj=node_obj,
                        pred=pred,
                    )

                # print(f"[ML:{gateway}/{node}/{type_}] PRED {pred}")

        except Exception as e:
            print(f"[ML:{gateway}/{node}/{type_}] skipped: {e}")

    def _format_ml_prediction_for_ui(self, node_obj, pred: dict):
        if pred.get("status") not in ["predict", "full_predict"]:
            return {
                "available": False,
                "status": pred.get("status", "unknown"),
                "summary": pred.get("message", "Not enough data to predict"),
                "model": None,
                "risk_level": "unknown",
                "risk_prob": None,
                "anomaly": None,
                "items": [],
                "forecast_horizons": [],
            }

        def safe_float(value, default=0.0):
            try:
                if value is None:
                    return default
                return float(value)
            except Exception:
                return default

        def get_trend(current, predicted):
            delta = safe_float(predicted) - safe_float(current)

            if abs(delta) < 0.5:
                trend = "stable"
            elif delta > 0:
                trend = "up"
            else:
                trend = "down"

            return round(delta, 2), trend

        fields = [
            ("pm25", node_obj.pm25, pred.get("pm25_t1_pred")),
            ("pm10", node_obj.pm10, pred.get("pm10_t1_pred")),
            ("co", node_obj.co, pred.get("co_t1_pred")),
            ("temp", node_obj.temp, pred.get("temp_t1_pred")),
            ("hum", node_obj.hum, pred.get("hum_t1_pred")),
            ("pm1", node_obj.pm1, pred.get("pm1_t1_pred")),
        ]

        items = []

        for key, current, predicted in fields:
            if predicted is None:
                continue

            delta, trend = get_trend(current, predicted)

            items.append({
                "key": key,
                "current": round(safe_float(current), 2),
                "predicted": round(safe_float(predicted), 2),
                "delta": delta,
                "trend": trend,
            })

        horizons = ["30m", "60m", "90m", "120m", "150m", "180m"]

        horizon_fields = [
            ("pm25", node_obj.pm25),
            ("pm10", node_obj.pm10),
            ("co", node_obj.co),
            ("temp", node_obj.temp),
            ("hum", node_obj.hum),
            ("pm1", node_obj.pm1),
        ]

        forecast_horizons = []

        for horizon in horizons:
            horizon_items = []

            for key, current in horizon_fields:
                pred_key = f"{key}_{horizon}_pred"
                predicted = pred.get(pred_key)

                if predicted is None:
                    continue

                delta, trend = get_trend(current, predicted)

                horizon_items.append({
                    "key": key,
                    "current": round(safe_float(current), 2),
                    "predicted": round(safe_float(predicted), 2),
                    "delta": delta,
                    "trend": trend,
                })

            if horizon_items:
                forecast_horizons.append({
                    "horizon": horizon,
                    "label": horizon,
                    "items": horizon_items,
                })

        risk_level = pred.get("risk_level", "unknown")
        anomaly = pred.get("anomaly")

        if anomaly:
            summary = "Anomaly detected"
        elif risk_level == "high":
            summary = "High risk"
        elif risk_level == "medium":
            summary = "Medium risk"
        elif risk_level == "low":
            summary = "Stable"
        else:
            summary = "Forecast ready"

        return {
            "available": True,
            "status": pred.get("status"),
            "summary": summary,
            "model": pred.get("forecast_model_type"),
            "risk_level": risk_level,
            "risk_prob": pred.get("risk_prob"),
            "anomaly": anomaly,
            "items": items,
            "forecast_horizons": forecast_horizons,
        }