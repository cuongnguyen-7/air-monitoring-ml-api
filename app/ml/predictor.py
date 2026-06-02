# app/ml/predictor.py

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tensorflow.keras.models import load_model
    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False


class NodeMLPredictor:
    VALUE_COLS = ["pm1", "pm25", "pm10", "co", "temp", "hum"]
    TIME_COLS = ["hour", "minute", "day_of_week", "dt_seconds", "is_gap"]

    def __init__(self, node_name: str, model_root: str = "app/ml/models_store"):
        self.node_name = node_name
        self.model_dir = Path(model_root) / node_name
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def get_forecast_model_type(self) -> str:
        model_type = self.load_pickle("forecast_model_type.pkl")

        if model_type is None:
            return "xgboost"

        return str(model_type)

    def get_target_columns(self):
        target_columns = self.load_pickle("target_columns.pkl")

        if target_columns is None:
            target_columns = [f"{col}_t1" for col in self.VALUE_COLS]

        target_columns = list(target_columns)

        # Hỗ trợ model cũ nếu target_columns.pkl đang lưu ["pm1", "pm25", ...]
        old_format = all("_" not in str(col) for col in target_columns)

        if old_format:
            target_columns = [f"{col}_t1" for col in target_columns]

        return target_columns

    def build_lstm_predict_input(self, df: pd.DataFrame, lags: int = 5):
        """
        Tạo input cho LSTM:
        lag5 -> lag4 -> lag3 -> lag2 -> lag1 -> current
        """

        df = self.prepare_df(df)

        if df.empty:
            raise ValueError("No data to predict.")

        latest_segment_id = df["segment_id"].iloc[-1]
        seg = df[df["segment_id"] == latest_segment_id].copy()

        if len(seg) < lags + 1:
            raise ValueError(
                f"Need at least {lags + 1} fresh rows inside latest continuous segment. "
                f"Current segment rows={len(seg)}."
            )

        latest = seg.iloc[-(lags + 1):].reset_index(drop=True)

        steps = []

        for _, row in latest.iterrows():
            steps.append([row[col] for col in self.VALUE_COLS])

        X_seq = np.array([steps], dtype=np.float32)

        x_scaler = self.load_pickle("lstm_x_scaler.pkl")

        if x_scaler is not None:
            n_steps = X_seq.shape[1]
            n_features = X_seq.shape[2]

            X_flat = X_seq.reshape(-1, n_features)
            X_scaled = x_scaler.transform(X_flat)
            X_seq = X_scaled.reshape(1, n_steps, n_features)

        return X_seq

    def model_exists(self) -> bool:
        if not (
            (self.model_dir / "feature_columns.pkl").exists()
            and (self.model_dir / "target_columns.pkl").exists()
        ):
            return False

        model_type = self.get_forecast_model_type()

        if model_type == "lstm":
            return (
                (self.model_dir / "lstm_model.keras").exists()
                and (self.model_dir / "lstm_x_scaler.pkl").exists()
                and (self.model_dir / "lstm_y_scaler.pkl").exists()
            )

        return (self.model_dir / "forecast_model.pkl").exists()

    def full_model_exists(self) -> bool:
        return (
            (self.model_dir / "forecast_model.pkl").exists()
            and (self.model_dir / "iso_model.pkl").exists()
            and (self.model_dir / "scaler.pkl").exists()
            and (self.model_dir / "logistic_model.pkl").exists()
            and (self.model_dir / "feature_columns.pkl").exists()
            and (self.model_dir / "target_columns.pkl").exists()
        )

    def load_pickle(self, filename: str):
        path = self.model_dir / filename

        if not path.exists():
            return None

        with open(path, "rb") as f:
            return pickle.load(f)

    def prepare_df(self, df: pd.DataFrame, max_gap_seconds: float = 60.0) -> pd.DataFrame:
        df = df.copy()

        if df.empty:
            return df

        if "ts_unix" not in df.columns:
            if "timestamp" in df.columns:
                df["ts_unix"] = df["timestamp"]
            else:
                df["ts_unix"] = np.arange(len(df), dtype=float)

        if "update_flag" in df.columns:
            df = df[df["update_flag"] == 1].copy()

        required = self.VALUE_COLS + ["ts_unix"]

        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing column: {col}")

        for col in required:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=required).copy()

        if df.empty:
            raise ValueError("No valid samples after cleaning.")

        df = df.sort_values("ts_unix").reset_index(drop=True)

        if "seq" in df.columns and df["seq"].notna().any():
            df = df.drop_duplicates(subset=["seq"], keep="last")
        else:
            df = df.drop_duplicates(subset=["ts_unix"], keep="last")

        df = df.sort_values("ts_unix").reset_index(drop=True)

        if "dt_seconds" not in df.columns:
            df["dt_seconds"] = df["ts_unix"].diff().fillna(0.0)
            df["is_gap"] = (
                (df["dt_seconds"] > max_gap_seconds)
                | (df["dt_seconds"] < 0)
            ).astype(int)
            df["segment_id"] = df["is_gap"].cumsum()
            df["dt_seconds"] = df["dt_seconds"].clip(lower=0.0)

        if "segment_id" not in df.columns:
            df["segment_id"] = 0

        if "hour" not in df.columns:
            time_local = pd.to_datetime(
                df["ts_unix"],
                unit="s",
                utc=True,
                errors="coerce",
            ).dt.tz_convert("Asia/Ho_Chi_Minh")

            df["hour"] = time_local.dt.hour.fillna(0).astype(int)
            df["minute"] = time_local.dt.minute.fillna(0).astype(int)
            df["day_of_week"] = time_local.dt.dayofweek.fillna(0).astype(int)

        for col in self.TIME_COLS:
            if col not in df.columns:
                df[col] = 0.0

        return df.reset_index(drop=True)

    def build_predict_input(self, df: pd.DataFrame, lags: int = 5) -> pd.DataFrame:
        df = self.prepare_df(df)

        if df.empty:
            raise ValueError("No data to predict.")

        latest_segment_id = df["segment_id"].iloc[-1]
        seg = df[df["segment_id"] == latest_segment_id].copy()

        if len(seg) < lags + 1:
            raise ValueError(
                f"Need at least {lags + 1} fresh rows inside latest continuous segment. "
                f"Current segment rows={len(seg)}."
            )

        latest = seg.iloc[-(lags + 1):].reset_index(drop=True)
        current = latest.iloc[-1]

        row = {}

        for col in self.VALUE_COLS:
            row[col] = current[col]

        for col in self.TIME_COLS:
            row[col] = current.get(col, 0.0)

        for lag in range(1, lags + 1):
            src = latest.iloc[-1 - lag]

            for col in self.VALUE_COLS:
                row[f"{col}_lag{lag}"] = src[col]

        X_pred = pd.DataFrame([row])

        feature_columns = self.load_pickle("feature_columns.pkl")

        if feature_columns is not None:
            for col in feature_columns:
                if col not in X_pred.columns:
                    X_pred[col] = 0.0

            X_pred = X_pred[feature_columns]

        return X_pred

    def predict_next(self, df: pd.DataFrame, lags: int = 5):
        if not self.model_exists():
            return {
                "status": "no_model",
                "node": self.node_name,
                "message": "Forecast model not found",
            }

        model_type = self.get_forecast_model_type()
        target_columns = self.get_target_columns()

        try:
            if model_type == "lstm":
                if not TENSORFLOW_AVAILABLE:
                    return {
                        "status": "tensorflow_missing",
                        "node": self.node_name,
                        "message": "Selected model is LSTM but TensorFlow is not installed.",
                    }

                X_pred = self.build_lstm_predict_input(df, lags=lags)

                lstm_model = load_model(self.model_dir / "lstm_model.keras")
                y_scaler = self.load_pickle("lstm_y_scaler.pkl")

                y_pred_scaled = lstm_model.predict(X_pred, verbose=0)

                if y_scaler is not None:
                    y_pred = y_scaler.inverse_transform(y_pred_scaled)
                else:
                    y_pred = y_pred_scaled

            else:
                X_pred = self.build_predict_input(df, lags=lags)

                forecast_model = self.load_pickle("forecast_model.pkl")
                y_pred = forecast_model.predict(X_pred)

        except ValueError as e:
            return {
                "status": "not_enough",
                "node": self.node_name,
                "message": str(e),
            }

        result = {
            "status": "predict",
            "node": self.node_name,
            "forecast_model_type": model_type,
        }

        if y_pred.ndim == 1:
            y_pred = y_pred.reshape(1, -1)

        if y_pred.shape[1] != len(target_columns):
            return {
                "status": "model_mismatch",
                "node": self.node_name,
                "message": (
                    f"Model output has {y_pred.shape[1]} columns, "
                    f"but target_columns has {len(target_columns)}. "
                    "Delete old model and retrain."
                ),
            }

        for i, col in enumerate(target_columns):
            # col đã có dạng pm25_t1, pm25_30m, pm25_60m, ...
            # nên key output sẽ là pm25_t1_pred, pm25_30m_pred, ...
            result[f"{col}_pred"] = round(float(y_pred[0][i]), 2)

        return result

    def predict_full(self, df: pd.DataFrame, lags: int = 5):
        base = self.predict_next(df, lags=lags)

        if base["status"] != "predict":
            return base

        X_pred = self.build_predict_input(df, lags=lags)

        iso_model = self.load_pickle("iso_model.pkl")

        anomaly = None

        if iso_model is not None:
            anomaly = bool(iso_model.predict(X_pred)[0] == -1)

        # Risk/trend/warning vẫn chỉ dùng t1 như cũ.
        # Các key *_30m_pred -> *_180m_pred chỉ để hiển thị forecast, không dùng ở đây.
        pm25_pred = base.get("pm25_t1_pred", 0)
        pm10_pred = base.get("pm10_t1_pred", 0)
        co_pred = base.get("co_t1_pred", 0)
        temp_pred = base.get("temp_t1_pred", 0)
        hum_pred = base.get("hum_t1_pred", 0)

        if (
            pm25_pred > 75
            or pm10_pred > 150
            or co_pred > 20
            or temp_pred > 45
            or hum_pred > 85
        ):
            risk_level = "high"
            risk_prob = 0.90

        elif (
            pm25_pred > 55
            or pm10_pred > 100
            or co_pred > 30
            or temp_pred > 38
            or hum_pred > 80
        ):
            risk_level = "medium"
            risk_prob = 0.60

        else:
            risk_level = "low"
            risk_prob = 0.20

        if anomaly is True and risk_level == "low":
            risk_level = "medium"
            risk_prob = 0.55

        base.update({
            "status": "full_predict",
            "anomaly": anomaly,
            "risk_prob": risk_prob,
            "risk_level": risk_level,
        })

        return base
