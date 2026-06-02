# app/ml/trainer.py

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from xgboost import XGBRegressor

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False


class NodeMLTrainer:
    # Các giá trị dùng làm input hiện tại + lag
    VALUE_COLS = ["pm1", "pm25", "pm10", "co", "temp", "hum"]

    # Các giá trị muốn forecast
    TARGET_COLS = ["pm1", "pm25", "pm10", "co", "temp", "hum"]

    # t1 vẫn giữ riêng để dùng cho trend/risk/warning như cũ.
    # Các horizon này chỉ dùng để dự báo giá trị hiển thị thêm.
    FORECAST_HORIZONS = {
        "30m": 1,
        "60m": 2,
        "90m": 3,
        "120m": 4,
        "150m": 5,
        "180m": 6,
    }

    # Feature thời gian
    TIME_COLS = ["hour", "minute", "day_of_week", "dt_seconds", "is_gap"]

    def __init__(self, node_name: str, model_root: str = "app/ml/models_store"):
        self.node_name = node_name
        self.model_dir = Path(model_root) / node_name
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.state_path = self.model_dir / "train_state.json"

    def model_exists(self) -> bool:
        return (
            (self.model_dir / "forecast_model.pkl").exists()
            and (self.model_dir / "iso_model.pkl").exists()
            and (self.model_dir / "logistic_model.pkl").exists()
            and (self.model_dir / "scaler.pkl").exists()
            and (self.model_dir / "feature_columns.pkl").exists()
            and (self.model_dir / "target_columns.pkl").exists()
        )

    def load_state(self) -> dict:
        if not self.state_path.exists():
            return {}

        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def save_state(self, **kwargs):
        state = self.load_state()
        state.update(kwargs)
        state["updated_at"] = datetime.now(timezone.utc).isoformat()

        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

    def get_t1_target_names(self):
        return [f"{col}_t1" for col in self.TARGET_COLS]

    def get_horizon_target_names(self):
        names = []

        for horizon_name in self.FORECAST_HORIZONS.keys():
            for col in self.TARGET_COLS:
                names.append(f"{col}_{horizon_name}")

        return names

    def get_all_target_names(self):
        return self.get_t1_target_names() + self.get_horizon_target_names()

    def prepare_df(self, df: pd.DataFrame, max_gap_seconds: float = 60.0) -> pd.DataFrame:
        df = df.copy()

        if df.empty:
            return df

        # Nếu lấy từ history cũ mà chưa có ts_unix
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

        # Drop duplicate do logger ghi lại cùng packet
        if "seq" in df.columns and df["seq"].notna().any():
            df = df.drop_duplicates(subset=["seq"], keep="last")
        else:
            df = df.drop_duplicates(subset=["ts_unix"], keep="last")

        df = df.sort_values("ts_unix").reset_index(drop=True)

        # Nếu DB loader chưa tạo gap feature thì tạo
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

    def build_features(self, df: pd.DataFrame, lags: int = 5):
        df = self.prepare_df(df)

        lag_dict = {}

        # Tạo lag trong từng segment.
        # Không cho mẫu sau gap lấy lag từ mẫu trước gap.
        grouped = df.groupby("segment_id", group_keys=False)

        for lag in range(1, lags + 1):
            for col in self.VALUE_COLS:
                lag_dict[f"{col}_lag{lag}"] = grouped[col].shift(lag)

        lag_df = pd.DataFrame(lag_dict, index=df.index)

        base_cols = self.VALUE_COLS + self.TIME_COLS + ["segment_id"]
        df2 = pd.concat([df[base_cols], lag_df], axis=1)

        # Target phải nằm trong cùng segment.
        grouped2 = df2.groupby("segment_id", group_keys=False)

        # Target t1: giữ để dùng cho trend, risk, warning như cũ
        for col in self.TARGET_COLS:
            df2[f"{col}_t1"] = grouped2[col].shift(-1)

        # Target forecast nhiều mốc: chỉ dùng để hiển thị giá trị dự báo
        for horizon_name, step in self.FORECAST_HORIZONS.items():
            for col in self.TARGET_COLS:
                df2[f"{col}_{horizon_name}"] = grouped2[col].shift(-step)

        target_names = self.get_all_target_names()

        df2 = df2.dropna().reset_index(drop=True)

        X = df2.drop(columns=target_names + ["segment_id"])
        y = df2[target_names]

        return X, y, df2

    def calc_forecast_metrics(self, y_true, y_pred, target_names):
        """
        Tính MAE/RMSE cho từng output và trung bình toàn bộ output.
        """

        metrics = {}

        mae_list = []
        rmse_list = []

        for i, col in enumerate(target_names):
            mae = mean_absolute_error(y_true[:, i], y_pred[:, i])
            rmse = np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))

            metrics[col] = {
                "mae": float(mae),
                "rmse": float(rmse),
            }

            mae_list.append(mae)
            rmse_list.append(rmse)

        metrics["overall"] = {
            "mae": float(np.mean(mae_list)),
            "rmse": float(np.mean(rmse_list)),
        }

        return metrics

    def build_lstm_arrays_from_lag_features(self, X: pd.DataFrame, y: pd.DataFrame, lags: int):
        """
        Chuyển dữ liệu lag đang dùng cho XGBoost thành dạng sequence cho LSTM.

        XGBoost dùng dạng bảng: current, lag1, lag2, ..., lag5

        LSTM dùng dạng chuỗi: lag5 -> lag4 -> lag3 -> lag2 -> lag1 -> current
        """

        seq_rows = []

        for _, row in X.iterrows():
            steps = []

            # Đưa mẫu cũ nhất lên trước
            for lag in range(lags, 0, -1):
                steps.append([row[f"{col}_lag{lag}"] for col in self.VALUE_COLS])

            # Mẫu hiện tại
            steps.append([row[col] for col in self.VALUE_COLS])

            seq_rows.append(steps)

        X_seq = np.array(seq_rows, dtype=np.float32)
        y_arr = y.values.astype(np.float32)

        return X_seq, y_arr

    def train_lstm_model(self, X_train, X_test, y_train, y_test, lags: int, target_names):
        """
        Train LSTM.
        Nếu không có TensorFlow hoặc dữ liệu quá ít thì trả về None.
        """

        if not TENSORFLOW_AVAILABLE:
            return None

        # Dữ liệu quá ít thì LSTM rất dễ overfit
        if len(X_train) < 50:
            return None

        X_seq_train, y_arr_train = self.build_lstm_arrays_from_lag_features(
            X_train, y_train, lags
        )
        X_seq_test, y_arr_test = self.build_lstm_arrays_from_lag_features(
            X_test, y_test, lags
        )

        n_steps = X_seq_train.shape[1]
        n_features = X_seq_train.shape[2]

        x_scaler = StandardScaler()
        y_scaler = StandardScaler()

        X_train_flat = X_seq_train.reshape(-1, n_features)
        X_test_flat = X_seq_test.reshape(-1, n_features)

        X_train_scaled = x_scaler.fit_transform(X_train_flat)
        X_test_scaled = x_scaler.transform(X_test_flat)

        X_seq_train_scaled = X_train_scaled.reshape(-1, n_steps, n_features)
        X_seq_test_scaled = X_test_scaled.reshape(-1, n_steps, n_features)

        y_train_scaled = y_scaler.fit_transform(y_arr_train)

        from tensorflow.keras.layers import Input

        model = Sequential()
        model.add(Input(shape=(n_steps, n_features)))
        model.add(LSTM(32))
        model.add(Dropout(0.1))
        model.add(Dense(y_train.shape[1]))

        model.compile(
            optimizer="adam",
            loss="mae",
        )

        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        )

        batch_size = min(16, max(4, len(X_seq_train_scaled) // 4))

        model.fit(
            X_seq_train_scaled,
            y_train_scaled,
            validation_split=0.2,
            epochs=80,
            batch_size=batch_size,
            verbose=0,
            callbacks=[early_stop],
        )

        y_pred_scaled = model.predict(X_seq_test_scaled, verbose=0)
        y_pred = y_scaler.inverse_transform(y_pred_scaled)

        metrics = self.calc_forecast_metrics(
            y_true=y_arr_test,
            y_pred=y_pred,
            target_names=target_names,
        )

        return {
            "model": model,
            "x_scaler": x_scaler,
            "y_scaler": y_scaler,
            "y_pred": y_pred,
            "metrics": metrics,
        }

    def choose_best_model(self, xgb_metrics: dict, lstm_metrics: dict | None):
        """
        Chọn model theo MAE/RMSE.

        Ưu tiên:
        - Model có MAE thấp hơn.
        - RMSE dùng để kiểm tra lỗi lớn.
        - LSTM chỉ được chọn nếu thật sự tốt hơn rõ.
        """

        if lstm_metrics is None:
            return "xgboost"

        xgb_mae = xgb_metrics["overall"]["mae"]
        xgb_rmse = xgb_metrics["overall"]["rmse"]

        lstm_mae = lstm_metrics["overall"]["mae"]
        lstm_rmse = lstm_metrics["overall"]["rmse"]

        # Nếu LSTM tốt hơn cả MAE và RMSE thì chọn LSTM
        if lstm_mae < xgb_mae and lstm_rmse < xgb_rmse:
            return "lstm"

        # Nếu LSTM có MAE tốt hơn rõ rệt, chọn
        if lstm_mae < xgb_mae * 0.95:
            return "lstm"

        return "xgboost"

    def train(self, df: pd.DataFrame, lags: int = 5, skip_if_exists: bool = False):
        if skip_if_exists and self.model_exists():
            return {
                "status": "skipped",
                "reason": f"Model for {self.node_name} already exists",
                "model_dir": str(self.model_dir),
            }

        X, y, full_df = self.build_features(df, lags=lags)

        target_names = list(y.columns)
        t1_target_names = self.get_t1_target_names()

        # 60 raw samples với lag=5 thường còn khoảng 54 feature rows.
        # Nếu gap nhiều thì có thể còn ít hơn.
        if len(X) < 20:
            raise ValueError(
                f"Not enough data to train after lagging. "
                f"Feature rows={len(X)}, need at least 20."
            )

        split = int(len(X) * 0.8)

        if split <= 0 or split >= len(X):
            raise ValueError("Invalid train/test split. Need more valid feature rows.")

        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        # Ít mẫu thì giảm model size để train nhanh
        if len(X_train) < 200:
            n_estimators = 80
            max_depth = 3
        else:
            n_estimators = 150
            max_depth = 4

        # ===================== XGBOOST FORECAST =====================

        forecast_model = MultiOutputRegressor(
            XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=0.05,
                random_state=42,
                objective="reg:squarederror",
                n_jobs=-1,
            )
        )

        forecast_model.fit(X_train, y_train)
        xgb_pred = forecast_model.predict(X_test)

        xgb_metrics = self.calc_forecast_metrics(
            y_true=y_test.values,
            y_pred=xgb_pred,
            target_names=target_names,
        )

        # ===================== LSTM FORECAST =====================

        lstm_result = self.train_lstm_model(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            lags=lags,
            target_names=target_names,
        )

        if lstm_result is not None:
            lstm_metrics = lstm_result["metrics"]
        else:
            lstm_metrics = None

        # ===================== AUTO SELECT BEST MODEL =====================

        selected_model = self.choose_best_model(
            xgb_metrics=xgb_metrics,
            lstm_metrics=lstm_metrics,
        )

        if selected_model == "lstm":
            y_pred = lstm_result["y_pred"]
            metrics = lstm_metrics
        else:
            y_pred = xgb_pred
            metrics = xgb_metrics

        # ===================== ANOMALY CHỈ DÙNG T1 =====================
        # Các output 30m -> 180m chỉ để forecast giá trị hiển thị,
        # không đưa vào residual anomaly/risk/warning.

        t1_indices = [target_names.index(col) for col in t1_target_names]

        y_test_t1 = y_test[t1_target_names].values
        y_pred_t1 = y_pred[:, t1_indices]

        residual = np.abs(y_test_t1 - y_pred_t1)
        residual_score = np.linalg.norm(residual, axis=1)

        threshold = np.percentile(residual_score, 95)
        residual_anomaly = residual_score > threshold

        # Isolation Forest anomaly vẫn dùng input feature hiện tại + lag như cũ
        iso = IsolationForest(
            contamination=0.02,
            random_state=42,
        )
        iso.fit(X_train)

        iso_pred = iso.predict(X_test)
        iso_anomaly = iso_pred == -1

        final_anomaly = residual_anomaly | iso_anomaly

        # Risk label vẫn chỉ dựa trên t1 như cũ
        pm1_next = y_test["pm1_t1"].values
        pm25_next = y_test["pm25_t1"].values
        pm10_next = y_test["pm10_t1"].values
        co_next = y_test["co_t1"].values
        temp_next = y_test["temp_t1"].values
        hum_next = y_test["hum_t1"].values

        risk_label = (
            (pm25_next > 75)
            | (pm10_next > 150)
            | (co_next > 80)
            | (temp_next > 45)
            | (hum_next > 85)
        ).astype(int)

        X_log = X_test.copy()
        X_log["residual_score"] = residual_score
        X_log["anomaly_flag"] = final_anomaly.astype(int)

        scaler = StandardScaler()
        X_log_scaled = scaler.fit_transform(X_log)

        unique_classes = np.unique(risk_label)

        if len(unique_classes) < 2:
            print(
                f"[ML:{self.node_name}] Only one risk class found: "
                f"{unique_classes[0]}. Skip logistic model."
            )
            log_model = None
        else:
            log_model = LogisticRegression(max_iter=1000)
            log_model.fit(X_log_scaled, risk_label)

        feature_columns = list(X.columns)
        logistic_columns = list(X_log.columns)

        # Luôn lưu XGBoost để fallback
        with open(self.model_dir / "forecast_model.pkl", "wb") as f:
            pickle.dump(forecast_model, f)

        # Lưu loại model được chọn
        with open(self.model_dir / "forecast_model_type.pkl", "wb") as f:
            pickle.dump(selected_model, f)

        # Nếu LSTM train được thì lưu thêm model LSTM và scaler
        if lstm_result is not None:
            lstm_result["model"].save(self.model_dir / "lstm_model.keras")

            with open(self.model_dir / "lstm_x_scaler.pkl", "wb") as f:
                pickle.dump(lstm_result["x_scaler"], f)

            with open(self.model_dir / "lstm_y_scaler.pkl", "wb") as f:
                pickle.dump(lstm_result["y_scaler"], f)

        with open(self.model_dir / "iso_model.pkl", "wb") as f:
            pickle.dump(iso, f)

        with open(self.model_dir / "logistic_model.pkl", "wb") as f:
            pickle.dump(log_model, f)

        with open(self.model_dir / "scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)

        with open(self.model_dir / "feature_columns.pkl", "wb") as f:
            pickle.dump(feature_columns, f)

        # Quan trọng: phải lưu đúng toàn bộ target thật của model.
        # Không được lưu self.TARGET_COLS vì model bây giờ có nhiều output hơn 6 cột.
        with open(self.model_dir / "target_columns.pkl", "wb") as f:
            pickle.dump(target_names, f)

        with open(self.model_dir / "logistic_columns.pkl", "wb") as f:
            pickle.dump(logistic_columns, f)

        with open(self.model_dir / "forecast_horizons.pkl", "wb") as f:
            pickle.dump(self.FORECAST_HORIZONS, f)

        return {
            "status": "trained",
            "node": self.node_name,
            "model_dir": str(self.model_dir),

            "selected_model": selected_model,
            "metrics": metrics,
            "xgb_metrics": xgb_metrics,
            "lstm_metrics": lstm_metrics,

            "raw_samples": int(len(df)),
            "feature_rows": int(len(X)),
            "samples_train": int(len(X_train)),
            "samples_test": int(len(X_test)),
            "target_count": int(len(target_names)),
            "target_columns": target_names,
            "anomaly_count": int(np.sum(final_anomaly)),
            "n_estimators": n_estimators,
            "max_depth": max_depth,
        }
