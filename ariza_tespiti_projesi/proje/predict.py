"""Kaydedilen modeli yükleyip (yeniden eğitmeden) tahmin yapar.

Kullanım:
  python predict.py '{"Temperature":50,"Vibration":0.8,"Pressure":3.5,"Motor_RPM":1400,"Current":10,"Working_Hours":8}'
"""
import json
import math
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

BASE = Path(__file__).resolve().parent

# Fiziksel olarak MÜMKÜN sınırlar (normal çalışma aralığı değil!).
# Arızalı ama mümkün değerler modele gider; imkânsız değerler reddedilir.
LIMITS = {"Temperature": (-50, 250), "Vibration": (0, 100), "Pressure": (0, 100),
          "Motor_RPM": (0, 10000), "Current": (0, 500), "Working_Hours": (0, 24)}


class InputError(ValueError):
    pass


def validate(record):
    if not isinstance(record, dict):
        raise InputError("Girdi bir JSON nesnesi olmalıdır.")
    errors = []
    values = {}
    for name, (lo, hi) in LIMITS.items():
        v = record.get(name)
        if v is None or v == "":
            errors.append(f"Eksik sensör bilgisi: {name}")
        elif isinstance(v, bool) or not isinstance(v, (int, float)):
            errors.append(f"{name} sayısal olmalıdır, gelen değer: {v!r}")
        elif not math.isfinite(v):
            errors.append(f"{name} sonlu bir sayı olmalıdır.")
        elif not lo <= v <= hi:
            errors.append(f"{name}={v} fiziksel sınırların dışında ({lo} ile {hi} arası olmalı).")
        else:
            values[name] = float(v)
    if errors:
        raise InputError("; ".join(errors))
    if all(x == 0 for x in values.values()):
        raise InputError("Tüm sensörler sıfır: makine kapalı veya sensör/bağlantı arızası olabilir.")
    return values


class AnomalyDetector:
    def __init__(self, folder=BASE):
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.model = keras.models.load_model(folder / "anomaly_model.keras")
        self.scaler = joblib.load(folder / "scaler.joblib")

    def errors(self, frame):
        X = self.scaler.transform(frame[self.config["features"]]).astype("float32")
        return np.mean((X - self.model.predict(X, verbose=0)) ** 2, axis=1)

    def predict(self, record):
        values = validate(record)   # fazla alanlar (not, arşiv vb.) yok sayılır
        error = float(self.errors(pd.DataFrame([values]))[0])
        thr = self.config["threshold"]
        return {"sonuc": "ANOMALİ" if error > thr else "NORMAL",
                "is_anomaly": int(error > thr), "hata": round(error, 6), "esik": round(thr, 6)}


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    try:
        record = json.loads(sys.argv[1])
        validate(record)
        print(json.dumps(AnomalyDetector().predict(record), ensure_ascii=False))
    except json.JSONDecodeError as e:
        print(f"HATA: Geçersiz JSON ({e.msg}).")
        sys.exit(1)
    except InputError as e:
        print(f"HATA: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
