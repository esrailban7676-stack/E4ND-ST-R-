import os
import json
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras


class AnomalyPredictor:
    def __init__(self, model_path="anomaly_model.keras", scaler_path="scaler.joblib", config_path="config.json"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model dosyasi bulunamadi: {model_path}")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Olceklendirme dosyasi bulunamadi: {scaler_path}")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Yapilandirma dosyasi bulunamadi: {config_path}")

        self.model = keras.models.load_model(model_path)
        self.scaler = joblib.load(scaler_path)
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.threshold = float(self.config["threshold"])
        self.sensor_cols = self.config["sensor_columns"]

    def validate_and_extract(self, record: dict) -> np.ndarray:
        """Girdiyi dogrular, metin/ID alanlarini filtreler ve 6 sensor degerini cikarir."""
        if not isinstance(record, dict):
            raise ValueError("HATA: Girdi verisi sozluk (dict) formatinda olmalidir.")

        values = []
        for col in self.sensor_cols:
            if col not in record or record[col] is None or (isinstance(record[col], float) and np.isnan(record[col])):
                raise ValueError(f"HATA: Eksik sensor bilgisi -> '{col}' alani bos veya eksik olamaz.")

            raw_val = record[col]
            if isinstance(raw_val, bool):
                raise ValueError(f"HATA: '{col}' alani sayisal olmalidir, mantiksal deger girilemez.")

            try:
                num_val = float(raw_val)
            except (ValueError, TypeError):
                raise ValueError(f"HATA: Sayisal sensor alanina metin/gecersiz veri girildi -> {col}='{raw_val}'")

            if np.isnan(num_val) or np.isinf(num_val):
                raise ValueError(f"HATA: '{col}' alani gecersiz sayisal deger (NaN/Inf) iceriyor.")

            if num_val < 0:
                raise ValueError(f"HATA: Negatif sensor degeri girilemez -> {col}={num_val}")

            values.append(num_val)

        arr = np.array(values, dtype=float)
        if np.all(arr == 0):
            raise ValueError("HATA: Sensor degerlerinin tamami sifir olamaz (olasi sensor/iletisim kopuklugu).")

        return arr.reshape(1, -1)

    def predict_single(self, record: dict) -> dict:
        """Egitim yapmadan kaydedilmis model uzerinden tekil tahmin uretir."""
        try:
            X_raw = self.validate_and_extract(record)
            X_scaled = self.scaler.transform(X_raw)
            reconstructed = self.model.predict(X_scaled, verbose=0)
            mse_error = float(np.mean(np.square(X_scaled - reconstructed), axis=1)[0])
            is_anomaly = int(mse_error > self.threshold)
            return {
                "status": "OK",
                "reconstruction_error": round(mse_error, 6),
                "threshold": round(self.threshold, 6),
                "is_anomaly": is_anomaly,
                "label": "ANOMALI (Ariza Riski)" if is_anomaly == 1 else "NORMAL"
            }
        except ValueError as err:
            return {
                "status": "ERROR",
                "error_message": str(err)
            }


def run_validation_tests():
    predictor = AnomalyPredictor()
    print("=" * 75)
    print(f"Yuklenen Model: {predictor.config['best_model_name']} | Esik Degeri: {predictor.threshold:.6f}")
    print("=" * 75)

    test_cases = [
        ("1. Normal Calisma Degerleri", {
            "Temperature": 48.5, "Vibration": 0.65, "Pressure": 3.4,
            "Motor_RPM": 1380, "Current": 9.8, "Working_Hours": 8.0
        }),
        ("2. Asiri Sicaklik", {
            "Temperature": 96.0, "Vibration": 0.85, "Pressure": 3.6,
            "Motor_RPM": 1450, "Current": 11.2, "Working_Hours": 14.0
        }),
        ("3. Yuksek Titresim", {
            "Temperature": 54.0, "Vibration": 4.2, "Pressure": 3.2,
            "Motor_RPM": 1420, "Current": 10.5, "Working_Hours": 12.0
        }),
        ("4. Negatif Motor Devri", {
            "Temperature": 50.0, "Vibration": 0.7, "Pressure": 3.5,
            "Motor_RPM": -1200, "Current": 10.0, "Working_Hours": 6.0
        }),
        ("5. Eksik Sensor Bilgisi (Pressure eksik)", {
            "Temperature": 50.0, "Vibration": 0.7,
            "Motor_RPM": 1400, "Current": 10.0, "Working_Hours": 6.0
        }),
        ("6. Sayisal Sensor Alanina Metin Girilmesi", {
            "Temperature": "yuksek_isi", "Vibration": 0.7, "Pressure": 3.5,
            "Motor_RPM": 1400, "Current": 10.0, "Working_Hours": 6.0
        }),
        ("7. Sensor Degerlerinin Tamaminin Sifir Olmasi", {
            "Temperature": 0, "Vibration": 0, "Pressure": 0,
            "Motor_RPM": 0, "Current": 0, "Working_Hours": 0
        }),
        ("8a. Makine 1 (Ayni Sensor + Bakim/Arsiv Notu A-101)", {
            "Machine_ID": "MCH-01",
            "Temperature": 51.0, "Vibration": 0.72, "Pressure": 3.5,
            "Motor_RPM": 1410, "Current": 10.1, "Working_Hours": 9.0,
            "Maintenance_Note": "Agir ariza gecmisi mevcut.",
            "Archived_Task": "A-101: Motor titresimi yukseldi."
        }),
        ("8b. Makine 2 (Ayni Sensor + Farkli Bakim/Arsiv Notu A-108)", {
            "Machine_ID": "MCH-09",
            "Temperature": 51.0, "Vibration": 0.72, "Pressure": 3.5,
            "Motor_RPM": 1410, "Current": 10.1, "Working_Hours": 9.0,
            "Maintenance_Note": "Yeni bakimdan cikti, sorunsuz.",
            "Archived_Task": "A-108: Haftalik yemek menusu."
        }),
    ]

    results_map = {}
    for title, payload in test_cases:
        out = predictor.predict_single(payload)
        results_map[title] = out
        print(f"\n[TEST] {title}")
        if out["status"] == "OK":
            print(f"  -> Sonuc: {out['label']} | Hata (MSE): {out['reconstruction_error']} | Esik: {out['threshold']}")
        else:
            print(f"  -> Kontrollu Hata Yakalandi: {out['error_message']}")

    r1 = results_map["8a. Makine 1 (Ayni Sensor + Bakim/Arsiv Notu A-101)"]
    r2 = results_map["8b. Makine 2 (Ayni Sensor + Farkli Bakim/Arsiv Notu A-108)"]
    print("\n" + "-" * 75)
    print("[KARSILASTIRMA] Senaryo 8a vs 8b:")
    print(f"  Makine 1 Hata: {r1['reconstruction_error']} ({r1['label']})")
    print(f"  Makine 2 Hata: {r2['reconstruction_error']} ({r2['label']})")
    print(f"  Fark Var mi?: {r1['reconstruction_error'] != r2['reconstruction_error']} (Model yalnizca 6 sayisal sensor ozelligini kullandigi icin sonuclar birebir aynidir.)")


if __name__ == "__main__":
    run_validation_tests()
