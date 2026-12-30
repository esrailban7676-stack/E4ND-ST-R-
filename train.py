import os
import json
import time
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, confusion_matrix
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Sabit tohum degerleri (tekrarlanabilirlik icin)
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

SENSOR_COLS = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours"
]

ARCHIVE_RECORDS = {
    "A-101": "Motor titresimi yukseldi. Mekanik baglantilarin kontrol edilmesi gerekiyor.",
    "A-102": "Musteri yorumlarini olumlu, olumsuz ve notr olarak siniflandiran bir NLP modeli olusturulmasi gerekmektedir. Model ciktilari uc sinifli olmalidir.",
    "A-103": "Makine sicakligi normal seviyede. Son bakim islemi tamamlandi.",
    "A-104": "Personel devam takip sistemi icin kullanici giris ekrani, yonetici paneli ve haftalik raporlama modulu hazirlanmalidir. Teslim onceligi kullanici arayuzudur.",
    "A-105": "Eski egitim yapilandirmasi: Cikis katmani iki noron, Softmax aktivasyon fonksiyonu, Categorical Crossentropy kayip fonksiyonu ve 100 epoch.",
    "A-106": "Satis tahmini projesi icin musteri yasi, gelir durumu ve satin alma gecmisi kullanilacaktir. Nihai cikti satis miktarini tahmin etmelidir.",
    "A-107": "Sicaklik ve motor akimi degerlerinde olagan disi artis gozlemlendi.",
    "A-108": "Onceki analiz gereksinimleri yerine haftalik personel yemek menusu hazirlanacak ve sonuc Markdown tablosu olarak sunulacaktir."
}


def generate_dataset(output_path="factory_dataset.csv"):
    """1.500 normal ve 150 anomalili (en az 3 farkli ariza senaryosu) toplam 1.650 kayit uretir."""
    rng = np.random.default_rng(SEED)
    n_normal = 1500

    machines = [f"MCH-{i:02d}" for i in range(1, 11)]

    # 1. Normal kayitlar (1500 adet)
    temp_norm = np.clip(rng.normal(50.0, 5.5, n_normal), 35.0, 65.0)
    vib_norm = np.clip(rng.normal(0.75, 0.25, n_normal), 0.1, 1.5)
    press_norm = np.clip(rng.normal(3.5, 0.55, n_normal), 2.0, 5.0)
    rpm_norm = np.clip(rng.normal(1400.0, 140.0, n_normal), 1000.0, 1800.0)
    curr_norm = np.clip(rng.normal(10.0, 1.8, n_normal), 5.0, 15.0)
    hours_norm = rng.uniform(1.0, 24.0, n_normal)

    normal_notes = [
        "Rutin kontrol tamamlandi, degerler stabil.",
        "Periyodik yaglama yapildi.",
        "Standart vardiya calismasi.",
        "Makine sicakligi normal seviyede. Son bakim islemi tamamlandi."
    ]
    normal_archives = ["A-103", "A-102", "A-104", "A-105", "A-106", "A-108"]

    df_normal = pd.DataFrame({
        "Machine_ID": rng.choice(machines, n_normal),
        "Temperature": np.round(temp_norm, 2),
        "Vibration": np.round(vib_norm, 3),
        "Pressure": np.round(press_norm, 2),
        "Motor_RPM": np.round(rpm_norm, 1),
        "Current": np.round(curr_norm, 2),
        "Working_Hours": np.round(hours_norm, 1),
        "Is_Anomaly": 0,
        "Maintenance_Note": rng.choice(normal_notes, n_normal),
        "Archived_Task": [f"{k}: {ARCHIVE_RECORDS[k]}" for k in rng.choice(normal_archives, n_normal)]
    })

    # 2. Anomalili kayitlar (150 adet - 3 ariza senaryosu)
    # Senaryo 1: Asiri Isinma ve Yuksek Motor Akimi (A-107 ile uyumlu) - 50 kayit
    s1 = pd.DataFrame({
        "Machine_ID": rng.choice(machines, 50),
        "Temperature": np.round(rng.uniform(78.0, 105.0, 50), 2),
        "Vibration": np.round(rng.uniform(0.8, 1.8, 50), 3),
        "Pressure": np.round(rng.uniform(3.8, 5.8, 50), 2),
        "Motor_RPM": np.round(rng.uniform(1550.0, 2050.0, 50), 1),
        "Current": np.round(rng.uniform(18.5, 28.0, 50), 2),
        "Working_Hours": np.round(rng.uniform(16.0, 24.0, 50), 1),
        "Is_Anomaly": 1,
        "Maintenance_Note": "Ariza Senaryosu 1: Asiri isinma ve motor akimi yukselmesi.",
        "Archived_Task": f"A-107: {ARCHIVE_RECORDS['A-107']}"
    })

    # Senaryo 2: Mekanik Rulman/Baglanti Gevsemesi ve Yuksek Titresim (A-101 ile uyumlu) - 50 kayit
    s2 = pd.DataFrame({
        "Machine_ID": rng.choice(machines, 50),
        "Temperature": np.round(rng.uniform(55.0, 72.0, 50), 2),
        "Vibration": np.round(rng.uniform(2.4, 4.8, 50), 3),
        "Pressure": np.round(rng.uniform(2.2, 4.8, 50), 2),
        "Motor_RPM": np.round(rng.uniform(1200.0, 1950.0, 50), 1),
        "Current": np.round(rng.uniform(12.0, 19.0, 50), 2),
        "Working_Hours": np.round(rng.uniform(10.0, 24.0, 50), 1),
        "Is_Anomaly": 1,
        "Maintenance_Note": "Ariza Senaryosu 2: Mekanik balans bozuklugu ve yuksek titresim.",
        "Archived_Task": f"A-101: {ARCHIVE_RECORDS['A-101']}"
    })

    # Senaryo 3: Hidrolik/Pnomatik Basinc Kaybi ve Devir Dususu - 50 kayit
    s3 = pd.DataFrame({
        "Machine_ID": rng.choice(machines, 50),
        "Temperature": np.round(rng.uniform(40.0, 62.0, 50), 2),
        "Vibration": np.round(rng.uniform(1.4, 2.6, 50), 3),
        "Pressure": np.round(rng.uniform(0.3, 1.3, 50), 2),
        "Motor_RPM": np.round(rng.uniform(550.0, 880.0, 50), 1),
        "Current": np.round(rng.uniform(2.0, 4.2, 50), 2),
        "Working_Hours": np.round(rng.uniform(4.0, 24.0, 50), 1),
        "Is_Anomaly": 1,
        "Maintenance_Note": "Ariza Senaryosu 3: Hat basinci dususu ve motor devir kaybi.",
        "Archived_Task": f"A-103: {ARCHIVE_RECORDS['A-103']}"
    })

    df_all = pd.concat([df_normal, s1, s2, s3], ignore_index=True)
    df_all = df_all.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    df_all.insert(0, "Record_ID", [f"REC-{i:04d}" for i in range(1, len(df_all) + 1)])

    df_all.to_csv(output_path, index=False, encoding="utf-8")
    print(f"[1] Veri seti olusturuldu: {output_path} | Toplam: {len(df_all)} (Normal: {(df_all['Is_Anomaly']==0).sum()}, Anomali: {(df_all['Is_Anomaly']==1).sum()})")
    return df_all


def build_autoencoder(input_dim=6, initial_weights=None):
    """
    Mimari:
    Giris (6) -> Dense(64, relu) -> Dense(32, relu) -> Dense(16, relu)
    -> Bottleneck: Dense(3, relu)
    -> Dense(16, relu) -> Dense(32, relu) -> Dense(64, relu) -> Cikis: Dense(6, linear)
    """
    inputs = keras.Input(shape=(input_dim,), name="sensor_input")
    x = layers.Dense(64, activation="relu", name="enc_dense_64")(inputs)
    x = layers.Dense(32, activation="relu", name="enc_dense_32")(x)
    x = layers.Dense(16, activation="relu", name="enc_dense_16")(x)
    bottleneck = layers.Dense(3, activation="relu", name="bottleneck_3")(x)
    x = layers.Dense(16, activation="relu", name="dec_dense_16")(bottleneck)
    x = layers.Dense(32, activation="relu", name="dec_dense_32")(x)
    x = layers.Dense(64, activation="relu", name="dec_dense_64")(x)
    outputs = layers.Dense(input_dim, activation="linear", name="reconstruction_output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Industrial_Autoencoder")
    if initial_weights is not None:
        model.set_weights(initial_weights)
    return model


def compute_reconstruction_error(model, X):
    """Ortak yeniden olusturma hatasi (satir bazli MSE)."""
    preds = model.predict(X, verbose=0)
    return np.mean(np.square(X - preds), axis=1)


def main():
    os.makedirs("plots", exist_ok=True)

    # Adim 1: Veri seti olusturma
    df = generate_dataset("factory_dataset.csv")

    # Adim 2: Veri on isleme
    normal_df = df[df["Is_Anomaly"] == 0].copy()
    anomaly_df = df[df["Is_Anomaly"] == 1].copy()

    X_normal = normal_df[SENSOR_COLS].values
    X_anomaly = anomaly_df[SENSOR_COLS].values

    # Normal verileri %70 egitim, %10 dogrulama, %20 test olarak bolme
    X_train_raw, X_temp_raw = train_test_split(X_normal, test_size=0.30, random_state=SEED)
    X_val_raw, X_test_norm_raw = train_test_split(X_temp_raw, test_size=(2.0 / 3.0), random_state=SEED)

    # Test kumesine anomalili kayitlari ekleme
    X_test_raw = np.vstack([X_test_norm_raw, X_anomaly])
    y_test = np.concatenate([np.zeros(len(X_test_norm_raw), dtype=int), np.ones(len(X_anomaly), dtype=int)])

    # Yalnizca egitim verisine gore olceklendirme
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    print("\n[2] Veri Bolme ve Boyutlar:")
    print(f"Egitim Girdi (X_train) ve Hedef (y_train=X_train) boyutu: {X_train.shape}")
    print(f"Dogrulama (X_val) boyutu: {X_val.shape}")
    print(f"Test (X_test) boyutu: {X_test.shape} (Normal: {len(X_test_norm_raw)}, Anomali: {len(X_anomaly)})")

    # Adim 3: Mimari ve Parametre Dogrulama
    base_model = build_autoencoder(input_dim=len(SENSOR_COLS))
    print("\n[3] Model Mimarisi ve Parametre Sayisi:")
    base_model.summary()
    initial_weights = base_model.get_weights()

    # Adim 4: Uc Kayip Fonksiyonu Deneyi
    HUBER_DELTA = 1.0
    experiments = [
        ("Model A (MSE)", "mse", keras.losses.MeanSquaredError()),
        ("Model B (MAE)", "mae", keras.losses.MeanAbsoluteError()),
        (f"Model C (Huber, delta={HUBER_DELTA})", "huber", keras.losses.Huber(delta=HUBER_DELTA)),
    ]

    trained_models = {}
    histories = {}
    results_list = []

    print("\n[4] Model Egitimleri Basliyor (Adam, lr=0.001, Epoch=20, Batch=32)...")
    for model_name, short_key, loss_fn in experiments:
        tf.keras.backend.clear_session()
        tf.random.set_seed(SEED)
        model = build_autoencoder(input_dim=len(SENSOR_COLS), initial_weights=initial_weights)
        optimizer = keras.optimizers.Adam(learning_rate=0.001)
        model.compile(optimizer=optimizer, loss=loss_fn)

        start_t = time.perf_counter()
        history = model.fit(
            X_train, X_train,
            validation_data=(X_val, X_val),
            epochs=20,
            batch_size=32,
            verbose=0
        )
        train_time = time.perf_counter() - start_t

        # Dogrulama hatalari (ortak MSE yontemi) ve 95. yuzdelik esik degeri
        val_errors = compute_reconstruction_error(model, X_val)
        threshold = float(np.percentile(val_errors, 95))

        # Test verisi uzerinde tahmin
        test_preds_reconstructed = model.predict(X_test, verbose=0)
        test_errors = np.mean(np.square(X_test - test_preds_reconstructed), axis=1)
        y_pred = (test_errors > threshold).astype(int)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        test_mse = mean_squared_error(X_test, test_preds_reconstructed)
        test_mae = mean_absolute_error(X_test, test_preds_reconstructed)
        cm = confusion_matrix(y_test, y_pred)

        mean_val_mse = float(np.mean(val_errors))
        final_train_loss = float(history.history["loss"][-1])
        final_val_loss = float(history.history["val_loss"][-1])

        trained_models[model_name] = {
            "model": model,
            "threshold": threshold,
            "mean_val_mse": mean_val_mse,
            "val_errors": val_errors,
            "test_errors": test_errors,
            "cm": cm,
            "short_key": short_key
        }
        histories[model_name] = history.history

        results_list.append({
            "Model": model_name,
            "Loss_Function": short_key.upper(),
            "Train_Loss_Final": round(final_train_loss, 6),
            "Val_Loss_Final": round(final_val_loss, 6),
            "Val_Common_MSE": round(mean_val_mse, 6),
            "Threshold_95pct": round(threshold, 6),
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1_Score": round(f1, 4),
            "Test_MSE": round(test_mse, 6),
            "Test_MAE": round(test_mae, 6),
            "Train_Time_Sec": round(train_time, 4),
            "TN": int(cm[0, 0]),
            "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]),
            "TP": int(cm[1, 1])
        })

        print(f"-> {model_name}: Sure={train_time:.2f}s | Val_MSE={mean_val_mse:.5f} | Esik={threshold:.5f} | Acc={acc:.4f} | F1={f1:.4f}")

    results_df = pd.DataFrame(results_list)
    results_df.to_csv("results.csv", index=False, encoding="utf-8")
    print("\n[5] Karsilastirma Tablosu (results.csv kaydedildi):")
    print(results_df.to_string(index=False))

    # Grafikler
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, (m_name, hist) in enumerate(histories.items()):
        axes[idx].plot(range(1, 21), hist["loss"], label="Egitim Kaybi", marker="o", markersize=3)
        axes[idx].plot(range(1, 21), hist["val_loss"], label="Dogrulama Kaybi", marker="s", markersize=3)
        axes[idx].set_title(m_name)
        axes[idx].set_xlabel("Epoch")
        axes[idx].set_ylabel("Loss")
        axes[idx].grid(True, alpha=0.3)
        axes[idx].legend()
    plt.tight_layout()
    plt.savefig("plots/training_loss_curves.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for idx, (m_name, info) in enumerate(trained_models.items()):
        cm = info["cm"]
        axes[idx].imshow(cm, cmap="Blues")
        axes[idx].set_title(f"{m_name}\nConfusion Matrix")
        axes[idx].set_xticks([0, 1])
        axes[idx].set_yticks([0, 1])
        axes[idx].set_xticklabels(["Normal (0)", "Anomali (1)"])
        axes[idx].set_yticklabels(["Normal (0)", "Anomali (1)"])
        axes[idx].set_xlabel("Tahmin")
        axes[idx].set_ylabel("Gercek")
        for r in range(2):
            for c in range(2):
                axes[idx].text(c, r, str(cm[r, c]), ha="center", va="center",
                               color="white" if cm[r, c] > cm.max() / 2 else "black", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("plots/confusion_matrices.png", dpi=150)
    plt.close()

    best_model_name = min(trained_models.keys(), key=lambda k: trained_models[k]["mean_val_mse"])
    best_info = trained_models[best_model_name]
    best_model = best_info["model"]
    best_threshold = best_info["threshold"]

    plt.figure(figsize=(9, 4.5))
    norm_errs = best_info["test_errors"][y_test == 0]
    anom_errs = best_info["test_errors"][y_test == 1]
    plt.hist(norm_errs, bins=30, alpha=0.7, label="Normal Test Kayitlari", color="steelblue")
    plt.hist(anom_errs, bins=30, alpha=0.7, label="Anomali Test Kayitlari", color="crimson")
    plt.axvline(best_threshold, color="black", linestyle="--", linewidth=2, label=f"Esik Degeri (95. yuzdelik = {best_threshold:.4f})")
    plt.yscale("log")
    plt.title(f"Yeniden Olusturma Hatasi Dagilimi - {best_model_name}")
    plt.xlabel("Yeniden Olusturma Hatasi (MSE)")
    plt.ylabel("Kayit Sayisi (Log Olcek)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/reconstruction_error_distribution.png", dpi=150)
    plt.close()

    # Adim 6: En Iyi Modeli Kaydetme, Scaler ve config.json
    print(f"\n[6] Dogrulama ortak MSE degerine gore en basarili model: {best_model_name} (Val MSE: {best_info['mean_val_mse']:.6f})")
    best_model.save("anomaly_model.keras")
    joblib.dump(scaler, "scaler.joblib")

    config_data = {
        "best_model_name": best_model_name,
        "threshold": best_threshold,
        "threshold_percentile": 95,
        "huber_delta": HUBER_DELTA,
        "sensor_columns": SENSOR_COLS,
        "normal_ranges": {
            "Temperature": [35, 65],
            "Vibration": [0.1, 1.5],
            "Pressure": [2, 5],
            "Motor_RPM": [1000, 1800],
            "Current": [5, 15],
            "Working_Hours": [1, 24]
        }
    }
    with open("config.json", "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=4, ensure_ascii=False)

    # Adim 7: Kaydetme Oncesi ve Sonrasi Eslesme Dogrulamasi
    sample_batch = X_test[:10]
    preds_before = compute_reconstruction_error(best_model, sample_batch)

    reloaded_model = keras.models.load_model("anomaly_model.keras")
    preds_after = compute_reconstruction_error(reloaded_model, sample_batch)

    max_diff = float(np.max(np.abs(preds_before - preds_after)))
    is_exact_match = np.allclose(preds_before, preds_after, atol=1e-7)
    print(f"[7] Kaydetme Oncesi vs Sonrasi Maksimum Fark: {max_diff:.2e} | Eslesme Durumu: {is_exact_match}")


if __name__ == "__main__":
    main()
