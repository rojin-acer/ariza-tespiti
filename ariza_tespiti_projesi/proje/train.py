"""Adım 2-8 ve 10: ön işleme, mimari, 3 model eğitimi, eşik, metrikler, kaydetme."""
import json
import os
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

SEED, EPOCHS, BATCH, LR, DELTA = 42, 20, 32, 0.001, 1.0
SENSORS = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]
os.makedirs("grafikler", exist_ok=True)
keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()


def build_model():
    return keras.Sequential([
        keras.Input(shape=(6,), name="sensor_girisi"),
        layers.Dense(64, activation="relu", name="enc_64"),
        layers.Dense(32, activation="relu", name="enc_32"),
        layers.Dense(16, activation="relu", name="enc_16"),
        layers.Dense(3, activation="linear", name="bottleneck"),
        layers.Dense(16, activation="relu", name="dec_16"),
        layers.Dense(32, activation="relu", name="dec_32"),
        layers.Dense(64, activation="relu", name="dec_64"),
        layers.Dense(6, activation="linear", name="cikis"),
    ], name="autoencoder")


def recon_error(model, X):
    """Tüm modeller için ORTAK hata: her kaydın 6 özellik üzerinden ortalama kare hatası."""
    return np.mean((X - model.predict(X, verbose=0)) ** 2, axis=1)


# ---------- Ön işleme ----------
df = pd.read_csv("factory_dataset.csv")
normal, anomaly = df[df.Is_Anomaly == 0], df[df.Is_Anomaly == 1]
train, rest = train_test_split(normal, train_size=0.70, random_state=SEED)
val, test_normal = train_test_split(rest, train_size=150, random_state=SEED)   # %10 / %20
test = pd.concat([test_normal, anomaly]).sample(frac=1, random_state=SEED)

scaler = StandardScaler().fit(train[SENSORS])      # yalnızca eğitim verisine fit!
X_train, X_val, X_test = (scaler.transform(d[SENSORS]).astype("float32") for d in (train, val, test))
y_test = test.Is_Anomaly.values
print(f"Eğitim girdi: {X_train.shape}  hedef: {X_train.shape}")
print(f"Doğrulama girdi: {X_val.shape}  hedef: {X_val.shape}")
print(f"Test: {X_test.shape} (normal={len(test_normal)}, anomali={len(anomaly)})")

# ---------- Mimari ----------
base = build_model()
base.summary()
sizes = [6, 64, 32, 16, 3, 16, 32, 64, 6]
manual = sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))
print("Elle hesaplanan parametre:", manual, "| count_params():", base.count_params())
assert manual == base.count_params()
initial_weights = base.get_weights()

# Süre ölçümü adil olsun diye TensorFlow'u bir kez "ısıtıyoruz"
warm = build_model()
warm.compile(optimizer="adam", loss="mse")
warm.fit(X_train, X_train, epochs=1, batch_size=BATCH, verbose=0)

# ---------- Eğitim ----------
losses = {"Model A (MSE)": "mse", "Model B (MAE)": "mae",
          "Model C (Huber)": keras.losses.Huber(delta=DELTA)}
models, histories, rows, thresholds, test_errors, cms, history_rows = {}, {}, [], {}, {}, {}, []

for name, loss in losses.items():
    keras.utils.set_random_seed(SEED)              # aynı karıştırma sırası
    model = build_model()
    model.set_weights(initial_weights)             # aynı başlangıç ağırlıkları
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LR), loss=loss)
    start = time.perf_counter()
    h = model.fit(X_train, X_train, validation_data=(X_val, X_val),
                  epochs=EPOCHS, batch_size=BATCH, shuffle=True, verbose=0)
    duration = time.perf_counter() - start
    iterations = int(model.optimizer.iterations.numpy())

    val_err = recon_error(model, X_val)
    thr = float(np.percentile(val_err, 95))        # yalnızca doğrulama verisi
    err = recon_error(model, X_test)
    pred = (err > thr).astype(int)
    rec = model.predict(X_test, verbose=0)
    norm_mask = y_test == 0
    cm = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = cm.ravel()

    models[name], histories[name], thresholds[name] = model, h.history, thr
    test_errors[name], cms[name] = err, cm
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
        "Val_MSE": float(val_err.mean()),
        "Val_MAE": float(np.mean(np.abs(X_val - model.predict(X_val, verbose=0)))),
        "Test_Normal_MSE": float(err[norm_mask].mean()),
        "Test_Normal_MAE": float(np.mean(np.abs(X_test[norm_mask] - rec[norm_mask]))),
        "Egitim_Kaybi": h.history["loss"][-1], "Dogrulama_Kaybi": h.history["val_loss"][-1],
        "Egitim_Suresi_sn": duration, "Esik": thr, "Iterasyon": iterations,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    })
    for e in range(EPOCHS):
        history_rows.append({"Model": name, "Epoch": e + 1, "loss": h.history["loss"][e],
                             "val_loss": h.history["val_loss"][e]})

results = pd.DataFrame(rows)
results.to_csv("results.csv", index=False)
pd.DataFrame(history_rows).to_csv("egitim_gecmisi.csv", index=False)
print(results.T.to_string())

# Arıza tipine göre yakalama oranı
per_fault = pd.DataFrame({n: pd.Series(test_errors[n] > thresholds[n], index=test.index)
                          for n in models}).groupby(test.Fault_Type).mean()
per_fault.to_csv("ariza_tipi_sonuclari.csv")
print(per_fault)

# Eşik duyarlılığı (yalnızca açıklama amaçlı; eşik seçiminde kullanılmaz)
sens = []
for p in [90, 95, 97, 99]:
    for n, m in models.items():
        t = np.percentile(recon_error(m, X_val), p)
        pr = (test_errors[n] > t).astype(int)
        sens.append({"Model": n, "Yuzdelik": p, "Esik": t, "Precision": precision_score(y_test, pr),
                     "Recall": recall_score(y_test, pr), "FP": int(((pr == 1) & (y_test == 0)).sum()),
                     "FN": int(((pr == 0) & (y_test == 1)).sum())})
sens = pd.DataFrame(sens)
sens.to_csv("esik_duyarliligi.csv", index=False)
print(sens.to_string(index=False))

# ---------- Grafikler ----------
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, (n, h) in zip(ax, histories.items()):
    a.plot(range(1, EPOCHS + 1), h["loss"], label="eğitim")
    a.plot(range(1, EPOCHS + 1), h["val_loss"], label="doğrulama")
    a.set(title=n, xlabel="Epoch", ylabel="Kayıp"); a.legend()
plt.tight_layout(); plt.savefig("grafikler/egitim_kayiplari.png", dpi=120); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, (n, cm) in zip(ax, cms.items()):
    a.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            a.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                   color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set(title=n, xlabel="Tahmin", ylabel="Gerçek", xticks=[0, 1], yticks=[0, 1],
          xticklabels=["Normal", "Anomali"], yticklabels=["Normal", "Anomali"])
plt.tight_layout(); plt.savefig("grafikler/confusion_matrix.png", dpi=120); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, n in zip(ax, models):
    bins = np.logspace(np.log10(test_errors[n].min()), np.log10(test_errors[n].max()), 40)
    a.hist(test_errors[n][y_test == 0], bins=bins, alpha=.6, label="normal")
    a.hist(test_errors[n][y_test == 1], bins=bins, alpha=.6, label="anomali")
    a.axvline(thresholds[n], color="red", ls="--", label="eşik")
    a.set(title=n, xscale="log", xlabel="Yeniden oluşturma hatası (MSE)"); a.legend()
plt.tight_layout(); plt.savefig("grafikler/hata_dagilimi.png", dpi=120); plt.close()

# ---------- En iyi modeli kaydet (yalnızca DOĞRULAMA hatasına göre) ----------
best = results.loc[results.Val_MSE.idxmin(), "Model"]
models[best].save("anomaly_model.keras")
joblib.dump(scaler, "scaler.joblib")
with open("config.json", "w", encoding="utf-8") as f:
    json.dump({"best_model": best, "threshold": thresholds[best], "threshold_percentile": 95,
               "error_metric": "mean_squared_error", "features": SENSORS,
               "huber_delta": DELTA}, f, ensure_ascii=False, indent=2)

# Kaydetmeden önceki tahminler: yeniden yükleme testinde karşılaştırılacak
ref = test[["Record_ID"] + SENSORS].copy()
ref["error_before_save"] = test_errors[best]
ref["pred_before_save"] = (test_errors[best] > thresholds[best]).astype(int)
ref.to_csv("kayit_oncesi_tahminler.csv", index=False)
print("En iyi model:", best)
