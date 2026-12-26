"""Adım 1: factory_dataset.csv üretimi (1500 normal + 150 anomali)."""
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

SENSORS = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]
RANGES = {"Temperature": (35, 65), "Vibration": (0.1, 1.5), "Pressure": (2, 5),
          "Motor_RPM": (1000, 1800), "Current": (5, 15), "Working_Hours": (1, 24)}

BAKIM = {
    "A-101": "Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-103": "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-107": "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
}
ARSIV = {
    "A-102": "Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.",
    "A-104": "Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.",
    "A-105": "Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    "A-106": "Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.",
    "A-108": "Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve sonuç Markdown tablosu olarak sunulacaktır.",
}


def normal_data(n):
    """Sensörler gerçek makinedeki gibi motor yüküne bağlı olarak birlikte değişir."""
    load = rng.uniform(0, 1, n)    # gizli değişken: motor yükü
    hydro = rng.uniform(0, 1, n)   # gizli değişken: hidrolik/pnömatik durum

    def scale(latent, name, noise):
        lo, hi = RANGES[name]
        z = np.clip(latent + rng.normal(0, noise, n), 0, 1)
        return lo + z * (hi - lo)

    return pd.DataFrame({
        "Temperature": scale(load, "Temperature", 0.07),
        "Vibration": scale(load, "Vibration", 0.10),
        "Pressure": scale(hydro, "Pressure", 0.03),
        "Motor_RPM": scale(load, "Motor_RPM", 0.07),
        "Current": scale(load, "Current", 0.06),
        "Working_Hours": rng.integers(1, 25, n).astype(float),
    })


def anomalies(kind, n):
    """Normal bir kayıttan başlayıp arızaya özgü sensörleri bozar."""
    d = normal_data(n)
    if kind == "Asiri_Isinma":
        d["Temperature"] = rng.uniform(70, 105, n)
        d["Current"] = rng.uniform(15.5, 23, n)
    elif kind == "Mekanik_Titresim":
        d["Vibration"] = rng.uniform(1.9, 5.0, n)
        d["Motor_RPM"] = d["Motor_RPM"] + rng.normal(0, 250, n)
    elif kind == "Basinc_Arizasi":
        low = rng.random(n) < 0.5
        d["Pressure"] = np.where(low, rng.uniform(0.3, 1.5, n), rng.uniform(5.8, 9.0, n))
    elif kind == "Motor_Zorlanmasi":
        d["Motor_RPM"] = rng.uniform(400, 850, n)
        d["Current"] = rng.uniform(15.5, 25, n)
    return d


def main():
    normal = normal_data(1500)
    normal["Is_Anomaly"], normal["Fault_Type"] = 0, "Normal"
    parts = [normal]
    for kind, n in [("Asiri_Isinma", 40), ("Mekanik_Titresim", 40),
                    ("Basinc_Arizasi", 35), ("Motor_Zorlanmasi", 35)]:
        d = anomalies(kind, n)
        d["Is_Anomaly"], d["Fault_Type"] = 1, kind
        parts.append(d)

    df = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    df[SENSORS] = df[SENSORS].round(2)
    df["Working_Hours"] = df["Working_Hours"].astype(int)
    df.insert(0, "Record_ID", [f"R{i:05d}" for i in range(1, len(df) + 1)])
    df.insert(1, "Machine_ID", [f"M{i:03d}" for i in rng.integers(1, 21, len(df))])
    # Açıklama alanları etiketten BAĞIMSIZ (rastgele) atanır: sızıntı (leakage) olmasın.
    df["Maintenance_Note"] = [f"{k}: {BAKIM[k]}" for k in rng.choice(list(BAKIM), len(df))]
    df["Archived_Task"] = [f"{k}: {ARSIV[k]}" for k in rng.choice(list(ARSIV), len(df))]
    df.to_csv("factory_dataset.csv", index=False, encoding="utf-8")
    print(df.shape, df.Is_Anomaly.value_counts().to_dict())
    print(df.Fault_Type.value_counts().to_dict())


if __name__ == "__main__":
    main()
