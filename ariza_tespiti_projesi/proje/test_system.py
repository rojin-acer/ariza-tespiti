"""Adım 9 ve 10: sistem doğrulama testleri + yeniden yükleme kontrolü (ayrı süreçte çalışır)."""
import numpy as np
import pandas as pd

from predict import AnomalyDetector, InputError

det = AnomalyDetector()   # diskten yükler, eğitim yapmaz

ok = {"Temperature": 50, "Vibration": 0.8, "Pressure": 3.5, "Motor_RPM": 1400,
      "Current": 10, "Working_Hours": 8}
missing = {k: v for k, v in ok.items() if k != "Pressure"}
cases = [
    ("Normal çalışma değerleri", ok, "NORMAL"),
    ("Aşırı sıcaklık", {**ok, "Temperature": 95}, "ANOMALİ"),
    ("Yüksek titreşim", {**ok, "Vibration": 4.0}, "ANOMALİ"),
    ("Negatif motor devri", {**ok, "Motor_RPM": -500}, "HATA"),
    ("Eksik sensör bilgisi", missing, "HATA"),
    ("Sayısal alana metin", {**ok, "Temperature": "çok sıcak"}, "HATA"),
    ("Tüm sensörler sıfır", {k: 0 for k in ok}, "HATA"),
    ("Makine 1 (arşiv A)", {**ok, "Machine_ID": "M001", "Maintenance_Note": "A-103",
                            "Archived_Task": "A-102"}, "NORMAL"),
    ("Makine 2 (arşiv B)", {**ok, "Machine_ID": "M002", "Maintenance_Note": "A-107",
                            "Archived_Task": "A-108"}, "NORMAL"),
]
rows = []
for name, record, expected in cases:
    try:
        r = det.predict(record)
        got, detail = r["sonuc"], f"hata={r['hata']}, eşik={r['esik']}"
    except InputError as e:
        got, detail = "HATA", str(e)
    rows.append({"Test": name, "Beklenen": expected, "Sonuc": got,
                 "Durum": "GEÇTİ" if got == expected else "KALDI", "Ayrinti": detail})
table = pd.DataFrame(rows)
table.to_csv("test_sonuclari.csv", index=False)
print(table.to_string(index=False))

m1, m2 = det.predict(cases[-2][1]), det.predict(cases[-1][1])
print("Makine 1 == Makine 2:", m1 == m2)

ref = pd.read_csv("kayit_oncesi_tahminler.csv")
err = det.errors(ref)
same_err = np.allclose(err, ref.error_before_save, rtol=1e-5, atol=1e-7)
same_pred = np.array_equal((err > det.config["threshold"]).astype(int), ref.pred_before_save)
print(f"Yeniden yükleme: {len(ref)} kayıt | hatalar eşleşiyor={same_err} | "
      f"tahminler eşleşiyor={same_pred} | en büyük fark={np.abs(err - ref.error_before_save).max():.2e}")

assert (table.Durum == "GEÇTİ").all(), "Bazı testler başarısız!"
assert m1 == m2 and same_err and same_pred
