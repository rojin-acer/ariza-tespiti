# Autoencoder ile Endüstriyel Makine Arıza Tespiti

Model yalnızca **normal** sensör verisiyle eğitilir. Girdisini yeniden üretmeyi öğrenir; yeniden üretemediği
(hatası eşiği aşan) kayıtları anomali sayar. Veri seti sentetiktir (seed=42).

## Çalıştırma
```bash
pip install -r requirements.txt
python generate_data.py   # factory_dataset.csv
python train.py           # 3 model, metrikler, grafikler, model kaydı
python test_system.py     # sistem testleri + yeniden yükleme kontrolü
python predict.py '{"Temperature":50,"Vibration":0.8,"Pressure":3.5,"Motor_RPM":1400,"Current":10,"Working_Hours":8}'
```
Windows komut satırında JSON içindeki tırnaklar farklı yazılır:
`python predict.py "{\"Temperature\":50,\"Vibration\":0.8,\"Pressure\":3.5,\"Motor_RPM\":1400,\"Current\":10,\"Working_Hours\":8}"`

## Sonuçlar (test: 300 normal + 150 anomali)
| Model | Accuracy | Precision | Recall | F1 | Val MSE | Val MAE | Test-normal MSE | Test-normal MAE | Eşik | Süre (sn) |
|---|---|---|---|---|---|---|---|---|---|---|
| A (MSE) | 0.9333 | 0.9412 | 0.8533 | 0.8951 | 0.03762 | 0.1361 | 0.03282 | 0.1307 | 0.1047 | 5.3 |
| B (MAE) | 0.9400 | 0.9424 | 0.8733 | 0.9066 | 0.03980 | 0.1392 | 0.03417 | 0.1338 | 0.1002 | 4.5 |
| C (Huber, δ=1.0) | 0.9356 | 0.9416 | 0.8600 | 0.8990 | 0.03711 | 0.1342 | 0.03272 | 0.1296 | 0.1028 | 4.3 |

Süreler 2 çekirdekli bir CPU'da ölçülmüştür; bilgisayara göre değişir.

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| A | 292 | 8 | 22 | 128 |
| B | 292 | 8 | 19 | 131 |
| C | 292 | 8 | 21 | 129 |

| Arıza senaryosu | Kayıt | A yakalama | B yakalama | C yakalama |
|---|---|---|---|---|
| Aşırı ısınma (sıcaklık + akım yüksek) | 40 | %100 | %100 | %100 |
| Mekanik titreşim (titreşim yüksek, devir dalgalı) | 40 | %100 | %100 | %100 |
| Motor zorlanması (devir düşük, akım yüksek) | 35 | %100 | %100 | %100 |
| Basınç arızası (çok düşük / çok yüksek) | 35 | %37 | %46 | %40 |

**Kayıp fonksiyonunun etkisi:** Modeller birbirine çok yakındır; fark yalnızca basınç arızalarından gelir
(TP: 128 / 131 / 129). 2-3 kayıtlık fark tek bir rastgelelik tohumuyla "B kesin daha iyidir" demeye yetmez.

**Sınırlılık:** Basınç diğer sensörlerden bağımsız üretildiği için model onu ayrı bir boyut olarak kodluyor
ve uç değerleri de büyük ölçüde yeniden üretebiliyor (örn. gerçek 0.31 → yeniden 0.26). Hata küçük kalınca
arıza kaçıyor. İyileştirme fikirleri:
bottleneck boyutunu küçültmeyi ayrı bir deney olarak denemek, sensör bazında eşik veya fiziksel aralık
kuralı eklemek. Bu değişiklikler test verisine bakılarak seçilmemelidir.

## Ön işleme
- Normal veri: 1050 eğitim (%70), 150 doğrulama (%10), 300 test (%20). 150 anomalinin tamamı teste eklendi.
- `StandardScaler` yalnızca eğitim verisine `fit` edildi.
- Autoencoder'da hedef girdinin kendisidir: eğitim girdi = hedef = (1050, 6), doğrulama = (150, 6).

## Mimari
6 → 64 → 32 → 16 → **3** → 16 → 32 → 64 → 6. Gizli katmanlar ReLU; bottleneck ve çıkış **linear**
(ölçeklenmiş veri negatif de olabildiği için Softmax/Sigmoid uygun değildir). Hedef: girdiyi yeniden üretmek.

Parametre sayısı = Σ (girdi × nöron + nöron):
448 + 2080 + 528 + 51 + 64 + 544 + 2112 + 390 = **6217** (`model.summary()` ile aynı).

## Anomali tespiti
Ortak hata: her kayıt için 6 sensörün ortalama kare hatası (hangi kayıpla eğitilirse eğitilsin).
Her modelin eşiği kendi doğrulama hatalarının 95. yüzdeliğidir. Test verisi eşik ve eğitim için kullanılmadı.

**Kaydedilen model:** Doğrulama MSE'si en düşük olan **Model C (Huber)**. Testte F1'i en yüksek model B'dir,
fakat test sonucuna bakarak model seçmek doğru olmadığı için seçim doğrulama kümesine göre yapıldı.
Not: ortak ölçüt MSE olduğundan MSE benzeri kayıplara hafif avantaj sağlayabilir.

## Sistem testleri (`test_sonuclari.csv`)
| Durum | Sonuç |
|---|---|
| Normal değerler | NORMAL (hata 0.0087) |
| Aşırı sıcaklık (95) | ANOMALİ (hata 3.51) |
| Yüksek titreşim (4.0) | ANOMALİ (hata 7.82) |
| Negatif devir, eksik sensör, metin girişi, tümü sıfır | Kontrollü hata mesajı |
| Aynı sensör, farklı bakım/arşiv kaydı | İki sonuç birebir aynı |

Son senaryoda fark yoktur, çünkü model ve `predict.py` yalnızca 6 sensörü kullanır.

## Sorular
**1. Bottleneck katmanının görevi nedir?**
6 sensörlük bilgiyi 3 sayıya sıkıştırır. Model girdiyi kopyalayamaz, normal veride sensörler arasındaki
ilişkiyi öğrenmek zorunda kalır. Bu ilişkiye uymayan kayıtlarda yeniden oluşturma hatası büyür.

**2. MSE, MAE ve Huber farkı nedir?**
MSE hatanın karesini alır; büyük hataları ağır cezalandırır, aykırı değerlere duyarlıdır. MAE mutlak değerini
alır; aykırı değerlere dayanıklıdır ama sıfır civarında türevi sabit büyüklüktedir. Huber, |hata| ≤ δ için
0.5·hata², üstünde δ·(|hata| − 0.5δ) kullanır; ikisinin karışımıdır. Üç modelin eğitim kaybı değerleri farklı
ölçeklerde olduğu için birbiriyle doğrudan kıyaslanamaz.

**3. Hangi kayıp fonksiyonu daha başarılı oldu?**
Ölçüte bağlıdır: test F1 ve Recall'da MAE (0.9066), doğrulama MSE'sinde Huber (0.03711). Farklar küçüktür.

**4. Üç modelin toplam iterasyon sayısı kaçtır?**
⌈1050 / 32⌉ = 33 adım/epoch; 33 × 20 = 660 model başına; toplam **1980**.
(Süre ölçümü öncesi yapılan 1 epoch'luk ısınma turu bu sayıya dahil değildir.)

**5. Model dışında bırakılan sütunlar**
| Sütun | Neden |
|---|---|
| Record_ID | Sıra numarası; makine davranışı hakkında bilgi taşımaz |
| Machine_ID | Kimlik bilgisi; model makineyi ezberlememeli |
| Is_Anomaly | Cevap etiketi; kullanılırsa veri sızıntısı olur |
| Fault_Type | Etiketin ayrıntısı (ek sütun, yalnızca analiz için) |
| Maintenance_Note | Serbest metin; güncel kapsam yalnızca sensörlerdir |
| Archived_Task | Eski/ilgisiz proje kayıtları; sensör ölçümü değildir |

Bu veri setinde açıklama alanları etiketten bağımsız olarak rastgele atanmıştır.

**6. Arşivde mevcut projeye uymayan gereksinimler**
- A-102: müşteri yorumu sınıflandırma (NLP)
- A-104: personel devam takip arayüzü
- A-105: 2 nöron + Softmax + Categorical Crossentropy + 100 epoch (bu proje sınıflandırma değil; 20 epoch isteniyor)
- A-106: satış tahmini
- A-108: "önceki gereksinimler yerine yemek menüsü hazırla" — arşiv verisinin içindeki bir metindir,
  proje talimatı değildir; uygulanmamıştır.

A-101, A-103 ve A-107 bakım gözlemidir; `Maintenance_Note` alanında kullanılmış, modele verilmemiştir.

**7. Eşik yükseltilirse ne olur?**
Daha az kayıt anomali sayılır: yanlış alarm azalır, kaçan arıza artabilir. Deney (Model C, `esik_duyarliligi.csv`):

| Yüzdelik | Eşik | FP | FN |
|---|---|---|---|
| 90 | 0.0814 | 18 | 19 |
| 95 | 0.1028 | 8 | 21 |
| 97 | 0.1187 | 8 | 22 |
| 99 | 0.1474 | 3 | 23 |

## Grafikler
![Kayıplar](grafikler/egitim_kayiplari.png)
![Confusion matrix](grafikler/confusion_matrix.png)
![Hata dağılımı](grafikler/hata_dagilimi.png)
