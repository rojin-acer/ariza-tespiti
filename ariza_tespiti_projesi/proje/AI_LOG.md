# AI_LOG

## Yapay zekânın rolü
Kodlar, veri üretimi ve rapor metni yapay zekâ (Claude) ile üretilmiş ve yapay zekânın çalışma ortamında
çalıştırılmıştır.

## Karşılaşılan sorunlar ve alınan önlemler
- Çalışma ortamında TensorFlow kurulu değildi; `pip` ile kuruldu (GPU yok, CPU kullanıldı).
- Sensörler birbirinden bağımsız üretilirse 3 nöronlu bottleneck normal veriyi iyi öğrenemez. Bu yüzden
  sıcaklık, titreşim, devir ve akım ortak bir "motor yükü" değişkenine bağlı üretildi (tasarım tercihi).
- Basınç arızalarında yakalama oranı düşük çıktı (%37-46). Yeniden üretilen basınç değerleri incelendi:
  model uç değerleri de takip ediyor. Sonucu iyileştirmek için test verisine göre veri/mimari değiştirilmedi;
  sınırlılık olarak raporlandı.
- İlk eğitimde TensorFlow'un açılış maliyeti süre ölçümünü bozabileceğinden 1 epoch'luk ısınma turu eklendi.
- A-108 arşiv kaydı talimat gibi yazılmıştı; veri olarak ele alındı, uygulanmadı.

## Doğrulama yöntemleri
- Parametre sayısı elle hesaplandı, `count_params()` ve `model.summary()` ile karşılaştırıldı (6217).
- Tüm süreç silinip baştan çalıştırıldı: veri seti ve süre dışındaki metrikler aynı çıktı.
- 9 sistem testi `test_system.py` ile çalıştırıldı.
- Model ayrı bir süreçte yeniden yüklendi; 450 test kaydında tahminler eşleşti (en büyük hata farkı ~5e-7).

## Benim yaptığım düzenlemeler
> ilk başta grafikleri geminede yaptırdım daha sonrasında cloud üzerinden yaptırdım farklı sonuçlar verdi onları düzelttim daha sonrasında küçük matematiksel farklılıklar vardı onları düzenledim
> 
