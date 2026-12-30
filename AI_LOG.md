# Yapay Zekâ Kullanım ve Doğrulama Günlüğü (AI_LOG.md)

**Proje:** Endüstriyel Anomali Tespit Sistemi  
**Araç:** Yapay Zekâ Kodlama Asistanı & Python / Google Colab Ortamı  

---

## 1. Yapay Zekâ Tarafından Üretilen Kodlarda Yapılan Düzenlemeler

1. **Veri Sızıntısının (Data Leakage) Önlenmesi:**
   * `StandardScaler` nesnesinin tüm veri setine uygulanması engellenerek yalnızca normal eğitim kümesine (`X_train`) `fit_transform` ile uygulanması, doğrulama (`X_val`) ve test (`X_test`) kümelerine ise sadece `transform` uygulanması sağlandı.
   * Anomalili 150 kayıt eğitim ve doğrulama aşamalarından tamamen izole edilerek yalnızca test kümesine eklendi.

2. **Adil Model Karşılaştırması İçin Ortak Başlangıç Ağırlıkları ve Ortak Hata Metriği:**
   * Model A (MSE), Model B (MAE) ve Model C (Huber) modellerinin aynı başlangıç koşullarından eğitilmesi için temel modelin ağırlıkları (`initial_weights`) her üç modele eğitim öncesinde atandı.
   * Doğrulama hataları ve 95. yüzdelik eşik değerleri her model için ortak yeniden oluşturma hatası (satır bazlı MSE) üzerinden hesaplandı.

3. **Uç Durum (Edge-Case) Girdi Doğrulama Katmanı (`predict.py`):**
   * Negatif sensör değerleri (`< 0`), eksik sensör alanları (`None`/`NaN`), sayısal alana metin girilmesi (`TypeError`/`ValueError`), mantıksal (`bool`) giriş ve tüm sensörlerin aynı anda `0` olması senaryoları için kontrollü hata mesajları döndüren `validate_and_extract` metodu eklendi.

---

## 2. Karşılaşılan Sorunlar ve Çözümleri

* **Sorun 1 — Batch ve İterasyon Sayısı Hesabı:** `1.050` eğitim örneğinin `batch_size=32` ile bölünmesinde tam bölünmeme ($1050 / 32 = 32.8125$) durumu oluştu. Keras'ın son kalan parçayı da işlediği doğrulanarak epoch başına 33 iterasyon, model başına 660 ve üç model toplamında 1.980 iterasyon gerçekleştiği teyit edildi.
* **Sorun 2 — Arşiv Kayıtlarındaki Kapsam Dışı İsterler:** Fabrika arşivindeki `A-102`, `A-104`, `A-105` (Softmax/2 çıkışlı sınıflandırma), `A-106` ve `A-108` kayıtlarının kapsam dışı tuzak gereksinimler olduğu tespit edildi. `A-105`'teki eski yapılandırma yerine 6 girişli, 3 nöronlu bottleneck içeren ve lineer çıkışlı Autoencoder mimarisi uygulandı.

---

## 3. Uygulanan Doğrulama Yöntemleri

1. **Matematiksel Parametre Doğrulaması:** Katman ağırlık ve bias toplamları elle hesaplanarak (`448 + 2080 + 528 + 51 + 64 + 544 + 2112 + 390 = 6.217`) `model.summary()` çıktısıyla birebir eşleştiği doğrulandı.
2. **Kaydetme Öncesi / Sonrası Tutarlılık Testi:** `anomaly_model.keras` ve `scaler.joblib` kaydedildikten sonra diskten yeniden yüklendi; eğitim tekrarlanmadan test örnekleri üzerinde alınan tahminler `np.allclose(..., atol=1e-7)` ile karşılaştırılarak `0.00e+00` farkla birebir eşleşme doğrulandı.
3. **Metin ve ID İzolasyon Testi:** Aynı sensör değerlerine fakat farklı `Machine_ID`, `Maintenance_Note` ve `Archived_Task` içeriklerine sahip iki makine kaydı (`8a` ve `8b`) modele verilerek her ikisinde de birebir aynı yeniden oluşturma hatasının (`0.125483`) üretildiği kanıtlandı.
