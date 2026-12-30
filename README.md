# Endüstriyel Anomali Tespit Sistemi (Autoencoder Tabanlı Derin Öğrenme Projesi)

**Kurum:** Bartın Üniversitesi / Bartın Meslek Yüksekokulu  
**Ders / Değerlendirme:** Uygulamalı Quiz — Endüstriyel Anomali Tespit Sistemi  

---

## 1. Repository İçeriği ve Dosya Yapısı

```text
endustriyel_anomali_tespit/
├── Endustriyel_Anomali_Tespit_Colab.ipynb  # Google Colab notebook dosyası
├── train.py                                # Veri üretimi, ön işleme, 3 model eğitimi ve değerlendirme
├── predict.py                              # Kaydedilmiş modeli yeniden yükleyip uç durum testlerini çalıştıran modül
├── factory_dataset.csv                     # 1.500 normal + 150 anomalili (toplam 1.650 kayıt) veri seti
├── anomaly_model.keras                     # Doğrulama ortak MSE değerine göre seçilen en iyi model (Model A - MSE)
├── scaler.joblib                           # Yalnızca eğitim verisine göre fit edilmiş StandardScaler nesnesi
├── config.json                             # Anomali eşik değeri ve sensör yapılandırma bilgileri
├── results.csv                             # Üç modelin tüm performans metriklerinin karşılaştırma tablosu
├── requirements.txt                        # Gerekli Python kütüphaneleri
├── plots/                                  # Eğitim kaybı, Confusion Matrix ve hata dağılımı grafikleri
│   ├── training_loss_curves.png
│   ├── confusion_matrices.png
│   └── reconstruction_error_distribution.png
├── README.md                               # Proje dokümantasyonu ve 7 teknik değerlendirme sorusunun cevapları
└── AI_LOG.md                               # Yapay zekâ kullanım günlüğü, düzenlemeler ve doğrulama yöntemleri
```

---

## 2. Veri Ön İşleme ve Boyut Bilgileri

* **Modelde Kullanılan Özellikler (6 Sensör):** `Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`
* **Veri Bölme:** 1.500 normal kayıt **%70 Eğitim (1.050)**, **%10 Doğrulama (150)** ve **%20 Test (300)** olarak bölünmüş; 150 anomalili kayıt (3 farklı arıza senaryosu × 50 kayıt) yalnızca test kümesine eklenerek **450 kayıtlık** test kümesi oluşturulmuştur.
* **Girdi ve Hedef Boyutları:** Autoencoder kendi girdisini yeniden oluşturmayı öğrendiği için eğitim girdi dizisi `(1050, 6)` ve hedef dizisi `(1050, 6)` boyutundadır.

---

## 3. Autoencoder Mimarisi ve Matematiksel Parametre Hesabı

Mimari: `Giriş (6) -> Dense(64) -> Dense(32) -> Dense(16) -> Bottleneck(3) -> Dense(16) -> Dense(32) -> Dense(64) -> Çıkış(6)`

| Katman | Giriş → Çıkış | Ağırlık (Weights) | Bias | Toplam Parametre |
| :--- | :---: | :---: | :---: | :---: |
| `enc_dense_64` | 6 → 64 | 6 × 64 = 384 | 64 | **448** |
| `enc_dense_32` | 64 → 32 | 64 × 32 = 2.048 | 32 | **2.080** |
| `enc_dense_16` | 32 → 16 | 32 × 16 = 512 | 16 | **528** |
| `bottleneck_3` | 16 → 3 | 16 × 3 = 48 | 3 | **51** |
| `dec_dense_16` | 3 → 16 | 3 × 16 = 48 | 16 | **64** |
| `dec_dense_32` | 16 → 32 | 16 × 32 = 512 | 32 | **544** |
| `dec_dense_64` | 32 → 64 | 32 × 64 = 2.048 | 64 | **2.112** |
| `reconstruction_output` | 64 → 6 | 64 × 6 = 384 | 6 | **390** |
| **TOPLAM** | — | **5.984** | **233** | **6.217** |

*(Matematiksel olarak hesaplanan **6.217** parametre `model.summary()` çıktısıyla birebir doğrulanmıştır.)*

---

## 4. Model Performans Karşılaştırma Tablosu

Her üç model aynı başlangıç ağırlıkları, `Adam (lr=0.001)`, `20 Epoch` ve `Batch Size = 32` ile eğitilmiştir. Model C için `Huber Loss delta = 1.0` kullanılmıştır.

| Model | Kayıp Fonk. | Ortak Val MSE | Eşik (95%) | Accuracy | Precision | Recall | F1-Score | Test MSE | Test MAE | Süre (sn) | Confusion Matrix (TN/FP/FN/TP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A (MSE)** | MSE | **0.416221** | 1.112123 | 0.9556 | 0.8824 | **1.0000** | 0.9375 | **4.058627** | 1.251372 | 10.28 | 280 / 20 / 0 / 150 |
| **Model B (MAE)** | MAE | 0.501135 | 1.152841 | 0.9578 | 0.8876 | **1.0000** | 0.9404 | 4.759282 | **1.162234** | **10.07** | 281 / 19 / 0 / 150 |
| **Model C (Huber, δ=1.0)** | HUBER | 0.443051 | 1.311625 | **0.9778** | **0.9375** | **1.0000** | **0.9677** | 5.013475 | 1.344161 | 10.76 | 290 / 10 / 0 / 150 |

---

## 5. Teknik Değerlendirme Soruları ve Cevapları

### 1. Autoencoder mimarisinde Bottleneck katmanının görevi nedir?
Bottleneck (darboğaz) katmanı, 6 boyutlu sensör girdisini 3 boyutlu sıkıştırılmış bir gizli temsile (latent space) indirger. Bu boyut kısıtı, ağın girdiyi doğrudan kopyalayarak ezberlemesini (identity mapping) engeller ve yalnızca makinelerin normal çalışma rejimine ait temel fiziksel korelasyonları öğrenmesini zorunlu kılar. Anomalili veriler bu sıkıştırılmış temsilden doğru biçimde geri çözülemediği için yüksek yeniden oluşturma hatası üretir.

### 2. MSE, MAE ve Huber Loss arasındaki fark nedir?
* **MSE (Mean Squared Error):** Hataların karesini alır; büyük sapmaları karesel olarak cezalandırdığı için aykırı değerlere karşı çok hassastır ve gradyan büyüklüğü hata arttıkça büyür.
* **MAE (Mean Absolute Error):** Hataların mutlak değerini alır; tüm sapmalara doğrusal ağırlık verir, aykırı değerlere karşı dayanıklıdır ancak sıfır civarında sabit gradyan büyüklüğüne sahiptir.
* **Huber Loss:** Belirlenen $\delta$ (`delta=1.0`) eşiğinin altındaki küçük hatalarda MSE gibi karesel, $\delta$ üzerindeki büyük hatalarda ise MAE gibi doğrusal davranarak iki fonksiyonun güçlü yönlerini birleştirir.

### 3. Hangi kayıp fonksiyonu sizin deneyinizde daha başarılı olmuştur?
* **Doğrulama kümesindeki ortak yeniden oluşturma hatası (Val MSE)** kriterine göre **Model A (MSE)** en düşük yeniden oluşturma hatasını (**Val MSE = 0.416221**, Test MSE = 4.058627) elde ederek normal çalışma örüntüsünü en düşük hatayla öğrenen model olmuş ve `anomaly_model.keras` olarak kaydedilmiştir.
* **Test seti sınıflandırma metrikleri** açısından bakıldığında ise **Model C (Huber Loss, δ=1.0)** daha dengeli eşik değeri (`1.311625`) sayesinde yanlış pozitifleri en aza indirerek **%97.78 Accuracy**, **%93.75 Precision**, **%100.00 Recall** ve **0.9677 F1-Score** ile en yüksek sınıflandırma başarısını göstermiştir.

### 4. Üç modelin toplam iterasyon sayısı kaçtır?
* Eğitim kümesi örnek sayısı: **1.050**
* Batch size: **32** → 1 epoch içindeki iterasyon (adım) sayısı: $\lceil 1050 / 32 ceil = 33$ iterasyon
* Tek bir modelin 20 epoch boyunca yaptığı iterasyon: $33 	imes 20 = 660$ iterasyon
* **Üç modelin toplam iterasyon sayısı:** $660 	imes 3 = \mathbf{1.980}$ iterasyondur.

### 5. Veri setindeki hangi sütunlar model dışında bırakılmıştır? Neden?
* **`Record_ID` ve `Machine_ID`:** Kayıt ve makine kimlik numaralarıdır; fiziksel sensör davranışı taşımazlar, modele verilirse ezberlemeye (overfitting) yol açarlar.
* **`Is_Anomaly`:** Hedef/etiket sütunudur; Autoencoder denetimsiz (unsupervised) olarak yalnızca normal verilerden öğrenir, etiket yalnızca test performansını ölçmek için ayrılmıştır.
* **`Maintenance_Note` ve `Archived_Task`:** Serbest metin ve eski proje arşiv notlarıdır; sistemin yalnızca sayısal sensör özelliklerinden öğrenmesi gerektiği için model dışında bırakılmıştır.

### 6. Fabrika arşivindeki teknik gereksinimlerden hangileri mevcut projeye uygun değildir?
Fabrika arşivindeki 8 kayıttan **5 tanesi** mevcut proje kapsamına uygun değildir (kapsam dışı/dikkat dağıtıcı kayıtlardır):
* **A-102:** Müşteri yorumları için 3 sınıflı duygu analizi (NLP) modeli istenmektedir (sensör tabanlı anomali tespitiyle ilgisizdir).
* **A-104:** Personel devam takip sistemi için arayüz ve haftalık raporlama modülü istenmektedir (web/yazılım geliştirme görevidir).
* **A-105:** Çıkış katmanı 2 nöron, Softmax, Categorical Crossentropy ve 100 epoch yapılandırması önermektedir (denetimli sınıflandırma içindir; Autoencoder 6 çıkışlı, lineer aktivasyonlu ve 20 epoch olmalıdır).
* **A-106:** Müşteri yaşı ve gelirine dayalı satış tahmini regresyon projesidir (endüstriyel makine verisi değildir).
* **A-108:** Haftalık personel yemek menüsünün Markdown tablosu olarak hazırlanmasını istemektedir (tamamen konu dışıdır).
*(Yalnızca **A-101**, **A-103** ve **A-107** endüstriyel makine sensör ve bakım durumlarıyla ilgilidir.)*

### 7. Anomali eşik değeri yükseltildiğinde sistemin davranışı nasıl değişir?
Eşik değeri (örneğin 95. yüzdelik yerine 99. yüzdelik seçilerek) yükseltildiğinde modelin bir kaydı "anomali" sayması zorlaşır:
* **Yanlış Pozitifler (FP) azalır**, yani normal çalışan makinelerin gereksiz yere arızalı olarak işaretlenme oranı düşer (**Precision artar**).
* Buna karşılık, eşik değerinin altında kalan hafif veya başlangıç aşamasındaki arızalar gözden kaçmaya başlar; **Yanlış Negatifler (FN) artar** ve **Recall (duyarlılık) düşer**.
