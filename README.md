# EE475 Term Project - Automated Coin Recognition System

Bu proje, EE475 Introduction to Image Processing dersi dönem ödevi kapsamında geliştirilmiştir. Projenin amacı, derin öğrenme yöntemleri kullanmadan, tamamen geleneksel görüntü işleme ve bilgisayarlı görü teknikleriyle görüntülerdeki madeni paraları tespit etmek, konumlandırmak ve k-NN algoritması tabanlı öznitelik eşleştirmesi ile performansını değerlendirmektir.

## Sistem Mimarisi (Pipeline)

![Sistem Pipeline Mimarisi](pipeline.png)

Geliştirilen sistem çok aşamalı bir bilgisayarlı görü pipeline'ndan oluşmaktadır:

1. **Preprocessing:** Girdi görüntüleri grayscale dönüştürülür ve yüksek frekanslı gürültüleri filtrelemek amacıyla Gaussian Blur uygulanır.
2. **Localization:** Madeni paraların dairesel geometrisinden faydalanılarak, Canny kenar tespiti algoritmasının ardından **Circle Hough Transform** ile paraların merkez koordinatları ve yarıçapları tespit edilerek görüntüden ayrıştırılır.
3. **Feature Extraction:** Segmente edilen madeni para bölgeleri üzerinden, ölçek ve dönme değişimlerine karşı dayanıklı şekil özniteliklerini yakalamak adına **Hu Momentleri** hesaplanır.
4. **Classification & Evaluation:** Çıkarılan Hu moment vektörleri, referans veri tabanındaki (`coin_dataset.csv`) özniteliklerle **k-NN** algoritması kullanılarak eşleştirilir ve sınıflandırılır. Sistemin başarısı, **Top-1 ve Top-3 Accuracy** metrikleri ile değerlendirilir.

## Dosya Yapısı ve Görevleri

* **`main.py`:** Görüntülerden madeni paraları tespit eden, Hu momentlerini çıkaran ve bu özellikleri `coin_dataset.csv` dosyasına kaydederek referans veri tabanını oluşturan ana scripttir.
* **`test.py`:** Test görüntüleri üzerinden madeni paraların Hu momentlerini çıkaran, **k-NN algoritması** kullanarak referans veri tabanıyla eşleştiren ve sistemin **Top-1 / Top-3 doğruluk** performansını hesaplayan test scriptidir.
* **`debug.py`:** Filtre eşik değerlerini, kenar haritalarını ve Hough çemberlerini görselleştirerek algoritma adımlarını optimize etmeye yarayan yardımcı araçtır.
* **`coin_dataset.csv`:** Eşleştirme sürecinde k-NN sınıflandırıcısı tarafından referans olarak kullanılan, madeni paralara ait Hu moment vektörlerini barındıran öznitelik veri setidir.
* **`test.png`:** Test süreçlerinde kullanılan örnek madeni para görselleridir.
* **`pipeline.png`:** Boru hattının adımlarını gösteren sistem mimarisi şemasıdır.