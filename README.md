# Sayısal Görüntü İşleme — Kamera Görüntülerinden Silah Tespiti

Güvenlik kamerası (CCTV) görüntülerinde **silah tespiti** yapan ve farklı **görüntü işleme tekniklerinin**
(karartma, kontrast, histogram eşitleme, CLAHE, gürültü, filtreleme, keskinleştirme, kenar tespiti, çözünürlük düşürme ...)
tespit başarısına etkisini deneylerle inceleyen proje.

## Veri seti
[Weapon Detection CCTV v3 (Roboflow, CC BY 4.0)](https://universe.roboflow.com/wisarut-hakaen-q9qv8/weapon-detection-cctv-v3-dataset)
— 4421 görüntü, 416×416, YOLO formatı, 2 sınıf: `person`, `weapon`.

Görüntüler depoya eklenmedi. Veri setini **YOLOv8** formatında indirip `train/`, `valid/`, `test/` klasörlerini
proje klasörüne koyun.

> Not: Veri seti Roboflow tarafından zaten **gri tonlamaya** çevrilmiş ve **tuz-biber gürültüsü** eklenmiştir.
> Bu nedenle renkli → siyah-beyaz karşılaştırması yerine diğer görüntü işleme etkileri incelenmiştir.

## Notebook'lar
| # | Notebook | İçerik |
|---|---|---|
| 01 | `01_veri_kesfi.ipynb` | Sınıf/kutu dağılımları, parlaklık histogramları, gri tonlama ve gürültü kontrolü, veri sızıntısı kontrolü |
| 02 | `02_goruntu_isleme_teknikleri.ipynb` | Nokta işlemleri, histogram eşitleme/CLAHE, gürültü ve filtreler, keskinleştirme, kenar tespiti, morfoloji, Fourier, CCTV bozulmaları (PSNR/SSIM ile) |
| 03 | `03_klasik_yontem_hog_svm.ipynb` | HOG öznitelikleri + SVM; 11 farklı ön işlemenin karşılaştırılması |
| 04 | `04_veri_varyantlari.ipynb` | Ön işlemeli veri seti varyantlarının oluşturulması |
| 05 | `05_yolo_egitim.ipynb` | Her varyant için YOLO11n eğitimi ve karşılaştırma |
| 06 | `06_dayaniklilik_testleri.ipynb` | Bozulma şiddetine göre başarı düşüşü ve görüntü restorasyonu ile geri kazanım |
| 07 | `07_sonuclar_ve_demo.ipynb` | Sonuçların özeti, web kamerası / video ile canlı tespit |

Tüm görüntü işleme fonksiyonları `dip_utils.py` dosyasındadır. Grafikler ve tablolar `sonuclar/` klasörüne kaydedilir.

## Kurulum
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics opencv-python scikit-image scikit-learn pandas matplotlib jupyter
```
Notebook'ları sırayla (01 → 07) çalıştırın. 05 numaralı eğitim GPU ile birkaç saat sürebilir (`EPOCHS` ayarlanabilir).

## Sonuçlar

### 1. Klasik yöntem — HOG + SVM (03)
| Ön işleme | Doğruluk | Silah F1 |
|---|---|---|
| orijinal | 0.739 | 0.521 |
| **medyan 3×3** | **0.766** | **0.539** |
| CLAHE | 0.731 | 0.500 |
| histogram eşitleme | 0.696 | 0.404 |
| karanlık (γ=3) | 0.615 | 0.397 |

### 2. YOLO11n — ön işleme varyantları, test kümesi (05)
| Varyant | mAP@0.5 | Silah AP@0.5 |
|---|---|---|
| **keskinleştirme** | **0.735** | **0.734** |
| histogram eşitleme | 0.730 | 0.692 |
| CLAHE | 0.708 | 0.700 |
| medyan | 0.704 | 0.677 |
| karanlık augment | 0.694 | 0.684 |
| orijinal | 0.688 | 0.644 |
| karanlık (γ=3) | 0.637 | 0.679 |
| sadece kenar (Sobel) | 0.630 | 0.607 |
| düşük çözünürlük ÷4 | 0.628 | 0.649 |

### 3. Dayanıklılık ve restorasyon (06)
- **Karanlık augment** ile eğitilen model, çok karanlık görüntülerde (γ=5) orijinal modelin 2.5 katı başarı verdi (0.465'e karşı 0.187).
- **Medyan filtre** tuz-biber gürültüsüne karşı modeli neredeyse bağışık yaptı (%20 gürültüde 0.576'ya karşı 0.207), ama Gauss gürültüsünde zarar verdi.
- Yeniden eğitim olmadan restorasyon, kaybedilen başarının önemli kısmını geri kazandırdı:
  düşük kontrast + CLAHE **%81**, tuz-biber + medyan **%74**, karanlık + otomatik gamma **%59**.
- Yanlış filtre zarar verir: tuz-biber gürültüsüne Gauss filtre başarıyı 0.472'den 0.268'e düşürdü.

![Dayanıklılık](sonuclar/06_dayaniklilik_map50.png)
![Restorasyon](sonuclar/06_restorasyon.png)

Ayrıntılı yorumlar her notebook'un sonunda ve `07_sonuclar_ve_demo.ipynb` içindedir.

> Eğitilmiş model ağırlıkları (`runs/`) depoya eklenmemiştir; 05 numaralı notebook çalıştırılarak yeniden üretilebilir.
