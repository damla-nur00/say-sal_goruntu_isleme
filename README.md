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

## Şu ana kadarki sonuçlar — HOG + SVM (03)
| Ön işleme | Doğruluk | Silah F1 |
|---|---|---|
| orijinal | 0.739 | 0.521 |
| **medyan 3×3** | **0.766** | **0.539** |
| CLAHE | 0.731 | 0.500 |
| histogram eşitleme | 0.696 | 0.404 |
| düşük çözünürlük /4 | 0.717 | 0.447 |
| karanlık (γ=3) | 0.615 | 0.397 |

Veri setindeki tuz-biber gürültüsü nedeniyle **medyan filtre** en iyi ön işleme olmuştur; karartma ise başarıyı en çok düşüren bozulmadır.
