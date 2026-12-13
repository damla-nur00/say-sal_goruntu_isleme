# Sayısal Görüntü İşleme — Kamera Görüntülerinden Silah Tespiti

Güvenlik kamerası (CCTV) görüntülerinde **silah tespiti** yapan ve farklı **görüntü işleme tekniklerinin**
(karartma, kontrast, histogram eşitleme, CLAHE, gürültü, filtreleme, keskinleştirme, kenar tespiti, çözünürlük düşürme ...)
tespit başarısına etkisini deneylerle inceleyen proje.

## Veri seti
[Weapon Detection CCTV v3 (Roboflow, CC BY 4.0)](https://universe.roboflow.com/wisarut-hakaen-q9qv8/weapon-detection-cctv-v3-dataset)
— 4421 görüntü, 416×416, YOLO formatı, 2 sınıf: `person`, `weapon`.

Görüntüler depoya eklenmedi. Veri setinin **v3** sürümünü **YOLOv8** formatında indirip `train/`, `valid/`, `test/` klasörlerini
proje klasörüne koyun. Sonra **`01_veri_kesfi.ipynb`'yi çalıştırın**: en baştaki hücre görüntüleri sızıntısız bölmeye
(`sonuclar/01_yeni_bolme.csv`) göre klasörlere taşır. Dosya adlarıyla eşleştirdiği için aynı sürüm (v3) indirilmelidir.
Not: Windows'ta bazı dosya adları çok uzun olduğu için proje klasörünü kısa bir yola koyun (ör. `C:\projeler\silah_tespiti`).

> Not: Veri seti Roboflow tarafından zaten **gri tonlamaya** çevrilmiş ve **tuz-biber gürültüsü** eklenmiştir.
> Bu nedenle renkli → siyah-beyaz karşılaştırması yerine diğer görüntü işleme etkileri incelenmiştir.

> **Veri sızıntısı ve yeniden bölme:** Roboflow'un hazır bölmesinde test görüntülerinin %31'inin eğitimde neredeyse aynısı vardı
> (aynı CCTV videosunun ardışık kareleri). `01_veri_kesfi.ipynb` içerik benzerliğiyle sahneleri bulur ve veri setini **sahneye göre**
> yeniden böler (train 3594 / valid 489 / test 338 görüntü; test'te 406 silah). 01'in ilk hücresi bu bölmeyi uygular:
> dosyaları yeni bölümlerine taşır (silmez), dosyalar zaten yerindeyse hiçbir şey yapmaz. Orijinal bölme `sonuclar/01_roboflow_bolme.csv`, yeni bölme `sonuclar/01_yeni_bolme.csv` dosyasındadır.

## Notebook'lar
| # | Notebook | İçerik |
|---|---|---|
| 01 | `01_veri_kesfi.ipynb` | Sınıf/kutu dağılımları, parlaklık histogramları, gri tonlama ve gürültü kontrolü, veri sızıntısı kontrolü ve sahneye göre yeniden bölme |
| 02 | `02_klasik_yontem_hog_svm.ipynb` | HOG öznitelikleri + SVM; 11 farklı ön işlemenin karşılaştırılması |
| 03 | `03_veri_varyantlari.ipynb` | Ön işlemeli veri seti varyantlarının oluşturulması |
| 04 | `04_yolo_egitim.ipynb` | Her varyant için YOLO11n eğitimi ve karşılaştırma |
| 05 | `05_dayaniklilik_testleri.ipynb` | Bozulma şiddetine göre başarı düşüşü ve görüntü restorasyonu ile geri kazanım |
| 06 | `06_sonuclar_ve_demo.ipynb` | Sonuçların özeti, web kamerası / video ile canlı tespit |

Tüm görüntü işleme fonksiyonları `dip_utils.py` dosyasındadır. Grafikler ve tablolar `sonuclar/` klasörüne kaydedilir.

## Canlı deneme ekranı
`sunum.py`, modeli tarayıcıda denemek için iki sayfalı bir Streamlit uygulamasıdır:
- **Canlı deneme:** görüntüyü boz → iyileştir → tespit sonuçlarını yan yana karşılaştır
- **Video deneme:** örnek video, yüklenen video veya web kamerası üzerinde tespit

```bash
streamlit run sunum.py                 # ya da Windows'ta sunum_baslat.bat dosyasına çift tıklayın
```
Çalışması için eğitilmiş modeller (`runs/`) gerekir.

## Kurulum
```bash
py -3.12 -m venv .venv                 # sanal ortam (Python 3.12)
.venv\Scripts\activate                 # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt        # sonuçların üretildiği sürümler (PyTorch: CUDA 12.8 / NVIDIA GPU)
```
Notebook'ları sırayla (01 → 06) çalıştırın. 04 numaralı eğitim GPU ile yaklaşık 1 saat sürer (RTX 4060) (`EPOCHS` ayarlanabilir).

## Sonuçlar
Bütün sonuçlar sahneye göre bölünmüş, sızıntısız test kümesinde ölçülmüştür. Temel model **orijinal**dir.

### 1. Klasik yöntem — HOG + SVM (02)
| Ön işleme | Doğruluk | Silah F1 |
|---|---|---|
| orijinal | 0.637 | 0.614 |
| **medyan 3×3** | **0.664** | **0.635** |
| CLAHE | 0.626 | 0.611 |
| histogram eşitleme | 0.618 | 0.598 |
| keskinleştirme | 0.606 | 0.580 |
| karanlık (γ=3) | 0.563 | 0.568 |

### 2. YOLO11n — ön işleme varyantları, test kümesi (04)
| Varyant | mAP@0.5 | Silah AP@0.5 |
|---|---|---|
| **medyan** | **0.734** | **0.661** |
| CLAHE | 0.733 | 0.646 |
| histogram eşitleme | 0.728 | 0.639 |
| orijinal (temel model) | 0.723 | 0.639 |
| keskinleştirme | 0.711 | 0.622 |
| karanlık augment | 0.709 | 0.631 |
| düşük çözünürlük ÷4 | 0.704 | 0.614 |
| sadece kenar (Sobel) | 0.693 | 0.617 |
| karanlık (γ=3) | 0.665 | 0.575 |

Görüntüyü iyileştiren ön işlemeler orijinalle aynı düzeyde (±1 puan), bilgi yok eden dönüşümler 2–6 puan kaybettiriyor.
Sızıntılı Roboflow bölmesinde keskinleştirme 0.735 ile en iyi görünüyordu; sızıntısız test kümesinde bu üstünlük kayboldu.

### 2b. Daha büyük model — orijinal veri (04'ün son bölümü)
| Model | Kişi AP@0.5 | Silah AP@0.5 | mAP@0.5 |
|---|---|---|---|
| YOLO11n, 416, 30 epoch (temel) | 0.808 | 0.639 | 0.723 |
| YOLO11s, 416, 100 epoch | 0.836 | 0.697 | 0.766 |
| **YOLO11s, 640, 100 epoch** | **0.837** | **0.707** | **0.772** |
| YOLO11m, 416, 100 epoch | 0.822 | 0.684 | 0.753 |

Modeli büyütmek ön işlemeden çok daha fazla kazandırdı (YOLO11s: +4.3 puan). YOLO11m'nin daha kötü çıkması,
başarıyı artık verinin çeşitliliğinin sınırladığını gösteriyor.

### 3. Dayanıklılık ve restorasyon (05)
- **Karanlık augment** ile eğitilen model, çok karanlık görüntülerde (γ=5) orijinal modelin yaklaşık 2 katı başarı verdi (0.598'e karşı 0.317).
- **Medyan filtre** tuz-biber gürültüsüne karşı modeli neredeyse bağışık yaptı (%20 gürültüde 0.561'e karşı 0.331), ama Gauss gürültüsünde zarar verdi.
- Yeniden eğitim olmadan restorasyon, kaybedilen başarının önemli kısmını geri kazandırdı:
  tuz-biber + medyan kaybın **tamamını**, düşük kontrast + CLAHE **%78**'ini, Gauss gürültü + bilateral **%58**'ini.
- Yanlış filtre zarar verir: tuz-biber gürültüsüne Gauss filtre başarıyı 0.587'den 0.419'a düşürdü.

![Dayanıklılık](sonuclar/05_dayaniklilik_map50.png)
![Restorasyon](sonuclar/05_restorasyon.png)

Ayrıntılı yorumlar her notebook'un sonunda ve `06_sonuclar_ve_demo.ipynb` içindedir.

> Eğitilmiş model ağırlıkları (`runs/`) depoya eklenmemiştir; 04 numaralı notebook çalıştırılarak yeniden üretilebilir.
