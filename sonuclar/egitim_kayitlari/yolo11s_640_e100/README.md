# Eğitim kaydı — YOLO11s, 640 piksel, 100 epoch (orijinal veri)

Projedeki en iyi model. 05 numaralı notebook'un son bölümünde ("Daha büyük model ve daha uzun eğitim") özetlenir.
Eğitilmiş ağırlıklar: `runs/orijinal_yolo11s_e100_640/weights/best.pt` (depoya eklenmez, 19 MB).

## Kim, ne zaman, nerede
| | |
|---|---|
| Tarih | 10 Aralık 2026, 21:48 – 22:58 (eğitim 70.3 dk) + test ölçümü |
| Donanım | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), şarja takılı |
| Yazılım | Python 3.12.10, torch 2.11.0+cu128, Ultralytics 8.4.230 |
| Başlangıç modeli | `yolo11s.pt` (COCO ön-eğitimli, 9.4 M parametre, 21.4 GFLOPs) |
| Veri | Orijinal veri (ön işleme yok), 01'deki **sızıntısız sahne bölmesi**: train 3594 / valid 489 / test 338 görüntü |

## Adımlar
1. `yolo11s.pt` indirildi (Ultralytics GitHub sürümü v8.4.0).
2. Eğitim komutu (bu klasördeki `egitim_scripti.py`):
   ```
   python egitim_scripti.py <proje_klasoru> yolo11s.pt 100 orijinal_yolo11s_e100_640 640 16
   ```
   05'teki varyant eğitimleriyle **aynı ayarlar**; farklı olan yalnızca model, epoch (30 → 100), görüntü boyutu (416 → 640) ve batch (32 → 16, bellek için):
   `seed=0, deterministic=True, hsv_h=hsv_s=hsv_v=0 (parlaklık augment'i kapalı), patience=0, optimizer=auto (Ultralytics AdamW'yi seçti, lr=0.001667; lr0=0.01 bu durumda kullanılmaz), mosaic=1.0 (son 10 epoch kapalı), fliplr=0.5, scale=0.5, translate=0.1`.
   Bütün ayarların tam listesi: `args.yaml`.
3. Her epoch sonunda doğrulama (valid) kümesinde ölçüm yapıldı → `results.csv`, `results.png`.
4. Eğitim bitince en iyi ağırlık (`best.pt`, Ultralytics'in doğrulama ölçütüne göre seçilir) **test** kümesinde 640 pikselde ölçüldü
   (`dip_utils.yolo_eval`).

## Epoch'lara göre ilerleme (doğrulama kümesi)
| epoch | süre (dk) | train box kaybı | val box kaybı | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|---|
| 1 | 1.4 | 1.659 | 2.951 | 0.097 | 0.131 | 0.046 | 0.014 |
| 10 | 7.5 | 1.493 | 1.880 | 0.519 | 0.433 | 0.437 | 0.209 |
| 20 | 14.4 | 1.330 | 1.893 | 0.573 | 0.436 | 0.456 | 0.210 |
| 30 | 21.3 | 1.244 | 1.592 | 0.711 | 0.569 | 0.630 | 0.339 |
| 40 | 28.2 | 1.157 | 1.534 | 0.761 | 0.601 | 0.686 | 0.383 |
| 50 | 35.1 | 1.100 | 1.486 | 0.779 | 0.645 | 0.726 | 0.412 |
| 60 | 42.3 | 1.040 | 1.425 | 0.816 | 0.668 | 0.750 | 0.441 |
| 70 | 49.3 | 0.992 | 1.467 | 0.786 | 0.679 | 0.751 | 0.437 |
| 80 | 56.1 | 0.928 | 1.380 | 0.831 | 0.692 | 0.768 | 0.469 |
| 90 | 62.9 | 0.873 | 1.383 | 0.824 | 0.693 | 0.773 | 0.478 |
| 100 | 69.9 | 0.768 | 1.368 | 0.869 | 0.680 | 0.783 | 0.489 |

En yüksek doğrulama mAP@0.5: **0.789 (epoch 98)**. Bütün epoch'lar: `results.csv`.

## Test sonucu (sızıntısız test kümesi, 640 piksel)
| Kişi AP@0.5 | Silah AP@0.5 | mAP@0.5 | mAP@0.5:0.95 | Silah P | Silah R |
|---|---|---|---|---|---|
| 0.837 | 0.707 | **0.772** | 0.478 | 0.791 | 0.628 |

## Not: atlanan görüntüler
Ultralytics, etiket dosyasında kutu satırlarıyla çokgen (segment) satırları karışık olan görüntüleri "bozuk" sayıp **atlıyor**:
train 15, valid 3, test 2 görüntü (Roboflow veri setinden gelen etiket hatası). Bu yüzden test ölçümü 338 yerine **336 görüntü / 744 nesne**
üzerinden yapıldı. Aynı durum projedeki bütün YOLO modelleri için geçerli olduğu için karşılaştırmalar etkilenmez. Atlanan dosyalar
`egitim_konsol_kaydi.txt` içinde "ignoring corrupt image/label" satırlarında listelidir.

## Bu klasördeki dosyalar
| Dosya | İçerik |
|---|---|
| `egitim_konsol_kaydi.txt` | Eğitimin konsol çıktısı (ilerleme çubukları ayıklanmış): ayarlar, model mimarisi, veri tarama, her epoch, test ölçümü |
| `egitim_scripti.py` | Eğitimi ve test ölçümünü yapan script |
| `args.yaml` | Ultralytics'in kaydettiği bütün eğitim ayarları |
| `results.csv` / `results.png` | Her epoch'un kayıp ve doğrulama metrikleri, grafik hali |
| `BoxPR_curve.png`, `BoxF1_curve.png` | Doğrulama kümesinde precision–recall ve F1 eğrileri |
| `confusion_matrix_normalized.png` | Doğrulama kümesinde karışıklık matrisi |
| `labels.jpg` | Eğitim etiketlerinin dağılımı |
| `train_batch0.jpg` | Eğitimin ilk adımındaki augment edilmiş görüntüler (mosaic) |
| `val_batch0_labels.jpg` / `val_batch0_pred.jpg` | Doğrulama görüntülerinde gerçek etiketler ve modelin tahminleri |
