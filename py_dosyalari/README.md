# Projenin Python (.py) dosyaları

Bu klasördeki dosyalar, proje klasöründeki notebook'ların (`01_...ipynb` – `07_...ipynb`) **proje adımlarını** içerir
(yalnızca göstermelik örnek görüntü hücreleri çıkarılmıştır; tablolar, deneyler ve sonuç grafikleri aynıdır).
`02_goruntu_isleme_teknikleri.ipynb` yalnızca tekniklerin tek bir örnek görüntü üzerinde gösterimi olduğu için buraya alınmamıştır.
Notebook'taki açıklama (markdown) hücreleri yorum satırı olarak korunmuştur; hücreler `# %%` ile ayrılır
(VS Code veya Spyder'da hücre hücre de çalıştırılabilir). Bütün görüntü işleme fonksiyonları proje klasöründeki
`dip_utils.py` dosyasındadır.

## Çalıştırma sırası
Proje klasöründen (bir üst klasör), sırayla:

```
python py_dosyalari/01_veri_kesfi.py                  # veri keşfi + sızıntısız (sahneye göre) bölmenin uygulanması
python py_dosyalari/03_klasik_yontem_hog_svm.py       # HOG + SVM (~13 dk)
python py_dosyalari/04_veri_varyantlari.py            # ön işlemeli veri varyantları
python py_dosyalari/05_yolo_egitim.py                 # YOLO eğitimleri (GPU ile ~1 saat + büyük modeller ~3 saat)
python py_dosyalari/06_dayaniklilik_testleri.py       # bozulma ve restorasyon testleri (~15 dk)
python py_dosyalari/07_sonuclar_ve_demo.py            # sonuçların özeti (+ kamera/video demosu)
```

- **Veri seti:** Roboflow *Weapon Detection CCTV v3* (YOLOv8 formatı); `train/`, `valid/`, `test/` klasörleri proje klasöründe olmalı.
- **Tablolar** konsola yazdırılır; **grafikler** `sonuclar/` ve `sonuclar/py_grafikler/` klasörlerine kaydedilir.
  Grafikleri pencerede görmek için çalıştırmadan önce `set GRAFIK_GOSTER=1` (Windows) yazın.
- Eğitilmiş modeller (`runs/`) varsa eğitim atlanır, sadece ölçüm yapılır.
- **Demo** (PowerShell, proje klasöründen; pencereyi kapatmak için **q**):
  ```
  $env:DEMO="ornek_videolar\soyguncu_tabanca.mp4"; python py_dosyalari/07_sonuclar_ve_demo.py   # video dosyası
  $env:DEMO="0"; python py_dosyalari/07_sonuclar_ve_demo.py                                        # web kamerası
  $env:DEMO_MODEL="orijinal"     # isteğe bağlı: temel model (varsayılan en iyi model YOLO11s 640)
  Remove-Item Env:DEMO, Env:DEMO_MODEL -ErrorAction SilentlyContinue                                # demoyu kapat
  ```

## Gereksinimler
Proje klasöründe:

```bash
py -3.12 -m venv .venv                 # sanal ortam (Python 3.12)
.venv\Scripts\activate                 # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt        # sonuçların üretildiği sürümler (PyTorch: CUDA 12.8 / NVIDIA GPU)
```
