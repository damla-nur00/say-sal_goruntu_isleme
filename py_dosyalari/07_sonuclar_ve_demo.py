# -*- coding: utf-8 -*-
"""07 — Sonuçların Özeti ve Kamera/Video Demosu

Bu dosya 07_sonuclar_ve_demo.ipynb notebook'undan otomatik üretilmiştir; içerik notebook ile aynıdır.
Çalıştırma (proje klasöründen):   python py_dosyalari/07_sonuclar_ve_demo.py
- Tablolar konsola yazdırılır.
- Grafikler sonuclar/ klasörüne kaydedilir; ekranda görmek için:  set GRAFIK_GOSTER=1  (Windows)
- Veri seti (train/ valid/ test/) proje klasöründe olmalıdır; önce 01_veri_kesfi.py çalıştırılmalıdır.
"""
import os, sys
from pathlib import Path
PROJE = Path(__file__).resolve().parent.parent          # dip_utils.py ve veri seti burada
os.chdir(PROJE); sys.path.insert(0, str(PROJE))
sys.stdout.reconfigure(encoding="utf-8")
import matplotlib
if not os.environ.get("GRAFIK_GOSTER"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
_GRAFIK = PROJE / "sonuclar" / "py_grafikler"; _sayac = [0]
if not os.environ.get("GRAFIK_GOSTER"):
    def _kaydet_goster(*a, **k):                         # plt.show() yerine: grafiği dosyaya kaydet
        _GRAFIK.mkdir(parents=True, exist_ok=True)
        for n in plt.get_fignums():
            _sayac[0] += 1
            plt.figure(n).savefig(_GRAFIK / f"07_sonuclar_ve_demo_{_sayac[0]:02d}.png", bbox_inches="tight")
        plt.close("all")
    plt.show = _kaydet_goster


def _goster(x):
    """Notebook'ta hücre sonunda görünen tabloyu konsola yazdırır."""
    if hasattr(x, "data") and hasattr(x, "to_html"):     # pandas Styler
        x = x.data
    print(x.to_string() if hasattr(x, "to_string") else x)
    print()

# %% [markdown]
# # 07 — Sonuçların Özeti ve Kamera/Video Demosu
#
# Bu notebook önceki notebook'larda kaydedilen sonuç tablolarını (`sonuclar/` klasörü) bir araya getirir,
# en iyi sistemi seçer ve bir video dosyası veya web kamerası üzerinde canlı silah tespiti demosu yapar.

# %%
import sys, os
from pathlib import Path
import numpy as np, pandas as pd, cv2
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.cwd()))
import importlib, dip_utils as du
importlib.reload(du)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": False})
def show(imgs, titles=None, cols=4, size=3.2, cmap="gray", suptitle=None, save=None):
    n = len(imgs); rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * size))
    for i, ax in enumerate(np.array(axes).reshape(-1)):
        ax.axis("off")
        if i < n:
            ax.imshow(imgs[i], cmap=cmap, vmin=0, vmax=255) if imgs[i].ndim == 2 else ax.imshow(imgs[i])
            if titles: ax.set_title(titles[i], fontsize=9)
    if suptitle: fig.suptitle(suptitle, fontsize=12)
    plt.tight_layout()
    if save: plt.savefig(du.RESULTS / save, bbox_inches="tight")
    plt.show()

import torch
from ultralytics import YOLO
DEVICE = 0 if torch.cuda.is_available() else "cpu"
hog = pd.read_csv(du.RESULTS / "03_hog_svm_onisleme.csv", index_col=0)
yolo = pd.read_csv(du.RESULTS / "05_yolo_varyant_sonuclari.csv", index_col=0)
rob = pd.read_csv(du.RESULTS / "06_dayaniklilik.csv")
rest = pd.read_csv(du.RESULTS / "06_restorasyon.csv")

# %% [markdown]
# ## 1. Klasik yöntem (HOG+SVM) ile derin öğrenme (YOLO) — ön işleme etkisinin karşılaştırılması

# %%
# Ortak ön işlemeler: her yöntemde orijinale göre değişim (puan)
pairs = {"histogram eşitleme": "hist_esitleme", "CLAHE": "clahe", "medyan 3x3": "medyan", "keskinleştirme": "keskin",
         "düşük çözünürlük /4": "dusuk_coz", "karanlık (γ=3)": "karanlik"}
cmp = pd.DataFrame({
    "HOG+SVM silah F1 Δ": {k: 100 * (hog.loc[k, "silah_F1"] - hog.loc["orijinal", "silah_F1"]) for k in pairs},
    "YOLO silah AP50 Δ": {k: 100 * (yolo.loc[v, "silah_AP50"] - yolo.loc["orijinal", "silah_AP50"]) for k, v in pairs.items()},
    "YOLO mAP50 Δ": {k: 100 * (yolo.loc[v, "mAP50"] - yolo.loc["orijinal", "mAP50"]) for k, v in pairs.items()},
}).round(2)
ax = cmp.plot.barh(figsize=(9, 4.5), color=["#dd8452", "#c44e52", "#4c72b0"])
ax.axvline(0, color="k", lw=.8); ax.set_xlabel("orijinale göre fark (puan)")
ax.set_title("Ön işlemenin etkisi: klasik yöntem vs. YOLO"); plt.tight_layout(); plt.savefig(du.RESULTS / "07_karsilastirma.png"); plt.show()
_goster(cmp)

# %% [markdown]
# ## 2. YOLO varyant sonuçları (test kümesi)

# %%
_goster(yolo.sort_values("mAP50", ascending=False).style.background_gradient(cmap="RdYlGn", subset=["mAP50", "mAP50_95", "silah_AP50", "silah_R"]).format("{:.3f}"))

# %%
# Kişi ve silah sınıfı ayrı ayrı (mAP@0.5 = iki sınıfın ortalaması)
sinif = yolo[["kisi_AP50", "silah_AP50", "mAP50", "silah_P", "silah_R"]].sort_values("mAP50", ascending=False)
sinif.columns = ["Kişi AP@0.5", "Silah AP@0.5", "Ortalama (mAP@0.5)", "Silah isabet (P)", "Silah yakalama (R)"]
_goster(sinif.style.background_gradient(cmap="RdYlGn", axis=0).format("{:.3f}"))

# %% [markdown]
# ### Daha büyük model (orijinal veri, 05'in son bölümü)

# %%
buyuk = pd.read_csv(du.RESULTS / "05_buyuk_model.csv", index_col=0)
tb = buyuk[["kisi_AP50", "silah_AP50", "mAP50", "silah_P", "silah_R"]]
tb.columns = ["Kişi AP@0.5", "Silah AP@0.5", "Ortalama (mAP@0.5)", "Silah isabet (P)", "Silah yakalama (R)"]
_goster(tb.style.background_gradient(cmap="RdYlGn", axis=0).format("{:.3f}"))

# %% [markdown]
# ## 3. Dayanıklılık özeti — en zor koşullarda ortalama mAP@0.5

# %%
worst = rob.groupby(["bozulma", "hat"], sort=False).apply(lambda s: s.mAP50.iloc[-2:].mean(), include_groups=False).unstack()
worst = worst[rob.hat.unique()]
worst.loc["ORTALAMA"] = worst.mean()
_goster(worst.round(3).style.background_gradient(cmap="RdYlGn", axis=None, vmin=0, vmax=1).format("{:.3f}"))

# %%
best_fix = rest[rest.iyilestirme != "yok"].loc[lambda d: d.groupby("bozulma", sort=False).mAP50.idxmax()]
none = rest[rest.iyilestirme == "yok"].set_index("bozulma").mAP50
tbl = best_fix.set_index("bozulma")[["iyilestirme", "mAP50"]].rename(columns={"iyilestirme": "en iyi iyileştirme", "mAP50": "iyileştirilmiş mAP50"})
tbl.insert(0, "bozuk mAP50", none); tbl["temiz mAP50"] = rest.temiz_mAP50.iloc[0]
tbl["kazanç (puan)"] = 100 * (tbl["iyileştirilmiş mAP50"] - tbl["bozuk mAP50"])
_goster(tbl.round(3))

# %% [markdown]
# ## Genel Sonuçlar
#
# **1. Veri seti zaten gri tonlamalı ve gürültülü.** Bu yüzden renk → gri karşılaştırması yerine parlaklık, kontrast, gürültü, bulanıklık,
# çözünürlük ve kenar deneyleri yapıldı (01).
#
# **2. Veri sızıntısı (01):** Roboflow'un hazır bölmesinde test görüntülerinin %31'inin eğitimde neredeyse aynısı vardı (aynı videonun ardışık kareleri).
# Veri seti sahneye göre yeniden bölündü; bütün sonuçlar sızıntısız test kümesinde (338 görüntü, 406 silah) ölçüldü.
# Sızıntılı bölmede en iyi görünen keskinleştirmenin üstünlüğü yeni bölmede kayboldu: **sızıntı, yöntem karşılaştırmasının sonucunu değiştirebiliyor.**
#
# **3. Ön işleme ile eğitim (03, 05):** Temel model **orijinal**: kişi AP@0.5 = 0.808, silah AP@0.5 = 0.639, ortalaması mAP@0.5 = 0.723.
#   Silah, küçük nesne olduğu için her modelde kişiden 15–19 puan daha zor bulunuyor.
# - İki yöntemde de en iyi ön işleme **medyan filtre** oldu: HOG+SVM'de silah F1 0.614 → 0.635, YOLO'da mAP@0.5 0.723 → 0.734 (silah AP 0.639 → 0.661).
#   Veri setindeki tuz-biber gürültüsü temizlendiği için beklenen bir sonuç.
# - CLAHE (0.733) ve histogram eşitleme (0.728) YOLO'da orijinale çok yakın kaldı; keskinleştirme ise iki yöntemde de biraz zarar verdi (YOLO 0.711).
# - Bilgi yok eden dönüşümler başarıyı düşürdü: düşük çözünürlük 0.704, sadece kenar 0.693, karanlık 0.665.
#   Sadece kenar haritasıyla 0.69 elde edilmesi, silah tespitinde **şekil bilgisinin** en önemli ipucu olduğunu gösteriyor.
#
# **4. Dayanıklılık (06):**
# - Karanlık görüntülere karşı en etkili yöntem **eğitimde karanlık augment** oldu (γ=5'te 0.317 → 0.598); temiz görüntüde bedeli sadece 1.4 puan.
# - **Medyan filtre** tuz-biber gürültüsüne karşı modeli neredeyse bağışık yaptı ama Gauss gürültüsünde zarar verdi.
#   Doğru filtre gürültünün türüne göre seçilmeli; yanlış filtre (tuz-bibere Gauss) başarıyı daha da düşürüyor.
# - Yeniden eğitim gerekmeden uygulanan restorasyon, kaybın önemli bir kısmını geri kazandırdı:
#   tuz-biber + medyan kaybın tamamını, düşük kontrast + CLAHE %78'ini, Gauss gürültü + bilateral %58'ini.
# - Hareket bulanıklığı, nesnenin önünün kapanması ve düşük çözünürlük görüntü işleme ile kurtarılamadı.
#
# **5. Daha büyük model (05):** Orijinal veriyle YOLO11n yerine **YOLO11s** ve 100 epoch eğitim ortalamayı 0.723 → 0.766'ya,
# silahı 0.639 → 0.697'ye çıkardı; ön işlemelerin hiçbiri bu kadar fark yaratmadı. 640 piksel eğitimle en iyi sonuç alındı
# (ortalama **0.772**, silah **0.707**). Daha büyük **YOLO11m** ise daha kötü çıktı (0.753): başarıyı artık model boyutu değil
# verinin çeşitliliği sınırlıyor.
#
# **6. Sınırlılıklar:** Her model tek bir tohumla (seed) eğitildi; 1–2 puanlık farklar rastlantısal olabilir.
# Hedeflenen 0.80'e ulaşılamadı (en iyi 0.772). Sonraki adımlar: YOLO'nun parlaklık augment'ini açmak, medyan ön işlemeyi
# büyük modelle birleştirmek ve test sırasında augment (TTA).
#
# **Önerilen sistem:** Temel olarak **orijinal model**. Bunun üzerine geliştirme olarak: gece/gündüz değişken ışıklı CCTV için **karanlık augment** ile eğitim,
# gürültülü kameralarda giriş görüntüsüne **medyan filtre**, soluk/sisli görüntülerde **CLAHE**.

# %% [markdown]
# ## 4. Demo: video dosyası veya web kamerası üzerinde tespit
#
# - `KAYNAK = 0` → bilgisayarın web kamerası; `KAYNAK = "video.mp4"` → video dosyası
# - Varsayılan model en iyi sonucu veren **YOLO11s, 640, 100 epoch** (`"orijinal_yolo11s_e100_640"`, test mAP@0.5 0.772).
#   Temel model için `MODEL = "orijinal"` (YOLO11n, 0.723); ön işlemeli varyantlar da seçilebilir (`"keskin"`, `"clahe"`...).
#   Görüntü önce griye çevrilir (modeller gri görüntülerle eğitildi), sonra modelin eğitimde gördüğü ön işlemenin aynısı uygulanır.
# - Görüntü boyutu modelin eğitildiği boyuttur: YOLO11s için **640**, diğerleri için **416**. 416'da eğitilen modeller 640'ta
#   çalıştırılınca silah AP50 22–29 puan düştü (orijinal 0.639 → 0.384): model nesneleri eğitimde gördüğü boyutlarda arıyor.
# - **Zaman filtresi:** uyarı, silah art arda `ART_ARDA` karede görülünce verilir. Tek karelik yanlış alarmlar böylece elenir.
#   Kutular her karede çizilmeye devam eder, alttaki sayaç filtrenin durumunu gösterir.
# - Pencereyi kapatmak için **q** tuşuna basın (pencereyi X ile kapatmak da döngüyü güvenle bitirir).

# %%
# Terminalden: $env:DEMO="ornek_videolar\soyguncu_tabanca.mp4"  (web kamerası için $env:DEMO="0"), istenirse $env:DEMO_MODEL="orijinal"
KAYNAK = os.environ.get("DEMO", "0")   # "0": web kamerası, ya da video dosyasının yolu
KAYNAK = int(KAYNAK) if KAYNAK.isdigit() else KAYNAK
MODEL = os.environ.get("DEMO_MODEL", "orijinal_yolo11s_e100_640")   # en iyi model (YOLO11s, 640, 100 epoch; test mAP 0.772)
                                      # temel model: "orijinal"; varyantlar: "keskin", "hist_esitleme", "clahe"...
IMGSZ = 640 if MODEL.endswith("_640") else 416   # modelin eğitildiği görüntü boyutu
CONF = 0.35
ART_ARDA = 5               # uyarı için silahın görülmesi gereken ardışık kare sayısı
CALISTIR = "DEMO" in os.environ   # DEMO ortam değişkeni verilince demo açılır (ya da burayı True yapın)

ONISLEME = {"orijinal": lambda g: g, **du.VARIANTS}    # eğitimde kullanılan ön işlemenin aynısı
on_isle = ONISLEME.get(MODEL, ONISLEME["orijinal"])    # büyük modeller ön işlemesiz veriyle eğitildi
model = YOLO(str(du.RUNS / MODEL / "weights" / "best.pt"))
PENCERE = "Silah tespiti (q: cikis)"
if CALISTIR:
    cap = cv2.VideoCapture(KAYNAK)
    seri = 0                                           # silahın görüldüğü ardışık kare sayısı
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok: break
            g = on_isle(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            r = model.predict(du.to3(g), imgsz=IMGSZ, conf=CONF, verbose=False, device=DEVICE)[0]
            out = r.plot()
            n_w = int((r.boxes.cls == 1).sum()) if r.boxes is not None else 0
            seri = seri + 1 if n_w else 0
            if seri >= ART_ARDA:
                cv2.putText(out, f"UYARI: {n_w} SILAH TESPIT EDILDI", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .9, (0, 0, 255), 2)
            cv2.putText(out, f"model: {MODEL}  seri: {min(seri, ART_ARDA)}/{ART_ARDA}", (10, out.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
            cv2.imshow(PENCERE, out)
            if cv2.waitKey(1) & 0xFF == ord("q"): break
            if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1: break   # X ile kapatıldı
    finally:
        cap.release(); cv2.destroyAllWindows()
