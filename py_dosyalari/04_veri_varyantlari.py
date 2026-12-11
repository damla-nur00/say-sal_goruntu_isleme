# -*- coding: utf-8 -*-
"""04 — İşlenmiş Veri Seti Varyantlarının Oluşturulması

Bu dosya 04_veri_varyantlari.ipynb notebook'undan otomatik üretilmiştir; içerik notebook ile aynıdır.
Çalıştırma (proje klasöründen):   python py_dosyalari/04_veri_varyantlari.py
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
            plt.figure(n).savefig(_GRAFIK / f"04_veri_varyantlari_{_sayac[0]:02d}.png", bbox_inches="tight")
        plt.close("all")
    plt.show = _kaydet_goster


def _goster(x):
    """Notebook'ta hücre sonunda görünen tabloyu konsola yazdırır."""
    if hasattr(x, "data") and hasattr(x, "to_html"):     # pandas Styler
        x = x.data
    print(x.to_string() if hasattr(x, "to_string") else x)
    print()

# %% [markdown]
# # 04 — İşlenmiş Veri Seti Varyantlarının Oluşturulması
#
# YOLO modelini farklı ön işlemelerle eğitip karşılaştırmak için veri setinin **tamamına** (train, valid, test)
# aynı işlemi uygulayıp ayrı klasörlere kaydediyoruz. Etiketler değişmez (geometrik işlem yok).
#
# | Varyant | İşlem | Soru |
# |---|---|---|
# | `orijinal` | — (temel model) | Referans başarı |
# | `hist_esitleme` | global histogram eşitleme | Kontrast artırmak yardımcı olur mu? |
# | `clahe` | CLAHE (clip=2, 8×8) | Yerel kontrast iyileştirme yardımcı olur mu? |
# | `medyan` | 3×3 medyan filtre | Tuz-biber gürültüsünü temizlemek yardımcı olur mu? |
# | `keskin` | unsharp masking (k=1) | Kenarları vurgulamak yardımcı olur mu? |
# | `kenar_sobel` | sadece Sobel gradyan büyüklüğü | Sadece şekil/kenar bilgisi yeterli mi? |
# | `dusuk_coz` | 4× küçült + büyüt (104 px) | Düşük çözünürlüklü kamerada ne olur? |
# | `karanlik` | gamma γ=3 | Tamamen karanlık (gece) veriyle ne olur? |
# | `karanlik_aug` | eğitim görüntülerinin yarısı rastgele karartılır, valid/test orijinal | Karanlık augment modeli gece koşullarına dayanıklı yapar mı? (06'da test) |
#
# > Not: Veri seti zaten gri tonlamalı olduğu için "renkli → siyah-beyaz" deneyi yapılamaz.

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

# %%
import time
print("Orijinal veri yaml:", du.original_yaml())
for name in du.VARIANTS:
    t = time.time(); y = du.build_variant(name)
    print(f"{name:15s} -> {y}  ({time.time()-t:.1f} sn)")
t = time.time()
y = du.build_variant("karanlik_aug", fn=lambda im: im, train_fn=du.random_dark)
print(f"{'karanlik_aug':15s} -> {y}  ({time.time()-t:.1f} sn)")

# %%
names = ["orijinal"] + list(du.VARIANTS)
# Varyantların ortalama parlaklık / kontrast istatistikleri
rows = []
for n in names:
    root = du.DATA_ROOT if n == "orijinal" else du.VARIANT_ROOT / n
    ims = [du.imread_gray(p) for p in du.list_images("test", root)[:150]]
    rows.append(dict(varyant=n, ort_parlaklik=np.mean([i.mean() for i in ims]), kontrast_std=np.mean([i.std() for i in ims]),
                     entropi=np.mean([-(lambda h: (h[h > 0] * np.log2(h[h > 0])).sum())(np.bincount(i.ravel(), minlength=256) / i.size) for i in ims])))
_goster(pd.DataFrame(rows).set_index("varyant").round(2))

# %% [markdown]
# **Entropi** görüntüdeki bilgi miktarının (gri seviye çeşitliliğinin) bir ölçüsüdür:
# - **Karartma** (7.06 → 5.80) ve **sadece kenar** (→ 5.39) entropiyi belirgin şekilde düşürür: gri seviyeler dar bir aralığa sıkışır, bilgi kaybolur.
# - **Histogram eşitleme** (→ 7.50) ve **CLAHE** (→ 7.41) gri seviyeleri yaydığı için entropiyi artırır.
# - **Düşük çözünürlük** entropiyi beklenenin aksine biraz artırır (→ 7.10): enterpolasyon tuz-biber piksellerini komşularıyla karıştırıp
#   ara gri seviyeler üretir. Yani entropi artışı her zaman *faydalı* bilgi artışı anlamına gelmez; ince detaylar yine kaybolmuştur.
