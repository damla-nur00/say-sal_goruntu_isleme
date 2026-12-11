# -*- coding: utf-8 -*-
"""03 — Klasik Yöntem: HOG Öznitelikleri + SVM

Bu dosya 03_klasik_yontem_hog_svm.ipynb notebook'undan otomatik üretilmiştir; içerik notebook ile aynıdır.
Çalıştırma (proje klasöründen):   python py_dosyalari/03_klasik_yontem_hog_svm.py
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
            plt.figure(n).savefig(_GRAFIK / f"03_klasik_yontem_hog_svm_{_sayac[0]:02d}.png", bbox_inches="tight")
        plt.close("all")
    plt.show = _kaydet_goster


def _goster(x):
    """Notebook'ta hücre sonunda görünen tabloyu konsola yazdırır."""
    if hasattr(x, "data") and hasattr(x, "to_html"):     # pandas Styler
        x = x.data
    print(x.to_string() if hasattr(x, "to_string") else x)
    print()

# %% [markdown]
# # 03 — Klasik Yöntem: HOG Öznitelikleri + SVM
#
# Derin öğrenmeden önce **klasik görüntü işleme** yaklaşımını deniyoruz:
#
# 1. Etiketli kutulardan **person**, **weapon** ve rastgele **arka plan** kırpımları çıkarılır (64×64).
# 2. Her kırpımdan **HOG (Histogram of Oriented Gradients)** öznitelik vektörü hesaplanır.
#    HOG, görüntüyü küçük hücrelere bölüp her hücrede kenar yönlerinin histogramını çıkarır → nesnenin **şekil** bilgisini yakalar.
# 3. Doğrusal **SVM** sınıflandırıcı eğitilir.
# 4. **Aynı deney farklı ön işlemelerle tekrarlanır** (histogram eşitleme, CLAHE, medyan, keskinleştirme, karartma ...)
#    ve ön işlemenin klasik yönteme etkisi ölçülür.
#
# Bu yöntem çok hızlı olduğu için birçok ön işleme ve parametre denemesi yapmamıza imkân verir.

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

from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
import time
CLS3 = ["person", "weapon", "arka_plan"]
PATCH = 64

# %% [markdown]
# ## 1. Kırpımların (patch) çıkarılması
#
# Kırpım koordinatları bir kez belirlenir; her ön işleme varyantında **aynı bölgeler** kullanılır, böylece karşılaştırma adil olur.

# %%
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)

def crop_specs(split, seed=0):
    """Her görüntü için [(x0,y0,x1,y1,sınıf), ...] listesi."""
    rng = np.random.default_rng(seed); specs = {}
    for p in du.list_images(split):
        H = W = 416; boxes = []
        for c, xc, yc, w, h in du.read_labels(du.label_path_for(p)):
            x0, y0 = int((xc - w/2) * W), int((yc - h/2) * H); x1, y1 = int((xc + w/2) * W), int((yc + h/2) * H)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if x1 - x0 >= 12 and y1 - y0 >= 12:
                boxes.append((x0, y0, x1, y1, c))
        s = list(boxes)
        for _ in range(20):  # 1 arka plan kırpımı: hiçbir kutuyla örtüşmeyen
            sz = int(rng.integers(48, 160)); x0, y0 = rng.integers(0, W - sz, 2)
            cand = (x0, y0, x0 + sz, y0 + sz)
            if all(iou(cand, b) < 0.05 for b in boxes):
                s.append((*cand, 2)); break
        specs[p] = s
    return specs

specs = {s: crop_specs(s) for s in ["train", "test"]}
for s in specs:
    ys = [c[4] for v in specs[s].values() for c in v]
    print(s, {CLS3[k]: ys.count(k) for k in range(3)})

# %%
def extract(split, prep=lambda x: x):
    """prep: tüm görüntüye uygulanacak ön işleme. Kırpımlar ve etiketler döner."""
    X, y = [], []
    for p, s in specs[split].items():
        im = prep(du.imread_gray(p))
        for x0, y0, x1, y1, c in s:
            X.append(cv2.resize(im[y0:y1, x0:x1], (PATCH, PATCH), interpolation=cv2.INTER_AREA)); y.append(c)
    return np.array(X), np.array(y)

Xtr_img, ytr = extract("train"); Xte_img, yte = extract("test")

# %%
def hog_feats(X, ppc=8, ori=9):
    return np.array([hog(x, orientations=ori, pixels_per_cell=(ppc, ppc), cells_per_block=(2, 2)) for x in X])

def run(Xtr, Xte, C=0.01):
    clf = make_pipeline(StandardScaler(), LinearSVC(C=C, max_iter=5000))
    t = time.time(); clf.fit(Xtr, ytr); pred = clf.predict(Xte)
    return dict(dogruluk=accuracy_score(yte, pred), makro_F1=f1_score(yte, pred, average="macro"),
                silah_recall=recall_score(yte, pred, labels=[1], average=None)[0],
                silah_F1=f1_score(yte, pred, labels=[1], average=None)[0], sure_sn=time.time() - t), pred, clf

# %% [markdown]
# ## 3. Öznitelik karşılaştırması: ham pikseller vs. HOG

# %%
res = {}
raw = lambda X, s=16: np.array([cv2.resize(x, (s, s)).ravel() / 255.0 for x in X])
res["ham piksel 16x16"], _, _ = run(raw(Xtr_img), raw(Xte_img))
res["ham piksel 32x32"], _, _ = run(raw(Xtr_img, 32), raw(Xte_img, 32))
for ppc in [16, 8, 4]:
    res[f"HOG hücre={ppc}px"], _, _ = run(hog_feats(Xtr_img, ppc), hog_feats(Xte_img, ppc))
feat_df = pd.DataFrame(res).T.round(3); _goster(feat_df)

# %% [markdown]
# **Yorum:** Ham piksel değerleri parlaklık ve konuma çok duyarlıdır; HOG ise gradyan yönlerini kullandığı için şekli
# daha iyi temsil eder. Hücre boyutu küçüldükçe daha ince detay yakalanır ama öznitelik boyutu artar.

# %% [markdown]
# ## 4. Ön işleme deneyleri
#
# Aynı HOG+SVM hattı, görüntülere farklı ön işlemeler uygulanarak tekrar eğitilip test ediliyor.

# %%
PREPS = {
    "orijinal":              lambda x: x,
    "histogram eşitleme":    du.hist_eq,
    "CLAHE":                 du.clahe,
    "medyan 3x3":            lambda x: du.median(x, 3),
    "Gauss bulanık 5x5":     lambda x: du.gaussian_blur(x, 5),
    "keskinleştirme":        lambda x: du.unsharp(x, 1.0),
    "medyan + CLAHE":        lambda x: du.clahe(du.median(x, 3)),
    "düşük çözünürlük /4":   lambda x: du.low_res(x, 4),
    "karanlık (γ=3)":        lambda x: du.gamma(x, 3),
    "karanlık + CLAHE":      lambda x: du.clahe(du.gamma(x, 3)),
    "negatif":               du.negative,
}
prep_res, preds = {}, {}
for name, f in PREPS.items():
    a, _ = extract("train", f); b, _ = extract("test", f)
    prep_res[name], preds[name], _ = run(hog_feats(a), hog_feats(b))
    print(f"{name:22s} doğruluk={prep_res[name]['dogruluk']:.3f}  silah F1={prep_res[name]['silah_F1']:.3f}")
prep_df = pd.DataFrame(prep_res).T.round(3)
prep_df.to_csv(du.RESULTS / "03_hog_svm_onisleme.csv"); _goster(prep_df)

# %%
d = prep_df.sort_values("makro_F1")
fig, ax = plt.subplots(figsize=(9, 5))
y = np.arange(len(d))
ax.barh(y - .2, d.makro_F1, .4, label="makro F1", color="#4c72b0")
ax.barh(y + .2, d.silah_F1, .4, label="silah F1", color="#c44e52")
ax.set_yticks(y); ax.set_yticklabels(d.index); ax.axvline(prep_df.loc["orijinal", "makro_F1"], color="gray", ls="--", lw=1)
ax.set_xlim(max(0, d[["makro_F1", "silah_F1"]].values.min() - .1), 1); ax.legend(); ax.set_title("HOG + SVM: ön işlemenin etkisi")
for i, v in enumerate(d.makro_F1): ax.text(v + .003, i - .2, f"{v:.3f}", va="center", fontsize=8)
plt.tight_layout(); plt.savefig(du.RESULTS / "03_hog_svm_onisleme.png"); plt.show()

# %% [markdown]
# ## 5. En iyi ön işleme için karışıklık matrisi

# %%
best = prep_df.makro_F1.idxmax(); print("En iyi:", best)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
for a, k in zip(ax, ["orijinal", best]):
    ConfusionMatrixDisplay(confusion_matrix(yte, preds[k], normalize="true"), display_labels=CLS3).plot(ax=a, values_format=".2f", colorbar=False, cmap="Blues")
    a.set_title(k)
plt.tight_layout(); plt.savefig(du.RESULTS / "03_karisiklik.png"); plt.show()
print(classification_report(yte, preds[best], target_names=CLS3, digits=3))

# %% [markdown]
# ## Sonuç
#
# - **HOG, ham piksellerden çok daha iyi:** doğruluk 0.49 → 0.64, silah F1 0.46 → 0.61. Gradyan tabanlı şekil bilgisi silah tespiti için anlamlı.
#   HOG hücre boyutu küçüldükçe (4 px) başarı *düştü* (doğruluk 0.596) ve süre 6 kat arttı: çok ince hücreler gürültüyü de öznitelik olarak öğreniyor.
# - **En iyi ön işleme medyan filtre** oldu (doğruluk 0.637 → 0.664, silah F1 0.614 → 0.635).
#   Veri setinde tuz-biber gürültüsü olduğu için bu beklenen bir sonuç: medyan filtre sahte gradyanları temizliyor.
# - **Histogram eşitleme ve keskinleştirme zarar verdi** (silah F1 0.598 ve 0.580): ikisi de gürültüyü ve arka plan dokusunu güçlendirip
#   HOG'a sahte kenarlar ekliyor. CLAHE orijinale yakın kaldı (0.611); HOG blok normalizasyonu zaten yerel kontrastı dengelediği için ek fayda sağlamadı.
# - **Karartma en büyük kaybı yarattı** (doğruluk 0.563). Karartılmış görüntüye CLAHE uygulamak kaybı geri getirmedi (0.555):
#   kuantizasyonla kaybolan gri seviye bilgisi geri getirilemiyor.
# - **Negatif** görüntü sonucu neredeyse değiştirmedi (0.639); çünkü HOG gradyanın yönünü 0-180° arasında (işaretsiz) kullanır, ters çevirme gradyan büyüklüğünü değiştirmez.
# - Klasik yöntem yalnızca **önceden kırpılmış** bölgeleri sınıflandırır; tam tespit (nesnenin yerini bulma) için kayan pencere gerekir ve çok yavaştır.
#   Bu yüzden sonraki aşamada **YOLO** tabanlı derin öğrenme modeli kullanılacak.
