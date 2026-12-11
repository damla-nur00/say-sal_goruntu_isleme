# -*- coding: utf-8 -*-
"""01 — Veri Keşfi (Exploratory Data Analysis)

Bu dosya 01_veri_kesfi.ipynb notebook'undan otomatik üretilmiştir; içerik notebook ile aynıdır.
Çalıştırma (proje klasöründen):   python py_dosyalari/01_veri_kesfi.py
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
            plt.figure(n).savefig(_GRAFIK / f"01_veri_kesfi_{_sayac[0]:02d}.png", bbox_inches="tight")
        plt.close("all")
    plt.show = _kaydet_goster


def _goster(x):
    """Notebook'ta hücre sonunda görünen tabloyu konsola yazdırır."""
    if hasattr(x, "data") and hasattr(x, "to_html"):     # pandas Styler
        x = x.data
    print(x.to_string() if hasattr(x, "to_string") else x)
    print()

# %% [markdown]
# # 01 — Veri Keşfi (Exploratory Data Analysis)
#
# **Proje:** Güvenlik kamerası (CCTV) görüntülerinden silah tespiti
# **Veri seti:** Roboflow — *Weapon Detection CCTV v3* (CC BY 4.0), YOLO formatı, 2 sınıf: `person`, `weapon`
#
# Bu notebook'ta veri setini tanıyoruz:
# 1. Bölüm (train/valid/test) ve sınıf dağılımları
# 2. Nesne kutularının boyut ve konum dağılımı
# 3. Piksel yoğunluğu (parlaklık) istatistikleri ve histogramlar
# 4. Veri setinin **zaten gri tonlamalı** olduğunun ve içinde tuz-biber gürültüsü bulunduğunun doğrulanması
# 5. Bölümler arası **veri sızıntısı** kontrolü ve veri setinin **sahneye göre yeniden bölünmesi**
#
# > **Not:** 5. bölümde Roboflow'un hazır bölmesinde ciddi bir veri sızıntısı bulundu ve veri seti sahneye göre yeniden bölündü.
# > 0. bölüm bu bölmeyi en başta uygular; bu yüzden 1–4. bölümlerdeki bölüm istatistikleri **yeni bölmeyi** gösterir. Roboflow'un orijinal bölmesi `sonuclar/01_roboflow_bolme.csv` dosyasında saklanır.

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

# %% [markdown]
# ## 0. Sızıntısız bölmenin uygulanması
#
# Roboflow'un hazır bölmesinde veri sızıntısı var (ayrıntılar 5. bölümde). 5. bölümde hesaplanan **sahneye göre bölme**
# `sonuclar/01_yeni_bolme.csv` dosyasında kayıtlıdır. Bu hücre, veri seti Roboflow'dan yeni indirildiyse görüntüleri ve etiketleri
# bu bölmeye göre `train/`, `valid/`, `test/` klasörlerine **taşır** (hiçbir dosya silinmez). Dosyalar zaten yerindeyse hiçbir şey yapmaz.
# Böylece notebook tek seferde çalıştırıldığında da bütün istatistikler sızıntısız bölmeyi gösterir.

# %%
ORJ, YENI = du.RESULTS / "01_roboflow_bolme.csv", du.RESULTS / "01_yeni_bolme.csv"
if not ORJ.exists():   # Roboflow'un orijinal bölmesini, dosyalar taşınmadan önce kaydet
    pd.DataFrame([dict(dosya=p.name, bolum=s) for s in du.SPLITS for p in du.list_images(s)]).to_csv(ORJ, index=False)
if YENI.exists():
    yb = pd.read_csv(YENI)
    n = du.apply_split(yb.dosya, yb.bolum)
    print(f"Sızıntısız bölme uygulandı: {n} görüntü taşındı" if n else "Dosyalar zaten sızıntısız bölmede.")
else:
    print("01_yeni_bolme.csv yok: bölme 5. bölümde hesaplanıp uygulanacak (sonra notebook'u bir kez daha çalıştırın).")
ob = pd.read_csv(ORJ).bolum.value_counts()
print("Roboflow ilk hali   :", {s: int(ob.get(s, 0)) for s in du.SPLITS})
print("Sızıntısız (şimdiki):", {s: len(du.list_images(s)) for s in du.SPLITS})

# %% [markdown]
# ## 1. Bölüm ve sınıf dağılımı

# %%
rows = []
for split in du.SPLITS:
    imgs = du.list_images(split)
    for p in imgs:
        labs = du.read_labels(du.label_path_for(p))
        for c, xc, yc, w, h in labs:
            rows.append(dict(split=split, file=p.name, cls=du.CLASS_NAMES[c], xc=xc, yc=yc, w=w, h=h))
        if not labs:
            rows.append(dict(split=split, file=p.name, cls=None))
df = pd.DataFrame(rows)
img_counts = df.groupby("split").file.nunique().reindex(du.SPLITS)
cls_counts = df.dropna(subset=["cls"]).groupby(["split", "cls"]).size().unstack().reindex(du.SPLITS)

# Görüntü ve kutu sayıları tek tabloda (kutu = etiketlenmiş nesne; bir görüntüde birden fazla olabilir)
nokta = lambda n: f"{n:,}".replace(",", ".")          # 3618 -> 3.618
tablo = pd.DataFrame({"Bölüm": du.SPLITS,
                      "Görüntü": [nokta(n) for n in img_counts],
                      "person kutusu": [nokta(n) for n in cls_counts["person"]],
                      "weapon kutusu": [nokta(n) for n in cls_counts["weapon"]]})
tablo.loc[len(tablo)] = ["Toplam", nokta(img_counts.sum()), "", ""]
kalin = lambda d: pd.DataFrame([["font-weight: bold" if (r == len(d) - 1 and c in ("Bölüm", "Görüntü"))
                                 or (d.at[r, "Bölüm"] == "test" and c == "weapon kutusu") else ""
                                 for c in d.columns] for r in d.index], index=d.index, columns=d.columns)
_goster(tablo.style.apply(kalin, axis=None).hide(axis="index"))

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
img_counts.plot.bar(ax=ax[0], color="#4c72b0"); ax[0].set_title("Bölümlere göre görüntü sayısı"); ax[0].set_xlabel("")
for i, v in enumerate(img_counts): ax[0].text(i, v, str(v), ha="center", va="bottom")
cls_counts.plot.bar(ax=ax[1], color=["#55a868", "#c44e52"]); ax[1].set_title("Bölümlere göre nesne (kutu) sayısı"); ax[1].set_xlabel("")
plt.tight_layout(); plt.savefig(du.RESULTS / "01_dagilim.png"); plt.show()

# %%
per_img = df.dropna(subset=["cls"]).groupby(["file", "cls"]).size().unstack(fill_value=0)
has_weapon = (per_img.get("weapon", 0) > 0).sum()
print(f"Silah içeren görüntü: {has_weapon} / {df.file.nunique()}  (%{100*has_weapon/df.file.nunique():.1f})")
print(f"Etiketsiz (boş) görüntü: {df.cls.isna().sum()}")
print("\nGörüntü başına nesne sayısı:"); print(per_img.describe().round(2))

# %% [markdown]
# **Yorum:** Eğitim kümesinde `person` ve `weapon` sayıları birbirine yakın (augment edilmiş kopyalar sayesinde).
# Sahneye göre yeniden bölünmüş test kümesinde **338 görüntüde 344 kişi ve 406 silah** var (Roboflow'un bölmesinde test'te yalnızca
# 72 silah vardı; bkz. 5. bölüm). Silah sınıfı için ayrı metrikler (silah AP, silah recall) raporlanacaktır. Silah kutuları kişi
# kutularından belirgin şekilde daha küçüktür (aşağıda), bu da silahı tespit edilmesi daha zor sınıf yapar.

# %% [markdown]
# ## 2. Kutu boyutları ve konumları

# %%
b = df.dropna(subset=["cls"]).copy()
b["alan_%"] = b.w * b.h * 100
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for c, col in zip(du.CLASS_NAMES, ["#55a868", "#c44e52"]):
    s = b[b.cls == c]
    ax[0].hist(s["alan_%"], bins=50, alpha=.6, label=c, color=col, range=(0, 40))
    ax[1].scatter(s.w * 416, s.h * 416, s=3, alpha=.3, label=c, color=col)
ax[0].set_title("Kutu alanı (görüntünün %'si)"); ax[0].legend()
ax[1].set_title("Kutu genişlik-yükseklik (piksel)"); ax[1].set_xlabel("genişlik"); ax[1].set_ylabel("yükseklik"); ax[1].legend()
w = b[b.cls == "weapon"]
h2 = ax[2].hist2d(w.xc, w.yc, bins=20, range=[[0, 1], [0, 1]], cmap="magma"); ax[2].invert_yaxis()
ax[2].set_title("Silah merkezlerinin konum ısı haritası"); plt.colorbar(h2[3], ax=ax[2])
plt.tight_layout(); plt.savefig(du.RESULTS / "01_kutular.png"); plt.show()
print(b.groupby("cls")["alan_%"].describe().round(2))

# %% [markdown]
# **Grafiklerin yorumu:**
#
# **Grafik 1 — Kutu alanı histogramı.** Kırmızı (silah) çubuklar en solda yığılmış: silah kutularının büyük kısmı görüntünün
# yalnızca %1–2'si kadar küçük (silah kutularının yarısı görüntünün %4,7'sinden küçük; kişilerde bu değer %10,7).
# Yeşil (kişi) çubuklar ise daha geniş bir aralığa yayılmış.
#
# **Grafik 2 — Genişlik-yükseklik dağılımı.** Her nokta bir kutu.
# - Kişiler (yeşil) çoğunlukla **uzun ve dar**, yani dikey dikdörtgen: bu bir insan şekli.
# - Silahlar (kırmızı) iki grupta toplanıyor: sol altta **küçük kutular** (CCTV'de uzaktaki silahlar) ve sağda görüntünün
#   **tamamını kaplayan kutular** (yakın çekim tüfek fotoğrafları).
#
# **Grafik 3 — Silah merkezlerinin konum ısı haritası.** Silahlar büyük çoğunlukla **görüntünün ortasında**. Sebebi büyük ihtimalle
# veri setinin önemli bir kısmının internetten alınmış, silahı ortalayan fotoğraflardan oluşması.

# %%
# COCO ölçütüne göre küçük/orta/büyük nesne (416x416 üzerinde piksel alanı)
px = b.w * 416 * b.h * 416
b["boyut"] = pd.cut(px, [0, 32**2, 96**2, 1e9], labels=["küçük (<32²)", "orta", "büyük (>96²)"])
_goster(pd.crosstab(b.cls, b.boyut, normalize="index").round(3) * 100)

# %% [markdown]
# **Tablonun yorumu** (COCO ölçütü: küçük < 32² = 1.024 piksel, orta 32²–96², büyük > 96² = 9.216 piksel; değerler her sınıfın yüzdesi):
# - Kişi kutularının **%65'i büyük**, sadece %9,5'i küçük. İnsanlar görüntüde genelde rahat seçilebilecek büyüklükte.
# - Silah kutularının **%18,6'sı küçük**. Bu oran kişilerdekinin yaklaşık **2 katı**: neredeyse her 5 silahtan biri 32×32 pikselden küçük.
# - Silahların yarısından fazlası (%18,6 + %32,5 = **%51**) küçük veya orta boyda. Kişilerde bu oran %35.
#
# **Sonuç:** COCO standardına göre silahların %18,6'sı küçük nesne, bu oran kişilerdekinin 2 katı. Küçük nesneler tespitin
# en zor kısmı olduğu için **silah, veri setindeki zor sınıf**.

# %% [markdown]
# ## 4. Piksel istatistikleri
#
# README'ye göre Roboflow ön işlemede görüntüleri **gri tonlamaya çevirmiş** ve **%5 piksele tuz-biber gürültüsü** eklemiş.
# Bunu doğrulayalım: (a) R, G, B kanalları birbirine eşit mi? (b) Saf siyah (0) ve saf beyaz (255) piksel oranı ne kadar?

# %%
rng = np.random.default_rng(1)
sample = rng.choice(du.list_images("train"), 300, replace=False)
gray_check, means, stds, sp_ratio = [], [], [], []
hist_sum = np.zeros(256)
for p in sample:
    bgr = cv2.imread(str(p))
    gray_check.append(np.abs(bgr[..., 0].astype(int) - bgr[..., 1]).max() + np.abs(bgr[..., 1].astype(int) - bgr[..., 2]).max())
    g = bgr[..., 0]
    means.append(g.mean()); stds.append(g.std())
    sp_ratio.append(((g <= 3) | (g >= 252)).mean())
    hist_sum += np.bincount(g.ravel(), minlength=256)
print("Kanallar arası maksimum fark (0 ise gri):", max(gray_check))
print(f"Ortalama parlaklık: {np.mean(means):.1f} ± {np.std(means):.1f}")
print(f"Ortalama kontrast (std): {np.mean(stds):.1f}")
print(f"Uç değer (≈0 veya ≈255) piksel oranı: %{100*np.mean(sp_ratio):.2f}")

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].bar(range(256), hist_sum / hist_sum.sum(), width=1, color="gray"); ax[0].set_title("Ortalama gri seviye histogramı")
ax[0].set_xlabel("gri seviye"); ax[0].set_yscale("log")
ax[1].hist(means, bins=40, color="#4c72b0"); ax[1].set_title("Görüntü ortalama parlaklık dağılımı"); ax[1].set_xlabel("ortalama")
ax[2].hist(stds, bins=40, color="#dd8452"); ax[2].set_title("Görüntü kontrast (std) dağılımı"); ax[2].set_xlabel("std")
plt.tight_layout(); plt.savefig(du.RESULTS / "01_histogram.png"); plt.show()

# %% [markdown]
# **Yorum:**
# - Kanallar arası fark 0 → veri seti **zaten siyah-beyaz**. Bu yüzden "renkliyi gri yapıp karşılaştırma" deneyi bu veri setinde anlamsız;
#   bunun yerine *parlaklık, kontrast, gürültü, bulanıklık, çözünürlük, kenar* gibi diğer görüntü işleme etkilerini inceleyeceğiz.
# - Görüntülerde tuz-biber gürültüsü gözle görülüyor → **medyan filtre** bir ön işleme adayı (bkz. 02 ve 05 numaralı notebook'lar).

# %% [markdown]
# ## 5. Veri sızıntısı kontrolü ve sahneye göre yeniden bölme
#
# **Veri sızıntısı:** test kümesindeki bir görüntünün (ya da çok benzerinin) eğitim kümesinde de bulunması. Model o görüntüyü
# ezberlemiş olur ve test sonucu gerçekte olduğundan iyi görünür.
#
# Bu bölümdeki kontroller Roboflow'un **orijinal bölmesi** üzerinde yapılır (`sonuclar/01_roboflow_bolme.csv`).
#
# ### 5.1 Dosya adına göre kontrol
# Roboflow her kaynak görüntüden birden fazla augment kopya üretir. Dosya adındaki `.rf.` öncesi kısım kaynak görüntünün adıdır.

# %%
# Roboflow'un orijinal bölmesi: ilk çalıştırmada kaydedilir; dosyalar yeniden bölündükten sonra da kontroller tekrarlanabilsin diye
ORJ = du.RESULTS / "01_roboflow_bolme.csv"
if not ORJ.exists():
    pd.DataFrame([dict(dosya=p.name, bolum=s) for s in du.SPLITS for p in du.list_images(s)]).to_csv(ORJ, index=False)
rb = pd.read_csv(ORJ)
src = {s: set(rb[rb.bolum == s].dosya.str.split(".rf.").str[0]) for s in du.SPLITS}
for a, c in [("train", "valid"), ("train", "test"), ("valid", "test")]:
    print(f"{a:5s} ∩ {c:5s}: {len(src[a] & src[c]):3d} ortak kaynak adı  ({c} kaynaklarının %{100*len(src[a] & src[c])/len(src[c]):.1f}'i)")
print("Kaynak adı sayıları:", {s: len(v) for s, v in src.items()})
print("Örnek ortak adlar:", sorted(src["train"] & src["test"])[:6])

# %% [markdown]
# **Ad kontrolü yanıltıcı:** ortak adların çoğu `1_png`, `19_jpg`, `107_jpg` gibi **genel dosya adları**. Bunlar farklı
# kaynaklardan gelen, birbirinden tamamen farklı fotoğraflar. Asıl sorun ise ad kontrolünün **göremediği** şey: aynı CCTV
# videosundan alınmış ardışık kareler farklı adlara sahip olduğu halde neredeyse aynı görüntülerdir. Bu yüzden görüntülerin
# **içeriğine** bakan bir kontrol gerekir.
#
# ### 5.2 İçerik benzerliğine göre kontrol
# Her görüntü 32×32'ye küçültülür, tuz-biber gürültüsü 3×3 medyan filtre ile bastırılır ve görüntüler arası
# **normalize korelasyon** hesaplanır (1 = aynı görüntü, 0 = ilgisiz). Roboflow kopyaları yatay aynalanmış olabileceği için
# aynalı hali de karşılaştırılır. Benzerliği **0,75'ten büyük** olan iki görüntü "aynı sahne" sayılır.

# %%
names = rb.dosya.to_numpy()
orj = rb.bolum.to_numpy()                                    # Roboflow'un orijinal bölmesi
paths = [du.find_image(n) for n in names]                     # dosyalar taşınmış olsa da bulunur
n_w = np.array([sum(c == 1 for c, *_ in du.read_labels(du.label_path_for(p))) for p in paths])
X, XF = du.image_embeddings(paths)
S = du.similarity_matrix(X, XF)

def sizinti_tablosu(bolme):
    """Her eşik için: valid/test'te, kendisinden 'önceki' bölümlerde benzeri olan görüntü ve silah sayısı."""
    satir = []
    for esik in [0.75, 0.85, 0.95]:
        r = {"eşik": esik}
        for s, onceki in [("valid", ["train"]), ("test", ["train", "valid"])]:
            m = bolme == s
            benzer = S[np.ix_(m, np.isin(bolme, onceki))].max(1) > esik
            r[f"{s}: görüntü"] = f"{benzer.sum()} / {m.sum()} (%{100*benzer.mean():.0f})"
            r[f"{s}: silah"] = f"{n_w[m][benzer].sum()} / {n_w[m].sum()}"
        satir.append(r)
    return pd.DataFrame(satir).set_index("eşik")

print("Roboflow bölmesi: valid/test görüntülerinden train'de (test için train+valid'de) benzeri olanlar")
_goster(sizinti_tablosu(orj))

# %% [markdown]
# **Yorum:** Roboflow bölmesinde 0,75 eşiğinde test görüntülerinin **%31'inin** (82/264) eğitimde benzeri var ve test'teki
# **72 silahın 45'i** bu görüntülerde. Valid'de oran daha da yüksek (%44). Eşik 0,95'e çıkarılsa bile (neredeyse birebir aynı)
# test görüntülerinin %23'ü sızıntılı. Örneklerdeki çiftler aynı kameranın aynı sahnesinden, birkaç saniye arayla alınmış kareler.
# Model bu sahneleri eğitimde gördüğü için bu bölmeyle ölçülen test başarısı **iyimser** olur.
#
# Ayrıca test'teki en büyük sahneler silahsız CCTV videolarından geliyor: Roboflow'un test kümesinde silah sayısının
# (72) kişi sayısına (378) göre çok az olmasının sebebi de bu.
#
# ### 5.3 Sahne grupları
# Rastgele görüntü bölmek yerine **sahneleri** bölmek gerekir: aynı sahnenin bütün kareleri tek bir bölüme gitmeli.
# Benzer görüntüler **ortalama bağlantılı hiyerarşik kümeleme** ile gruplanır: bir görüntü, bir gruba ancak grubun geneline
# ortalama 0,75'ten fazla benziyorsa katılır. (Tek bağlantılı kümelemede A–B, B–C, C–D… benzerlikleri zincir oluşturup
# alakasız binlerce görüntüyü tek gruba topluyordu.) Aynı kaynak adını taşıyan Roboflow kopyaları da (benzerlikleri > 0,5 ise)
# aynı gruba alınır.

# %%
sahne = du.scene_groups(S, names)
boy = np.bincount(sahne)
print(f"{len(names)} görüntü → {len(boy)} sahne")
print(f"Tek görüntülü sahne: {(boy == 1).sum()},  2–10: {((boy > 1) & (boy <= 10)).sum()},  "
      f"11–40: {((boy > 10) & (boy <= 40)).sum()},  40'tan büyük: {(boy > 40).sum()}")
print("En büyük 5 sahne (görüntü sayısı):", boy[:5].tolist())

# %% [markdown]
# ### 5.4 Sahneye göre yeniden bölme
# Kurallar:
# 1. Bir sahne **bütün halinde** tek bir bölüme gider.
# 2. Başka bir sahneyle benzerliği 0,75'i geçen (sınırda kalan) sahneler ve 40 görüntüden büyük sahneler **train'de** kalır.
#    Böylece valid ve test'teki hiçbir görüntünün eğitimde benzeri olmaz.
# 3. Diğer sahneler rastgele sırayla valid ve test'e dağıtılır; hedef, hem görüntü hem silah sayısında
#    **%80 train / %12 valid / %8 test** oranına yaklaşmaktır (Roboflow bölmesindeki oranlara yakın).
#
# Yeni bölme `sonuclar/01_yeni_bolme.csv` dosyasına kaydedilir ve dosyalar yeni klasörlerine **taşınır** (hiçbir görüntü silinmez).
# Taşıma işlemi tekrar çalıştırılırsa yerinde olan dosyalara dokunmaz.

# %%
yeni = du.scene_split(S, sahne, n_w)
pd.DataFrame(dict(dosya=names, bolum=yeni, roboflow_bolum=orj, sahne=sahne)).to_csv(du.RESULTS / "01_yeni_bolme.csv", index=False)

karsi = pd.DataFrame({
    "Roboflow: görüntü": pd.Series(orj).value_counts(), "Roboflow: silah": pd.Series(n_w).groupby(orj).sum(),
    "Yeni: görüntü": pd.Series(yeni).value_counts(), "Yeni: silah": pd.Series(n_w).groupby(yeni).sum(),
}).reindex(du.SPLITS)
karsi.loc["Toplam"] = karsi.sum()
print("Bölümü değişen görüntü:", (orj != yeni).sum())
_goster(karsi)

# %%
# Dosyaları yeni bölümlerine taşı (görüntü + etiket) ve doğrula
tasinan = du.apply_split(names, yeni)
print(f"Bu çalıştırmada taşınan görüntü: {tasinan}  (0 ise dosyalar zaten yeni bölümlerinde; ilk çalıştırmada 1.379 taşındı)")
diskte = np.array([du.find_image(n).parent.parent.name for n in names])
print("Diskteki bölmeler yeni bölmeyle aynı mı?", bool((diskte == yeni).all()))
print("\nYeni bölmede sızıntı kontrolü (5.2'deki tablonun aynısı):")
_goster(sizinti_tablosu(diskte))

# %% [markdown]
# **Sonuç:** Yeni bölmede valid ve test'teki hiçbir görüntünün eğitimde (0,75 eşiğinde bile) benzeri yok. Test kümesi büyüdü
# (264 → 338 görüntü) ve silah sayısı **72'den 406'ya** çıktı; silah metrikleri artık çok daha fazla örnekle ölçülüyor.
# Bundan sonraki bütün notebook'lar (02–07) bu yeni bölmeyi kullanır.
#
# Not: Sahne gruplaması yaklaşıktır; bazı büyük gruplar birden fazla sahneyi bir araya toplayabilir (ör. sahne 0'da aynı ofisin
# yakın çekimleri). Bu gruplar zaten train'de kaldığı için sızıntıya yol açmaz.
#
# ## Özet
# | Özellik | Değer |
# |---|---|
# | Görüntü boyutu | 416×416, gri tonlamalı (3 kanala kopyalanmış) |
# | Sınıflar | person, weapon |
# | Bölme | Sahneye göre: train 3.594 / valid 489 / test 338 görüntü (Roboflow bölmesinde test'in %31'i sızıntılıydı) |
# | Zorluk | Silahlar kişilerden daha küçük nesneler (%19'u <32² piksel), görüntülerde tuz-biber gürültüsü var |

# %%
# Diskteki (yeni) bölmenin özeti
ozet = []
for s in du.SPLITS:
    labs = [c for p in du.list_images(s) for c, *_ in du.read_labels(du.label_path_for(p))]
    ozet.append(dict(split=s, goruntu=len(du.list_images(s)), person=labs.count(0), weapon=labs.count(1)))
summary = pd.DataFrame(ozet).set_index("split")
summary.to_csv(du.RESULTS / "01_veri_ozeti.csv"); _goster(summary)
