# -*- coding: utf-8 -*-
"""06 — Dayanıklılık (Robustness) Testleri ve Görüntü Restorasyonu

Bu dosya 06_dayaniklilik_testleri.ipynb notebook'undan otomatik üretilmiştir; içerik notebook ile aynıdır.
Çalıştırma (proje klasöründen):   python py_dosyalari/06_dayaniklilik_testleri.py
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
            plt.figure(n).savefig(_GRAFIK / f"06_dayaniklilik_testleri_{_sayac[0]:02d}.png", bbox_inches="tight")
        plt.close("all")
    plt.show = _kaydet_goster


def _goster(x):
    """Notebook'ta hücre sonunda görünen tabloyu konsola yazdırır."""
    if hasattr(x, "data") and hasattr(x, "to_html"):     # pandas Styler
        x = x.data
    print(x.to_string() if hasattr(x, "to_string") else x)
    print()

if __name__ == "__main__":   # Windows: YOLO veri yükleyici işçileri bu dosyayı yeniden içe aktarır
    # %% [markdown]
    # # 06 — Dayanıklılık (Robustness) Testleri ve Görüntü Restorasyonu
    #
    # Gerçek kamera görüntüleri eğitim verisinden farklı olabilir: gece çekimi, sensör gürültüsü, bulanıklık, düşük çözünürlük,
    # yoğun sıkıştırma... Bu notebook'ta:
    #
    # 1. **Bozulma testleri:** test görüntülerine artan şiddette bozulma uygulayıp modellerin başarısının nasıl düştüğünü ölçüyoruz.
    # 2. **Hat (pipeline) karşılaştırması:** aynı bozulmalara karşı dört farklı sistem:
    #    - `orijinal model` — orijinal veriyle eğitilmiş, ön işleme yok
    #    - `CLAHE hattı` — CLAHE verisiyle eğitilmiş model, test görüntüsüne de önce CLAHE uygulanıyor
    #    - `medyan hattı` — medyan filtreli veriyle eğitilmiş model, test görüntüsüne de medyan uygulanıyor
    #    - `karanlık augment` — eğitimde görüntülerin yarısı rastgele karartılmış model
    # 3. **Restorasyon:** orijinal modelin önüne bir görüntü iyileştirme adımı koyarak (ör. karanlık görüntüye CLAHE,
    #    gürültülü görüntüye medyan) kaybedilen başarının ne kadarının geri kazanılabildiğini ölçüyoruz.
    #
    # > Ön koşul: 05 numaralı notebook ile modeller eğitilmiş olmalı.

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

    import torch, time
    from ultralytics import YOLO
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
    W = lambda n: du.RUNS / n / "weights" / "best.pt"
    PIPES = {
        "orijinal model":   (W("orijinal"), lambda x: x),
        "CLAHE hattı":      (W("clahe"), du.clahe),
        "medyan hattı":     (W("medyan"), lambda x: du.median(x, 3)),
        "karanlık augment": (W("karanlik_aug"), lambda x: x),
    }
    models = {k: YOLO(str(w)) for k, (w, _) in PIPES.items()}

    # %% [markdown]
    # ## 1. Bozulmalar ve seviyeleri

    # %%
    # Her bozulma: (fonksiyon(img, seviye, i), seviyeler). i: görüntü indeksi (gürültü tohumu için)
    DEG = {
        "karartma (gamma γ)":      (lambda x, v, i: du.gamma(x, v), [1, 1.5, 2, 3, 4, 5]),
        "parlaklık çarpanı":       (lambda x, v, i: du.brightness(x, v), [1, .7, .5, .3, .15]),
        "kontrast azaltma (α)":    (lambda x, v, i: du.contrast(x, v), [1, .6, .4, .25, .15]),
        "Gauss gürültü (σ)":       (lambda x, v, i: du.gaussian_noise(x, v, seed=i), [0, 10, 20, 35, 50]),
        "tuz-biber (oran)":        (lambda x, v, i: du.salt_pepper(x, v, seed=i), [0, .02, .05, .1, .2]),
        "Gauss bulanıklık (k)":    (lambda x, v, i: du.gaussian_blur(x, v), [1, 5, 9, 15, 21]),
        "hareket bulanıklığı (k)": (lambda x, v, i: du.motion_blur(x, v) if v > 1 else x, [1, 5, 9, 15, 25]),
        "düşük çözünürlük (÷)":    (lambda x, v, i: du.low_res(x, v), [1, 2, 3, 4, 6, 8]),
        "JPEG kalite":             (lambda x, v, i: du.jpeg(x, v), [95, 40, 20, 10, 5]),
        "kapatma (alan oranı)":    (lambda x, v, i: du.occlusion(x, v, seed=i), [0, .05, .1, .2, .3]),
    }

    # %% [markdown]
    # ## 2. Bozulma testleri (birkaç dakika sürer, sonuçlar CSV'ye kaydedilir)

    # %%
    CSV = du.RESULTS / "06_dayaniklilik.csv"
    if CSV.exists():
        rob = pd.read_csv(CSV)
    else:
        rows, t0 = [], time.time()
        for dname, (f, levels) in DEG.items():
            for lv in levels:
                for pname, (w, prep) in PIPES.items():
                    y = du.make_eval_set(lambda x, i: prep(f(x, lv, i)))
                    r = du.yolo_eval(models[pname], y, device=DEVICE)
                    rows.append(dict(bozulma=dname, seviye=lv, hat=pname, **r))
                print(f"{dname:25s} {lv:<5} | " + " | ".join(f"{q['hat']}: {q['mAP50']:.3f}" for q in rows[-len(PIPES):]) + f"   ({time.time()-t0:.0f} sn)")
        rob = pd.DataFrame(rows); rob.to_csv(CSV, index=False)
    _goster(rob.head())

    # %%
    def plot_rob(metric, title, fname):
        ds = list(DEG); n = len(ds); cols = 5
        fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(19, 7.5), sharey=True)
        for ax, d in zip(axes.ravel(), ds):
            s = rob[rob.bozulma == d]
            for pname in PIPES:
                q = s[s.hat == pname]
                ax.plot(range(len(q)), q[metric], "o-", ms=4, label=pname, lw=2 if pname == "orijinal model" else 1.3)
            ax.set_xticks(range(len(q))); ax.set_xticklabels([str(v) for v in q.seviye], fontsize=8)
            ax.set_title(d, fontsize=10); ax.set_ylim(0, 1); ax.grid(alpha=.3)
        axes[0, 0].legend(fontsize=8); axes[0, 0].set_ylabel(metric); axes[1, 0].set_ylabel(metric)
        fig.suptitle(title, fontsize=13); plt.tight_layout(); plt.savefig(du.RESULTS / fname); plt.show()

    plot_rob("mAP50", "Bozulma şiddetine göre mAP@0.5 (soldan sağa: bozulma artıyor)", "06_dayaniklilik_map50.png")
    _goster(plot_rob("silah_AP50", "Bozulma şiddetine göre SİLAH AP@0.5", "06_dayaniklilik_silah.png"))

    # %%
    # Özet: her bozulmanın en şiddetli 2 seviyesinde ortalama mAP50
    worst = rob.groupby(["bozulma", "hat"]).apply(lambda s: s.sort_index().mAP50.iloc[-2:].mean(), include_groups=False).unstack()
    worst = worst[list(PIPES)]
    worst.loc["ORTALAMA"] = worst.mean()
    _goster(worst.round(3).style.background_gradient(cmap="RdYlGn", axis=1, vmin=0, vmax=1).format("{:.3f}"))

    # %% [markdown]
    # ## 3. Restorasyon: orijinal modelin önüne görüntü iyileştirme eklemek
    #
    # Model **yeniden eğitilmeden**, bozulmuş görüntü önce klasik görüntü işleme ile iyileştirilip sonra modele veriliyor.

    # %%
    REST = {
        "karanlık (γ=3)": (lambda x, i: du.gamma(x, 3), {
            "yok": lambda x: x, "hist. eşitleme": du.hist_eq, "CLAHE": lambda x: du.clahe(x, 3),
            "otomatik gamma": du.auto_gamma, "oto. gamma + CLAHE": lambda x: du.clahe(du.auto_gamma(x), 2)}),
        "çok karanlık (γ=5)": (lambda x, i: du.gamma(x, 5), {
            "yok": lambda x: x, "hist. eşitleme": du.hist_eq, "CLAHE": lambda x: du.clahe(x, 3),
            "otomatik gamma": du.auto_gamma, "oto. gamma + CLAHE": lambda x: du.clahe(du.auto_gamma(x), 2)}),
        "düşük kontrast (α=0.25)": (lambda x, i: du.contrast(x, .25), {
            "yok": lambda x: x, "hist. eşitleme": du.hist_eq, "CLAHE": lambda x: du.clahe(x, 3)}),
        "tuz-biber (p=0.1)": (lambda x, i: du.salt_pepper(x, .1, seed=i), {
            "yok": lambda x: x, "medyan 3x3": lambda x: du.median(x, 3), "medyan 5x5": lambda x: du.median(x, 5),
            "Gauss 5x5": lambda x: du.gaussian_blur(x, 5)}),
        "Gauss gürültü (σ=35)": (lambda x, i: du.gaussian_noise(x, 35, seed=i), {
            "yok": lambda x: x, "Gauss 5x5": lambda x: du.gaussian_blur(x, 5), "medyan 5x5": lambda x: du.median(x, 5),
            "bilateral": lambda x: du.bilateral(x, 9, 75, 75)}),
        "bulanık (k=9)": (lambda x, i: du.gaussian_blur(x, 9), {
            "yok": lambda x: x, "unsharp k=1": lambda x: du.unsharp(x, 1), "unsharp k=2": lambda x: du.unsharp(x, 2),
            "Laplace keskinleştirme": du.laplacian_sharpen}),
        "düşük çözünürlük (÷4)": (lambda x, i: du.low_res(x, 4), {
            "yok": lambda x: x, "unsharp k=1": lambda x: du.unsharp(x, 1), "unsharp k=2": lambda x: du.unsharp(x, 2)}),
    }
    CSV2 = du.RESULTS / "06_restorasyon.csv"
    if CSV2.exists():
        rest = pd.read_csv(CSV2)
    else:
        rows = []
        clean = du.yolo_eval(models["orijinal model"], du.make_eval_set(lambda x, i: x), device=DEVICE)
        for dname, (deg, fixes) in REST.items():
            for fname, fix in fixes.items():
                r = du.yolo_eval(models["orijinal model"], du.make_eval_set(lambda x, i: fix(deg(x, i))), device=DEVICE)
                rows.append(dict(bozulma=dname, iyilestirme=fname, **r, temiz_mAP50=clean["mAP50"]))
                print(f"{dname:25s} + {fname:22s} mAP50={r['mAP50']:.3f}  silah AP50={r['silah_AP50']:.3f}")
        rest = pd.DataFrame(rows); rest.to_csv(CSV2, index=False)

    # %%
    # Geri kazanım oranı = (iyileştirilmiş - bozuk) / (temiz - bozuk)
    def recov(s):
        bad = s[s.iyilestirme == "yok"].mAP50.iloc[0]
        s = s.copy(); s["geri_kazanım_%"] = 100 * (s.mAP50 - bad) / max(s.temiz_mAP50.iloc[0] - bad, 1e-6)
        return s
    rest2 = pd.concat([recov(s) for _, s in rest.groupby("bozulma", sort=False)])
    _goster(rest2[["bozulma", "iyilestirme", "mAP50", "silah_AP50", "silah_R", "geri_kazanım_%"]].round(3))

    # %%
    ds = list(REST); cols = 4
    fig, axes = plt.subplots(int(np.ceil(len(ds) / cols)), cols, figsize=(19, 8))
    clean_map = rest.temiz_mAP50.iloc[0]
    for ax, d in zip(axes.ravel(), ds):
        s = rest[rest.bozulma == d]
        colors = ["#8c8c8c"] + ["#55a868" if v > s.mAP50.iloc[0] else "#c44e52" for v in s.mAP50.iloc[1:]]
        ax.bar(range(len(s)), s.mAP50, color=colors)
        ax.axhline(clean_map, color="k", ls="--", lw=1, label="temiz görüntü")
        ax.set_xticks(range(len(s))); ax.set_xticklabels(s.iyilestirme, rotation=30, ha="right", fontsize=8)
        ax.set_title(d, fontsize=10); ax.set_ylim(0, 1)
        for i, v in enumerate(s.mAP50): ax.text(i, v + .01, f"{v:.2f}", ha="center", fontsize=8)
    for ax in axes.ravel()[len(ds):]: ax.axis("off")
    axes[0, 0].legend(fontsize=8); fig.suptitle("Restorasyon: orijinal model + görüntü iyileştirme (mAP@0.5; gri = iyileştirme yok)")
    plt.tight_layout(); plt.savefig(du.RESULTS / "06_restorasyon.png"); plt.show()

    # %% [markdown]
    # ## Yorum
    #
    # ### Bozulma testleri
    # En zor iki seviyenin ortalamasında (bütün bozulmalar) en dayanıklı hat **karanlık augment** (0.470), sonra CLAHE (0.448), medyan (0.436)
    # ve orijinal model (0.421).
    # - **Karartma, karanlık augment'in en büyük kazancı:** γ=5'te orijinal model 0.317'ye düşerken karanlık augment modeli **0.598** (yaklaşık 2 kat).
    #   Parlaklık ×0.15'te 0.519'a karşı **0.650**. Bedeli, temiz görüntülerde 1.4 puanlık küçük bir kayıp (0.709; orijinal 0.723).
    #   Karanlık görüntülere karşı en etkili çözüm, test anında görüntüyü iyileştirmek değil, **modeli eğitimde karanlık görüntülerle tanıştırmak** oldu.
    # - **Medyan hattı tuz-biber gürültüsüne karşı neredeyse bağışık:** %10 gürültüde 0.719 (orijinal 0.587), %20'de 0.561 (orijinal 0.331).
    #   Ancak **Gauss gürültüsünde en kötü sonucu** verdi (σ=35'te 0.364, orijinal 0.546; σ=50'de 0.184, orijinal 0.430). Medyan filtre dürtü (impulse)
    #   gürültüsü için idealdir; Gauss gürültüsünde ise yapay lekeler üretip detayı siler. **Doğru filtre, gürültünün türüne göre seçilmelidir.**
    # - **CLAHE hattı** çoğu bozulmada orijinalden biraz daha dayanıklı: ağır JPEG sıkıştırmada (q=5'te 0.323, orijinal 0.262) ve tuz-biber gürültüsünde
    #   daha iyi. Buna karşılık **hareket bulanıklığında daha kötü** (0.296, orijinal 0.355): CLAHE yerel kontrastı artırırken bulanıklık artefaktlarını da büyütüyor.
    # - **Hareket bulanıklığı (k=25)** ve **kapatma (%30)** hiçbir hatta kurtarılamadı (~0.14–0.28): bu bozulmalar nesnenin şeklini doğrudan yok ediyor.
    #
    # ### Restorasyon (orijinal model, yeniden eğitim yok)
    # | Bozulma | bozuk | en iyi iyileştirme | sonra | kaybın geri kazanılan kısmı |
    # |---|---|---|---|---|
    # | tuz-biber (p=0.1) | 0.587 | medyan 3×3 | 0.733 | %107 |
    # | düşük kontrast (α=0.25) | 0.483 | CLAHE | 0.670 | %78 |
    # | Gauss gürültü (σ=35) | 0.546 | bilateral | 0.648 | %58 |
    # | bulanık (k=9) | 0.647 | Laplace keskinleştirme | 0.684 | %49 |
    # | karanlık (γ=3) | 0.500 | CLAHE | 0.604 | %47 |
    # | çok karanlık (γ=5) | 0.317 | otomatik gamma + CLAHE | 0.443 | %31 |
    # | düşük çözünürlük (÷4) | 0.595 | unsharp k=1 | 0.602 | %5 |
    #
    # - **Tuz-biber + medyan kaybın tamamını geri kazandı**, hatta temiz görüntüdeki başarıyı (0.723) geçti: medyan filtre eklenen gürültüyle birlikte
    #   veri setinde zaten var olan tuz-biber gürültüsünü de temizliyor.
    # - **Yanlış filtre zarar verir:** tuz-biber gürültüsüne Gauss filtre uygulamak başarıyı 0.587'den **0.419'a düşürdü**, Gauss gürültüsüne Gauss filtre de
    #   düşürdü (0.507). Kenarları koruyan **bilateral** filtre ise Gauss gürültüsünde en iyi sonucu verdi.
    # - Karanlık görüntüde **CLAHE ve otomatik gamma**, global histogram eşitlemeden daha iyi: eşitleme gürültüyü de büyütüyor. Çok karanlıkta ikisinin birlikte
    #   kullanılması en iyisi oldu.
    # - Ne kadar çok bilgi kaybolursa (çok karanlık, düşük çözünürlük) restorasyonun kurtarabildiği pay o kadar azalıyor: kaybolan detay geri getirilemiyor.
