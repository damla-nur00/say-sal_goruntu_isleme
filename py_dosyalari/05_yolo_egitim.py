# -*- coding: utf-8 -*-
"""05 — YOLO ile Silah Tespiti: Ön İşleme Varyantlarıyla Eğitim

Bu dosya 05_yolo_egitim.ipynb notebook'undan otomatik üretilmiştir; içerik notebook ile aynıdır.
Çalıştırma (proje klasöründen):   python py_dosyalari/05_yolo_egitim.py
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
            plt.figure(n).savefig(_GRAFIK / f"05_yolo_egitim_{_sayac[0]:02d}.png", bbox_inches="tight")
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
    # # 05 — YOLO ile Silah Tespiti: Ön İşleme Varyantlarıyla Eğitim
    #
    # Her veri varyantı için aynı ayarlarla bir **YOLO11n** (Ultralytics) nesne tespit modeli eğitiyoruz.
    # Tek değişken **görüntüye uygulanan ön işleme** olduğu için sonuç farkları doğrudan ön işlemenin etkisini gösterir.
    #
    # **Adil karşılaştırma için:**
    # - Aynı model (yolo11n, COCO ön-eğitimli), aynı epoch sayısı, aynı görüntü boyutu (416), aynı tohum (seed)
    # - YOLO'nun kendi **renk/parlaklık augment'leri kapatıldı** (`hsv_h/s/v=0`); aksi halde model zaten parlaklık
    #   değişimleri görmüş olurdu ve ön işleme deneylerinin etkisi karışırdı. Geometrik augment'ler (flip, mosaic, ölçek) açık.
    # - Her model **kendi varyantının** test kümesinde değerlendirilir (ör. CLAHE modeli CLAHE uygulanmış test görüntülerinde).
    #
    # **Metrikler:**
    # - **Precision (P):** tespit edilenlerin ne kadarı doğru
    # - **Recall (R):** gerçek nesnelerin ne kadarı bulundu (silah için kritik: kaçırılan silah tehlikelidir)
    # - **mAP@0.5:** IoU ≥ 0.5 eşiğinde ortalama hassasiyet
    # - **mAP@0.5:0.95:** farklı IoU eşiklerinin ortalaması (konum doğruluğu da önemli)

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
    print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    # %% [markdown]
    # ## Ayarlar
    #
    # Eğitim süresi kısıtlıysa `EPOCHS` düşürülebilir (ör. 15). RTX 4060 üzerinde varyant başına ~6-7 dk, 9 varyantın tamamı yaklaşık 1 saat sürer (laptop şarjda olmalı).

    # %%
    EPOCHS  = 30
    IMGSZ   = 416
    BATCH   = 32
    MODEL   = "yolo11n.pt"
    DEVICE  = 0 if torch.cuda.is_available() else "cpu"
    WORKERS = 4

    EXPERIMENTS = {"orijinal": du.original_yaml()}
    for n in list(du.VARIANTS) + ["karanlik_aug"]:
        y = du.VARIANT_ROOT / n / "data.yaml"
        assert y.exists(), f"{y} yok — önce 04_veri_varyantlari.ipynb çalıştırılmalı"
        EXPERIMENTS[n] = y
    _goster(list(EXPERIMENTS))

    # %%
    TRAIN_ARGS = dict(epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, device=DEVICE, workers=WORKERS, seed=0, deterministic=True,
                      hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, patience=0, plots=True, verbose=False, exist_ok=True,
                      project=str(du.RUNS))

    def train(name, yaml):
        best = du.RUNS / name / "weights" / "best.pt"
        if best.exists():
            print(f"[{name}] zaten eğitilmiş, atlanıyor"); return best
        print(f"[{name}] eğitim başlıyor..."); t = time.time()
        YOLO(MODEL).train(data=str(yaml), name=name, **TRAIN_ARGS)
        print(f"[{name}] bitti: {(time.time()-t)/60:.1f} dk")
        return best

    def evaluate(weights, yaml, split="test"):
        return du.yolo_eval(weights, yaml, split, IMGSZ, BATCH, DEVICE)

    # %% [markdown]
    # ## Eğitim
    #
    # Daha önce eğitilmiş modeller atlanır; notebook yarıda kesilirse kaldığı yerden devam eder.

    # %%
    for name, yaml in EXPERIMENTS.items():
        train(name, yaml)

    # %% [markdown]
    # ## Test kümesinde değerlendirme

    # %%
    MODEL_ADI = f"{Path(MODEL).stem.replace('yolo', 'YOLO')}, {IMGSZ} piksel, {EPOCHS} epoch"   # ör. YOLO11n, 416 piksel, 30 epoch
    print(f"\n=== Test sonuçları — model: {MODEL_ADI} (her varyant ayrı eğitildi) ===")
    rows = []
    for name, yaml in EXPERIMENTS.items():
        r = evaluate(du.RUNS / name / "weights" / "best.pt", yaml)
        rows.append(dict(varyant=name, **r))
        print(f"{name:17s} mAP50={r['mAP50']:.3f}  silah AP50={r['silah_AP50']:.3f}  silah R={r['silah_R']:.3f}")
    res = pd.DataFrame(rows).set_index("varyant").round(4)
    res.to_csv(du.RESULTS / "05_yolo_varyant_sonuclari.csv")
    _goster(res)

    # %% [markdown]
    # ### Kişi ve silah sınıfı ayrı ayrı
    #
    # **mAP@0.5**, iki sınıfın AP değerlerinin ortalamasıdır: (kişi AP + silah AP) / 2. Aşağıda iki sınıf ayrı gösteriliyor.
    # Silah için ayrıca **isabet (precision)** ve **yakalama (recall)** verilmiştir: güvenlik kamerasında kaçırılan silah daha tehlikeli olduğu için
    # yakalama oranı özellikle önemlidir.

    # %%
    sinif = res[["kisi_AP50", "silah_AP50", "mAP50", "silah_P", "silah_R"]].sort_values("mAP50", ascending=False)
    sinif.columns = ["Kişi AP@0.5", "Silah AP@0.5", "Ortalama (mAP@0.5)", "Silah isabet (P)", "Silah yakalama (R)"]
    print(f"=== Kişi / silah sınıfı ayrı — model: {MODEL_ADI} ===")
    _goster(sinif.style.background_gradient(cmap="RdYlGn", axis=0).format("{:.3f}"))

    # %% [markdown]
    # **Yorum:**
    # - Kişi her modelde silahtan **15–19 puan** daha kolay bulunuyor: kişiler büyük, silahlar küçük nesneler (bkz. 01).
    # - Silahta en iyisi **medyan** (0.661, orijinale göre +2.2 puan), kişide en iyisi **CLAHE** (0.819).
    # - Karanlık veri iki sınıfı da benzer ölçüde düşürüyor (kişi −5.4, silah −6.5 puan).
    # - Orijinal model silahta **temkinli**: "silah" dediğinde %81 haklı ama gerçek silahların ancak %52'sini buluyor.
    #   CLAHE silahların %61'ini buluyor, karşılığında daha çok yanlış alarm veriyor (isabet %70).

    # %%
    base = res.loc["orijinal"]
    d = res.sort_values("mAP50")
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    y = np.arange(len(d))
    ax[0].barh(y - .2, d.mAP50, .4, label="mAP@0.5", color="#4c72b0"); ax[0].barh(y + .2, d.mAP50_95, .4, label="mAP@0.5:0.95", color="#8c8c8c")
    ax[0].axvline(base.mAP50, color="#4c72b0", ls="--", lw=1)
    ax[0].set_yticks(y); ax[0].set_yticklabels(d.index); ax[0].legend(loc="lower right"); ax[0].set_title("Genel başarı")
    for i, v in enumerate(d.mAP50): ax[0].text(v + .005, i - .2, f"{v:.3f}", va="center", fontsize=8)
    ax[1].barh(y - .2, d.silah_AP50, .4, label="silah AP@0.5", color="#c44e52"); ax[1].barh(y + .2, d.silah_R, .4, label="silah recall", color="#dd8452")
    ax[1].axvline(base.silah_AP50, color="#c44e52", ls="--", lw=1)
    ax[1].set_yticks(y); ax[1].set_yticklabels(d.index); ax[1].legend(loc="lower right"); ax[1].set_title("Silah sınıfı")
    for i, v in enumerate(d.silah_AP50): ax[1].text(v + .005, i - .2, f"{v:.3f}", va="center", fontsize=8)
    plt.suptitle("YOLO11n — ön işleme varyantlarının test başarısı (kesikli çizgi: orijinal)")
    plt.tight_layout(); plt.savefig(du.RESULTS / "05_yolo_varyantlar.png"); plt.show()

    # %%
    # Orijinale göre fark (puan)
    print(f"=== Orijinal veriyle eğitilen modele göre fark (puan) — model: {MODEL_ADI} ===")
    _goster((res[["mAP50", "mAP50_95", "silah_AP50", "silah_R"]] - res.loc["orijinal", ["mAP50", "mAP50_95", "silah_AP50", "silah_R"]]).mul(100).round(2).sort_values("mAP50"))

    # %% [markdown]
    # ## Eğitim eğrileri

    # %%
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for name in EXPERIMENTS:
        c = pd.read_csv(du.RUNS / name / "results.csv"); c.columns = c.columns.str.strip()
        ls = "-" if name in ("orijinal",) else "--" if name.startswith(("kenar", "karanlik", "dusuk")) else ":"
        ax[0].plot(c.epoch, c["train/box_loss"], ls, label=name)
        ax[1].plot(c.epoch, c["val/box_loss"], ls, label=name)
        ax[2].plot(c.epoch, c["metrics/mAP50(B)"], ls, label=name)
    for a, t in zip(ax, ["eğitim kutu kaybı", "doğrulama kutu kaybı", "doğrulama mAP@0.5"]): a.set_title(t); a.set_xlabel("epoch")
    ax[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(du.RESULTS / "05_egitim_egrileri.png"); plt.show()

    # %%
    # Temel modelin karışıklık matrisi (Ultralytics tarafından eğitim sonunda üretilir)
    show([cv2.cvtColor(cv2.imread(str(du.RUNS / "orijinal" / "confusion_matrix_normalized.png")), cv2.COLOR_BGR2RGB)],
         ["orijinal model — doğrulama karışıklık matrisi"], cols=1, size=7)

    # %% [markdown]
    # ## Yorum
    #
    # Test kümesi, 01 numaralı notebook'ta **sahneye göre yeniden bölünmüş** kümedir (338 görüntü, 406 silah; eğitimde benzeri olan görüntü yok).
    #
    # **1. Görüntüyü iyileştiren ön işlemeler orijinale çok yakın sonuç verdi** (test mAP@0.5, temel model orijinal = 0.723):
    #
    # | Varyant | mAP@0.5 | fark (puan) | silah AP@0.5 |
    # |---|---|---|---|
    # | medyan | 0.734 | +1.0 | 0.661 |
    # | CLAHE | 0.733 | +0.9 | 0.646 |
    # | histogram eşitleme | 0.728 | +0.5 | 0.639 |
    # | **orijinal** | **0.723** | — | **0.639** |
    # | keskinleştirme | 0.711 | −1.2 | 0.622 |
    # | karanlık augment | 0.709 | −1.4 | 0.631 |
    #
    # - **Medyan filtre** en iyi sonucu verdi, en büyük artış silah sınıfında (+2.2 puan): veri setindeki tuz-biber gürültüsünü temizleyip
    #   küçük silahların kenarlarını belirginleştiriyor. CLAHE ve histogram eşitleme orijinale göre 1 puandan az fark yarattı.
    # - **Keskinleştirme** orijinalin biraz altında kaldı: gürültülü görüntüde keskinleştirme, silahın kenarlarıyla birlikte tuz-biber noktalarını da büyütüyor.
    #   (Roboflow'un hazır bölmesinde keskinleştirme 0.735 ile en iyi görünüyordu; sızıntısız test kümesinde bu üstünlük kayboldu, bkz. 01 bölüm 5.)
    #
    # **2. Bilgi yok eden işlemler başarıyı düşürdü:**
    # - **Düşük çözünürlük (÷4):** 0.704 (−1.9) — küçük silahlar birkaç piksele iniyor, silah AP 0.614.
    # - **Sadece kenar (Sobel):** 0.693 (−3.0) — doku ve parlaklık bilgisi atılıyor. Yine de sadece kenar haritasıyla 0.69 elde edilmesi,
    #   **şekil bilgisinin** tespitte en önemli ipucu olduğunu gösteriyor.
    # - **Karanlık (γ=3):** 0.665 (−5.9) — en büyük kayıp. Hem kişi (0.808 → 0.755) hem silah (0.639 → 0.575) sınıfı düştü:
    #   karanlıkta gri seviyeler sıkışıyor ve nesneler arka plana karışıyor.
    #
    # **3. Karanlık augment (`karanlik_aug`)** temiz test görüntülerinde orijinalden 1.4 puan düşük kaldı (0.709). Bu küçük bedelin karşılığı
    # karanlık görüntülerde ortaya çıkıyor (06 numaralı notebook).
    #
    # **Dikkat edilmesi gerekenler:**
    # - Her model tek bir tohumla (seed) eğitildi. Görüntüyü iyileştiren yöntemler arasındaki 1–2 puanlık farklar rastlantısal olabilir.
    #   Kesin sonuç: **iyileştirme yöntemleri orijinal modelle aynı düzeyde; bilgi kaybettiren dönüşümler ise açıkça 2–6 puan kaybettiriyor.**
    # - Eğitim eğrileri 30. epoch'ta yavaşlasa da hâlâ yükseliyor; daha uzun eğitimle tüm modellerin başarısı artar (`EPOCHS` artırılabilir).

    # %% [markdown]
    # ## Daha büyük model ve daha uzun eğitim (orijinal veri)
    #
    # Yukarıdaki karşılaştırmada bütün varyantlar aynı küçük modelle (**YOLO11n**, 30 epoch) eğitildi. Ön işlemeler en fazla 1–2 puan fark
    # yarattığı için başarıyı artırmanın diğer yolu **modeli büyütmek ve daha uzun eğitmektir**. Temel model olan **orijinal** veriyle
    # üç deneme yapıldı; diğer bütün ayarlar (augment'ler, tohum, öğrenme oranı) yukarıdakiyle aynı:
    #
    # | Deneme | Model | Parametre | Epoch | Görüntü boyutu |
    # |---|---|---|---|---|
    # | temel | YOLO11n | 2.6 M | 30 | 416 |
    # | `orijinal_yolo11s_e100` | YOLO11s | 9.4 M | 100 | 416 |
    # | `orijinal_yolo11s_e100_640` | YOLO11s | 9.4 M | 100 | 640 (küçük silahlar daha çok piksel kaplar) |
    # | `orijinal_yolo11m_e100` | YOLO11m | 20.1 M | 100 | 416 |
    #
    # RTX 4060'ta süreler: YOLO11s 416 ~32 dk, YOLO11s 640 ~70 dk, YOLO11m ~66 dk. Eğitilmiş modeller varsa atlanır.

    # %%
    BUYUK = {  # isim: (başlangıç modeli, epoch, görüntü boyutu, batch)
        "orijinal_yolo11s_e100":     ("yolo11s.pt", 100, 416, 32),
        "orijinal_yolo11s_e100_640": ("yolo11s.pt", 100, 640, 16),
        "orijinal_yolo11m_e100":     ("yolo11m.pt", 100, 416, 16),
    }
    yaml_orj = EXPERIMENTS["orijinal"]
    for name, (m, ep, sz, bs) in BUYUK.items():
        best = du.RUNS / name / "weights" / "best.pt"
        if best.exists():
            print(f"[{name}] zaten eğitilmiş, atlanıyor"); continue
        print(f"[{name}] eğitim başlıyor..."); t = time.time()
        YOLO(m).train(data=str(yaml_orj), name=name, **{**TRAIN_ARGS, "epochs": ep, "imgsz": sz, "batch": bs})
        print(f"[{name}] bitti: {(time.time()-t)/60:.1f} dk")

    rows = [dict(deneme="YOLO11n, 416, 30 epoch (temel)", **res.loc["orijinal"].to_dict())]
    etiket = {"orijinal_yolo11s_e100": "YOLO11s, 416, 100 epoch", "orijinal_yolo11s_e100_640": "YOLO11s, 640, 100 epoch",
              "orijinal_yolo11m_e100": "YOLO11m, 416, 100 epoch"}
    for name, (m, ep, sz, bs) in BUYUK.items():   # her model eğitildiği boyutta test edilir
        rows.append(dict(deneme=etiket[name], **du.yolo_eval(du.RUNS / name / "weights" / "best.pt", yaml_orj, "test", sz, BATCH, DEVICE)))
    buyuk = pd.DataFrame(rows).set_index("deneme").round(4)
    buyuk.to_csv(du.RESULTS / "05_buyuk_model.csv")
    tb = buyuk[["kisi_AP50", "silah_AP50", "mAP50", "silah_P", "silah_R"]]
    tb.columns = ["Kişi AP@0.5", "Silah AP@0.5", "Ortalama (mAP@0.5)", "Silah isabet (P)", "Silah yakalama (R)"]
    print("=== Büyük modeller ve uzun eğitim (orijinal veri) — ilk satır temel model ===")
    _goster(tb.style.background_gradient(cmap="RdYlGn", axis=0).format("{:.3f}"))

    # %%
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    for name in ["orijinal"] + list(BUYUK):
        c = pd.read_csv(du.RUNS / name / "results.csv"); c.columns = c.columns.str.strip()
        lbl = "YOLO11n, 416, 30 epoch" if name == "orijinal" else etiket[name]
        ax[0].plot(c.epoch, c["metrics/mAP50(B)"], label=lbl)
        ax[1].plot(c.epoch, c["val/box_loss"], label=lbl)
    ax[0].axhline(0.80, color="k", ls="--", lw=1, label="hedef 0.80")
    ax[0].set_title("doğrulama mAP@0.5"); ax[1].set_title("doğrulama kutu kaybı")
    for a in ax: a.set_xlabel("epoch"); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(du.RESULTS / "05_buyuk_model.png"); plt.show()

    # %% [markdown]
    # **Yorum:**
    # - **YOLO11n → YOLO11s** en büyük kazancı sağladı: ortalama 0.723 → 0.766 (+4.3 puan), en büyük artış **silahta** (0.639 → 0.697) ve
    #   yakalanan silah oranında (%52 → %60). Ön işleme varyantlarının hiçbiri bu kadar fark yaratmamıştı.
    # - **640 piksel** ile eğitim en iyi sonucu verdi (ortalama **0.772**, silah **0.707**, silah yakalama %63): küçük silahlar daha çok piksel
    #   kaplıyor. Ancak eğitim süresi iki katından fazla uzadı ve ortalamaya katkısı sadece 0.5 puan.
    # - **YOLO11m** (YOLO11s'in 2 katı büyük) YOLO11s'ten **daha kötü** çıktı (0.753). Doğrulama eğrileri de son 20–30 epoch'ta düzleşiyor.
    #   Bu, başarıyı sınırlayan şeyin artık model boyutu değil **verinin çeşitliliği** olduğunu gösteriyor: eğitimdeki 3.594 görüntü,
    #   çok daha az sayıda farklı sahneden ve Roboflow'un aynı fotoğraftan ürettiği kopyalardan oluşuyor.
    # - Hedeflenen **0.80**'e ulaşılamadı; en iyi sonuç 0.772. Sonraki adımlar: YOLO'nun parlaklık augment'ini açmak (burada ön işleme
    #   karşılaştırmasını adil tutmak için kapalıydı), medyan ön işlemeyi büyük modelle birleştirmek ve test sırasında augment (TTA).
