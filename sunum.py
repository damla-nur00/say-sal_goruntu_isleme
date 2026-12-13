"""Silah tespiti projesi: canlı deneme ekranı (Streamlit)

Çalıştırma (proje klasöründen):   streamlit run sunum.py      (ya da sunum_baslat.bat dosyasına çift tıklayın)

İki sayfa vardır: canlı deneme (boz -> iyileştir -> tespit) ve video deneme (video dosyası / web kamerası).
Çalışması için runs/ (eğitilmiş modeller) ve test/ klasörleri gerekir.
"""
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

import dip_utils as du

VIDEOLAR = du.ROOT / "ornek_videolar"
MODELLER = {
    "YOLO11s 640 (en iyi model)": "orijinal_yolo11s_e100_640",
    "YOLO11n (temel model)": "orijinal",
    "YOLO11n + medyan": "medyan",
    "YOLO11n + CLAHE": "clahe",
    "YOLO11n + karanlık augment": "karanlik_aug",
}
# Bozulmalar: 05_dayaniklilik_testleri ile aynı fonksiyonlar -> (fonksiyon, seviyeler, varsayılan seviye)
BOZULMA = {
    "Yok": None,
    "Karartma (gamma γ)": (du.gamma, [1.5, 2, 3, 4, 5], 5),
    "Kontrast azaltma (α)": (du.contrast, [.6, .4, .25, .15], .25),
    "Tuz-biber gürültüsü (oran)": (lambda x, v: du.salt_pepper(x, v, seed=0), [.02, .05, .1, .2], .1),
    "Gauss gürültüsü (σ)": (lambda x, v: du.gaussian_noise(x, v, seed=0), [10, 20, 35, 50], 35),
    "Gauss bulanıklığı (k)": (du.gaussian_blur, [5, 9, 15, 21], 9),
    "Hareket bulanıklığı (k)": (du.motion_blur, [5, 9, 15, 25], 9),
    "Düşük çözünürlük (÷)": (du.low_res, [2, 3, 4, 6, 8], 4),
    "JPEG kalitesi": (du.jpeg, [40, 20, 10, 5], 10),
}
IYILESTIRME = {
    "Yok": None,
    "Otomatik gamma + CLAHE": lambda x: du.clahe(du.auto_gamma(x), 2),
    "CLAHE": lambda x: du.clahe(x, 3),
    "Histogram eşitleme": du.hist_eq,
    "Medyan filtre 3×3": lambda x: du.median(x, 3),
    "Medyan filtre 5×5": lambda x: du.median(x, 5),
    "Gauss filtre 5×5": lambda x: du.gaussian_blur(x, 5),
    "Bilateral filtre": lambda x: du.bilateral(x, 9, 75, 75),
    "Keskinleştirme (unsharp)": lambda x: du.unsharp(x, 1),
}
SENARYO = {   # (bozulma, şiddet, iyileştirme, örnek no)
    "🌙 Gece": ("Karartma (gamma γ)", 5, "Otomatik gamma + CLAHE", 1),
    "🌫️ Soluk görüntü": ("Kontrast azaltma (α)", .25, "CLAHE", 1),
    "📺 Tuz-biber": ("Tuz-biber gürültüsü (oran)", .1, "Medyan filtre 3×3", 4),
    "📡 Gauss gürültüsü": ("Gauss gürültüsü (σ)", 35, "Bilateral filtre", 2),
    "❌ Yanlış filtre": ("Tuz-biber gürültüsü (oran)", .1, "Gauss filtre 5×5", 1),
}
# Etkiyi net gösterdiği için seçilmiş test görüntüleri
SECILMIS = [
    "skynews-marine-veteran-disarms_5554128_jpg.rf.b86dfd86517894b22d0be703b9813497.jpg",
    "RusoClases336_jpg.rf.7d786ff70b99cbc6934da1169d2b4172.jpg",
    "images45_jpg.rf.4351fd34e34c939b3d84d5618f047d6c.jpg",
    "KravMagaKnifeDefenseTechniques585_jpg.rf.edd964279205aeaa6eb00c8b569c62ac.jpg",
    "submachine-gun-rifle-automatic-weapon-weapon_jpg.rf.d726d51268c0b60bd05677d03a862811.jpg",
]


# ---------------------------------------------------------------------------- yardımcılar
@st.cache_resource(show_spinner="Model yükleniyor…")
def model_yukle(ad):
    import torch
    from ultralytics import YOLO
    m = YOLO(str(du.RUNS / ad / "weights" / "best.pt"))
    cihaz = 0 if torch.cuda.is_available() else "cpu"
    for boyut in ((416, 416, 3), (720, 1280, 3)):   # ilk tahmin yavaş: kare görüntü ve video boyutu için önceden ısıt
        m.predict(np.zeros(boyut, np.uint8), imgsz=640 if ad.endswith("_640") else 416, device=cihaz, verbose=False)
    return m, cihaz, threading.Lock()


def tespit(gri, ad, conf):
    """Gri görüntüde tespit -> [(sınıf, güven, x0, y0, x1, y1)], koordinatlar 0-1 arası.
    Model eğitimde ön işleme gördüyse aynısı burada da uygulanır."""
    m, cihaz, kilit = model_yukle(ad)
    x = du.VARIANTS.get(ad, lambda g: g)(gri)
    with kilit:
        b = m.predict(du.to3(x), imgsz=640 if ad.endswith("_640") else 416, conf=conf, verbose=False, device=cihaz)[0].boxes
    return [(int(c), float(p), *map(float, k)) for c, p, k in zip(b.cls.cpu(), b.conf.cpu(), b.xyxyn.cpu().numpy())]


def ciz(gri, kutular, gercek=(), genislik=800):
    """Tespitleri (kişi yeşil, silah kırmızı) ve istenirse gerçek silah kutularını (sarı) çizer. RGB döndürür."""
    h, w = gri.shape
    W, H = genislik, int(h * genislik / w)
    im = du.to3(cv2.resize(gri, (W, H), interpolation=cv2.INTER_NEAREST if W > w else cv2.INTER_AREA)).copy()
    for _, xc, yc, bw, bh in gercek:
        cv2.rectangle(im, (int((xc - bw / 2) * W) - 5, int((yc - bh / 2) * H) - 5),
                      (int((xc + bw / 2) * W) + 5, int((yc + bh / 2) * H) + 5), (0, 220, 255), 2)
    for c, p, x0, y0, x1, y1 in sorted(kutular):
        a, b, renk = (int(x0 * W), int(y0 * H)), (int(x1 * W), int(y1 * H)), ((0, 150, 0), (30, 30, 220))[c]
        cv2.rectangle(im, a, b, renk, 3)
        t = f"{('kisi', 'silah')[c]} {p:.2f}"
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, .7, 2)
        y = max(a[1], th + 10)
        cv2.rectangle(im, (a[0], y - th - 10), (a[0] + tw + 8, y), renk, -1)
        cv2.putText(im, t, (a[0] + 4, y - 6), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def model_var(ad):
    if (du.RUNS / ad / "weights" / "best.pt").exists():
        return True
    st.error(f"`runs/{ad}/weights/best.pt` bulunamadı. Model dosyaları GitHub'da yok; "
             "`04_yolo_egitim` çalıştırılarak üretilir.")
    return False


# ---------------------------------------------------------------------------- sayfalar
def senaryo_uygula():
    s = st.session_state.get("senaryo")
    if s:
        st.session_state.bozulma, st.session_state["seviye"], st.session_state.iyilestirme, st.session_state.ornek = SENARYO[s]


def bozulma_degisti():
    st.session_state.senaryo = None
    b = BOZULMA[st.session_state.bozulma]
    if b:
        st.session_state["seviye"] = b[2]


def canli():
    st.title("Canlı deneme")
    st.markdown("Görüntüyü boz, klasik görüntü işleme ile iyileştir, modelin ne gördüğünü karşılaştır.")
    yollar = du.list_images("test")
    gercek = []
    st.session_state.setdefault("senaryo", "🌙 Gece")
    if "bozulma" not in st.session_state:
        senaryo_uygula()
    st.pills("Hazır senaryolar", list(SENARYO), key="senaryo", on_change=senaryo_uygula)

    with st.container(border=True):
        k = st.columns([1.2, 1.1, 1.2, 1.2])
        kaynak = k[0].selectbox("Görüntü kaynağı", (["Seçilmiş örnekler", "Test kümesi"] if yollar else []) + ["Dosya yükle"])
        with k[0]:
            if kaynak == "Dosya yükle":
                f = st.file_uploader("Görüntü", type=["jpg", "jpeg", "png", "bmp"])
                gri = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE) if f else None
                if f and gri is None:
                    st.error("Bu dosya görüntü olarak okunamadı.")
                if gri is not None and max(gri.shape) > 640:
                    o = 640 / max(gri.shape)
                    gri = cv2.resize(gri, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
            else:
                if kaynak == "Seçilmiş örnekler":
                    p = du.DATA_ROOT / "test" / "images" / SECILMIS[st.segmented_control("Örnek", range(1, len(SECILMIS) + 1), key="ornek", required=True) - 1]
                else:
                    if st.button("🎲 Rastgele", width="stretch"):
                        st.session_state.no = int(np.random.default_rng().integers(len(yollar))) + 1
                    no = st.number_input(f"Görüntü no (1–{len(yollar)})", 1, len(yollar), key="no")
                    p = yollar[no - 1]
                gri = du.imread_gray(p)
                gercek = [l for l in du.read_labels(du.label_path_for(p)) if l[0] == 1]
        bz = k[1].selectbox("Bozulma", list(BOZULMA), key="bozulma", on_change=bozulma_degisti)
        if BOZULMA[bz]:
            sv = k[1].select_slider("Şiddet", BOZULMA[bz][1], key="seviye")
        iy = k[2].selectbox("İyileştirme", list(IYILESTIRME), key="iyilestirme")
        goster = k[2].toggle("Gerçek silahları göster", disabled=not gercek, help="Etiketlenmiş silahlar sarı kutuyla çizilir.")
        ad = MODELLER[k[3].selectbox("Model", list(MODELLER))]
        conf = k[3].slider("Güven eşiği", .10, .90, .35, .05, help="Model bu değerin altında emin olduğu kutuları göstermez.")

    if gri is None or not model_var(ad):
        return
    paneller = [("Temiz görüntü", gri)]
    if BOZULMA[bz]:
        paneller.append(("Bozulmuş", BOZULMA[bz][0](gri, sv)))
    if IYILESTIRME[iy]:
        paneller.append((f"İyileştirilmiş: {iy}", IYILESTIRME[iy](paneller[-1][1])))
    for s, (baslik, im) in zip(st.columns(3), paneller):
        ks = tespit(im, ad, conf)
        silah = [x[1] for x in ks if x[0] == 1]
        s.markdown(f"**{baslik}**")
        s.image(ciz(im, ks, gercek if goster else ()), width="stretch")
        if silah:
            s.error(f"**{len(silah)} silah bulundu**, en yüksek güven {max(silah):.2f}", icon="🚨")
        else:
            s.info("**Silah bulunamadı**", icon="🔍")
    if gercek:
        st.caption(f"Bu görüntüde etiketlenmiş gerçek silah sayısı: {len(gercek)}.")
    if kaynak == "Seçilmiş örnekler":
        st.caption("Bu örnekler etkiyi net gösterdikleri için seçildi; her görüntüde sonuç böyle olmaz. "
                   "Başka görüntüler için kaynağı 'Test kümesi' yapın.")


def video():
    st.title("Video deneme")
    ornek = [p for p in sorted(VIDEOLAR.glob("*.mp4")) if "_tespit_" not in p.name]
    with st.container(border=True):
        k = st.columns([1, 1.4, 1.3, 1])
        tur = k[0].radio("Kaynak", (["Örnek video"] if ornek else []) + ["Video yükle", "Web kamerası"])
        kaynak = None
        if tur == "Örnek video":
            varsayilan = next((i for i, p in enumerate(ornek) if p.stem == "soyguncu_tabanca"), 0)
            kaynak = str(k[1].selectbox("Video", ornek, index=varsayilan, format_func=lambda p: p.stem.replace("_", " ").capitalize()))
        elif tur == "Video yükle":
            f = k[1].file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])
        else:
            kaynak = 0
            k[1].info("Bu bilgisayarın kamerası kullanılır.", icon="📷")
        ad = MODELLER[k[2].selectbox("Model", list(MODELLER))]
        conf = k[2].slider("Güven eşiği", .10, .90, .35, .05)
        art = k[3].number_input("Uyarı için art arda kare", 1, 30, 5, help="Silah bu kadar kare üst üste görülmeden uyarı verilmez. Tek karelik yanlış alarmları eler.")
        basla = k[3].button("▶ Başlat", type="primary", width="stretch", disabled=tur == "Video yükle" and f is None)
        k[3].button("⏹ Durdur", width="stretch")   # tıklamak sayfayı yeniden çalıştırır, döngü biter
    if not basla or not model_var(ad):
        return
    gecici = None
    if tur == "Video yükle":
        with tempfile.NamedTemporaryFile(suffix=Path(f.name).suffix, delete=False) as g:
            g.write(f.getbuffer())
        kaynak = gecici = g.name
    sol, sag = st.columns([3, 1])
    ekran, durum, m1, m2 = sol.empty(), sag.empty(), sag.empty(), sag.empty()
    model_yukle(ad)
    cap = cv2.VideoCapture(kaynak)
    canli_kamera = kaynak == 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    seri = islenen = silahli = okunan = 0
    ilk = gosterilen = None
    t0 = time.perf_counter()
    try:
        if not cap.isOpened():
            st.error("Kaynak açılamadı. Kamerayı başka bir program kullanıyor olabilir ya da video bozuk.")
            return
        while True:
            if not canli_kamera:   # gerçek hızda oynat: geride kalınırsa kare atla, önde ise bekle
                while okunan < int((time.perf_counter() - t0) * fps) and cap.grab():
                    okunan += 1
                time.sleep(max(0, okunan / fps - (time.perf_counter() - t0)))
            ok, kare = cap.read()
            if not ok:
                break
            okunan += 1
            islenen += 1
            gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
            ks = tespit(gri, ad, conf)
            n = sum(x[0] == 1 for x in ks)
            silahli += n > 0
            seri = seri + 1 if n else 0
            if seri >= art and ilk is None:
                ilk = time.perf_counter() - t0 if canli_kamera else okunan / fps
            kare = cv2.cvtColor(ciz(gri, ks, genislik=960), cv2.COLOR_RGB2BGR)
            ekran.image(cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), width="stretch")
            yeni = n if seri >= art else 0   # yan paneli yalnızca değişince güncelle (akıcılık için)
            if yeni == gosterilen and islenen % 10:
                continue
            gosterilen = yeni
            if yeni:
                durum.error(f"### UYARI\n{n} silah tespit edildi", icon="🚨")
            else:
                durum.success("### Temiz\nUyarı yok", icon="✅")
            m1.metric("Art arda silahlı kare", f"{min(seri, art)} / {art}", border=True)
            m2.metric("İşleme hızı", f"{islenen / (time.perf_counter() - t0):.0f} kare/sn", border=True)
    finally:
        cap.release()
        if gecici:
            Path(gecici).unlink(missing_ok=True)
    if islenen:
        st.success(f"Video bitti. İşlenen {islenen} karenin {silahli} tanesinde silah görüldü. "
                   + (f"İlk uyarı {ilk:.1f}. saniyede verildi." if ilk is not None else "Uyarı verilmedi."), icon="🏁")


# ---------------------------------------------------------------------------- uygulama
st.set_page_config(page_title="Silah Tespiti", page_icon="🎯", layout="wide")
st.markdown("<style>.block-container{padding-top:3rem;max-width:1400px} .stMarkdown p,.stMarkdown li{font-size:1.1rem}</style>",
            unsafe_allow_html=True)
st.navigation([
    st.Page(canli, title="Canlı deneme", icon=":material/tune:", default=True),
    st.Page(video, title="Video deneme", icon=":material/videocam:"),
]).run()

# En iyi model her iki sayfada da hazır olsun
if (du.RUNS / MODELLER["YOLO11s 640 (en iyi model)"] / "weights" / "best.pt").exists():
    model_yukle(MODELLER["YOLO11s 640 (en iyi model)"])
