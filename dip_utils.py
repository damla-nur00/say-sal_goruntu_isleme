"""
dip_utils.py
Silah tespiti projesi için ortak yardımcı fonksiyonlar.

- Etiket okuma (YOLO formatı; bazı etiketler poligon olduğu için kutuya çevrilir)
- Görüntü işleme / bozma (degradation) / iyileştirme (restoration) fonksiyonları
- İşlenmiş veri seti varyantı oluşturma
"""
from pathlib import Path
import shutil

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Yollar
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT                      # train/ valid/ test/ klasörleri burada
VARIANT_ROOT = ROOT / "islenmis_veri"  # işlenmiş veri varyantları
RESULTS = ROOT / "sonuclar"            # tablolar ve grafikler
RUNS = ROOT / "runs"                   # YOLO eğitim çıktıları
SPLITS = ["train", "valid", "test"]
CLASS_NAMES = ["person", "weapon"]
CLASS_COLORS = {0: (0, 200, 0), 1: (0, 0, 255)}  # BGR: person yeşil, weapon kırmızı

RESULTS.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------
# Etiketler
# ----------------------------------------------------------------------------
def read_labels(label_path):
    """YOLO etiket dosyasını okur -> [(cls, xc, yc, w, h), ...] (normalize).
    Poligon (segmentasyon) satırları, poligonu çevreleyen kutuya çevrilir."""
    out = []
    p = Path(label_path)
    if not p.exists():
        return out
    for line in p.read_text().strip().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c = int(float(v[0]))
        nums = list(map(float, v[1:]))
        if len(nums) == 4:
            out.append((c, *nums))
        else:  # poligon: x1 y1 x2 y2 ...
            xs, ys = nums[0::2], nums[1::2]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            out.append((c, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
    return out


def label_path_for(img_path):
    img_path = Path(img_path)
    return img_path.parent.parent / "labels" / (img_path.stem + ".txt")


def list_images(split, root=DATA_ROOT):
    return sorted((Path(root) / split / "images").glob("*.jpg"))


# ----------------------------------------------------------------------------
# Görüntü okuma / çizim
# ----------------------------------------------------------------------------
def imread_gray(path):
    """Veri seti zaten gri tonlamalı (R=G=B). Tek kanal olarak okur."""
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def to3(gray):
    """Tek kanallı görüntüyü YOLO için 3 kanala çoğaltır."""
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray


def draw_boxes(img, labels, thickness=2):
    """Normalize YOLO kutularını görüntüye çizer (RGB döndürür, matplotlib için)."""
    im = to3(img).copy()
    h, w = im.shape[:2]
    for c, xc, yc, bw, bh in labels:
        x0, y0 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
        x1, y1 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
        col = CLASS_COLORS.get(c, (255, 0, 0))
        cv2.rectangle(im, (x0, y0), (x1, y1), col, thickness)
        cv2.putText(im, CLASS_NAMES[c], (x0, max(y0 - 3, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------
# 1) Nokta (piksel) işlemleri
# ----------------------------------------------------------------------------
def brightness(img, factor):
    """Parlaklığı çarpanla ölçekler. factor<1 karartır (gece/kötü aydınlatma)."""
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def gamma(img, g):
    """Gamma dönüşümü: out = 255*(in/255)^g. g>1 karartır, g<1 aydınlatır."""
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def contrast(img, alpha, beta=0):
    """Doğrusal kontrast: out = alpha*(in-128)+128+beta."""
    return np.clip(alpha * (img.astype(np.float32) - 128) + 128 + beta, 0, 255).astype(np.uint8)


def negative(img):
    return 255 - img


def hist_eq(img):
    """Global histogram eşitleme."""
    return cv2.equalizeHist(img)


def clahe(img, clip=2.0, tile=8):
    """Kontrast sınırlı uyarlanabilir histogram eşitleme (CLAHE)."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(img)


def auto_gamma(img, target=0.5):
    """Ortalama parlaklığı hedefe çeken otomatik gamma düzeltmesi."""
    m = max(img.mean() / 255.0, 1e-3)
    g = np.log(target) / np.log(m)
    return gamma(img, g)


# ----------------------------------------------------------------------------
# 2) Gürültü
# ----------------------------------------------------------------------------
def gaussian_noise(img, sigma, seed=None):
    rng = np.random.default_rng(seed)
    n = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def salt_pepper(img, p, seed=None):
    rng = np.random.default_rng(seed)
    out = img.copy()
    r = rng.random(img.shape)
    out[r < p / 2] = 0
    out[r > 1 - p / 2] = 255
    return out


# ----------------------------------------------------------------------------
# 3) Uzamsal filtreler
# ----------------------------------------------------------------------------
def mean_blur(img, k=5):
    return cv2.blur(img, (k, k))


def gaussian_blur(img, k=5, sigma=0):
    k = k if k % 2 else k + 1
    return cv2.GaussianBlur(img, (k, k), sigma)


def median(img, k=3):
    return cv2.medianBlur(img, k)


def bilateral(img, d=7, sc=50, ss=50):
    return cv2.bilateralFilter(img, d, sc, ss)


def motion_blur(img, k=9):
    """Yatay hareket bulanıklığı (hareketli kamera / hızlı nesne)."""
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, ker)


def unsharp(img, amount=1.0, k=5):
    """Keskinleştirme (unsharp masking): out = in + amount*(in - blur(in))."""
    b = cv2.GaussianBlur(img, (k, k), 0).astype(np.float32)
    return np.clip(img + amount * (img.astype(np.float32) - b), 0, 255).astype(np.uint8)


def laplacian_sharpen(img):
    ker = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
    return cv2.filter2D(img, -1, ker)


# ----------------------------------------------------------------------------
# 4) Kenar tespiti
# ----------------------------------------------------------------------------
def sobel(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def laplacian(img):
    lap = np.abs(cv2.Laplacian(img, cv2.CV_32F, ksize=3))
    return cv2.normalize(lap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def canny(img, lo=50, hi=150):
    return cv2.Canny(cv2.GaussianBlur(img, (3, 3), 0), lo, hi)


def edge_overlay(img, w=0.5):
    """Orijinal görüntü + Sobel kenar haritası (kenar vurgulama)."""
    return cv2.addWeighted(img, 1.0, sobel(img), w, 0)


# ----------------------------------------------------------------------------
# 5) Morfoloji
# ----------------------------------------------------------------------------
def morph(img, op="open", k=3):
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    ops = {"erode": cv2.MORPH_ERODE, "dilate": cv2.MORPH_DILATE, "open": cv2.MORPH_OPEN,
           "close": cv2.MORPH_CLOSE, "gradient": cv2.MORPH_GRADIENT,
           "tophat": cv2.MORPH_TOPHAT, "blackhat": cv2.MORPH_BLACKHAT}
    return cv2.morphologyEx(img, ops[op], ker)


# ----------------------------------------------------------------------------
# 6) Çözünürlük / sıkıştırma / kapatma (CCTV koşulları)
# ----------------------------------------------------------------------------
def low_res(img, factor):
    """Görüntüyü factor kat küçültüp geri büyütür (düşük çözünürlüklü kamera)."""
    h, w = img.shape[:2]
    s = cv2.resize(img, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
    return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg(img, quality):
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)


def occlusion(img, frac, seed=None):
    """Görüntünün rastgele bir bölgesini siyah kareyle kapatır (frac = alan oranı)."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    s = int(np.sqrt(frac) * min(h, w))
    if s == 0:
        return img.copy()
    y, x = rng.integers(0, h - s + 1), rng.integers(0, w - s + 1)
    out = img.copy()
    out[y:y + s, x:x + s] = 0
    return out


# ----------------------------------------------------------------------------
# 7) Frekans alanı
# ----------------------------------------------------------------------------
def fft_spectrum(img):
    f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    return np.log1p(np.abs(f))


def fft_filter(img, radius, kind="low"):
    """İdeal alçak/yüksek geçiren filtre (Fourier uzayında dairesel maske)."""
    h, w = img.shape
    f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    yy, xx = np.ogrid[:h, :w]
    d = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
    mask = (d <= radius) if kind == "low" else (d > radius)
    out = np.real(np.fft.ifft2(np.fft.ifftshift(f * mask)))
    if kind == "high":
        out = cv2.normalize(np.abs(out), None, 0, 255, cv2.NORM_MINMAX)
    return np.clip(out, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# Eğitim varyantları: (train/valid/test hepsine aynı işlem uygulanır)
# ----------------------------------------------------------------------------
def random_dark(img, rng):
    """Eğitim augment'i: görüntülerin yarısını rastgele seviyede karartır."""
    if rng.random() < 0.5:
        return img
    return gamma(img, rng.uniform(1.5, 3.5))


VARIANTS = {
    "hist_esitleme": hist_eq,
    "clahe":         clahe,
    "medyan":        lambda im: median(im, 3),
    "keskin":        lambda im: unsharp(im, 1.0),
    "kenar_sobel":   sobel,                        # sadece kenar bilgisi
    "dusuk_coz":     lambda im: low_res(im, 4),    # 416 -> 104 -> 416
    "karanlik":      lambda im: gamma(im, 3.0),    # tüm veri karanlık
}


def build_variant(name, fn=None, train_fn=None, src_root=DATA_ROOT, overwrite=False):
    """Tüm bölümlere fn'i uygulayıp islenmis_veri/<name>/ altına kaydeder.
    train_fn(img, rng) verilirse sadece train bölümünde onun yerine kullanılır
    (ör. yalnızca eğitimde rastgele augment). data.yaml dosyasının yolunu döndürür."""
    fn = fn or VARIANTS.get(name, lambda im: im)
    dst = VARIANT_ROOT / name
    yaml_path = dst / "data.yaml"
    if yaml_path.exists() and not overwrite:
        return yaml_path
    rng = np.random.default_rng(0)
    for split in SPLITS:
        use_aug = split == "train" and train_fn is not None
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        shutil.copytree(Path(src_root) / split / "labels", dst / split / "labels", dirs_exist_ok=True)
        for p in list_images(split, src_root):
            im = imread_gray(p)
            out = train_fn(im, rng) if use_aug else fn(im)
            cv2.imwrite(str(dst / split / "images" / p.name), to3(out))
    write_yaml(yaml_path, dst)
    return yaml_path


def write_yaml(yaml_path, root):
    root = Path(root).resolve().as_posix()
    Path(yaml_path).write_text(
        f"path: {root}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        f"nc: 2\nnames: ['person', 'weapon']\n", encoding="utf-8")
    return yaml_path


def original_yaml():
    """Orijinal veri için mutlak yollu yaml (Roboflow'un göreli yolları yerine)."""
    VARIANT_ROOT.mkdir(exist_ok=True)
    return write_yaml(VARIANT_ROOT / "orijinal.yaml", DATA_ROOT)


# ----------------------------------------------------------------------------
# YOLO değerlendirme yardımcıları
# ----------------------------------------------------------------------------
def yolo_eval(model, yaml, split="test", imgsz=416, batch=32, device=0):
    """Ultralytics val -> sözlük (genel ve sınıf bazlı metrikler)."""
    from ultralytics import YOLO
    m = model if not isinstance(model, (str, Path)) else YOLO(str(model))
    r = m.val(data=str(yaml), split=split, imgsz=imgsz, batch=batch, device=device, workers=0,
              plots=False, verbose=False, project=str(RUNS / "_val"), name="tmp", exist_ok=True)
    idx = {c: i for i, c in enumerate(r.box.ap_class_index.tolist())}
    g = lambda arr, c: float(arr[idx[c]]) if c in idx else 0.0
    return dict(P=float(r.box.mp), R=float(r.box.mr), mAP50=float(r.box.map50), mAP50_95=float(r.box.map),
                silah_P=g(r.box.p, 1), silah_R=g(r.box.r, 1), silah_AP50=g(r.box.ap50, 1), kisi_AP50=g(r.box.ap50, 0))


EVAL_TMP = VARIANT_ROOT / "_eval_tmp"


def make_eval_set(fn, split="test", src_root=DATA_ROOT):
    """split görüntülerine fn uygulayıp geçici bir değerlendirme kümesi oluşturur, yaml yolunu döndürür."""
    img_dir, lab_dir = EVAL_TMP / "images", EVAL_TMP / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    if not lab_dir.exists():
        shutil.copytree(Path(src_root) / split / "labels", lab_dir)
    for c in EVAL_TMP.glob("*.cache"):
        c.unlink()
    for i, p in enumerate(list_images(split, src_root)):
        cv2.imwrite(str(img_dir / p.name), to3(fn(imread_gray(p), i)))
    y = EVAL_TMP / "data.yaml"
    root = EVAL_TMP.resolve().as_posix()
    y.write_text(f"path: {root}\ntrain: images\nval: images\ntest: images\nnc: 2\nnames: ['person', 'weapon']\n",
                 encoding="utf-8")
    return y


# ----------------------------------------------------------------------------
# Veri sızıntısı: içerik benzerliği, sahne grupları ve sahneye göre bölme
# ----------------------------------------------------------------------------
def find_image(name, root=DATA_ROOT):
    """Bir görüntü dosyasının şu an hangi bölümde (train/valid/test) olduğunu bulup yolunu döndürür."""
    for s in SPLITS:
        p = Path(root) / s / "images" / name
        if p.exists():
            return p
    raise FileNotFoundError(name)


def image_embeddings(paths, size=32):
    """Her görüntü için küçük bir 'parmak izi' vektörü ve yatay aynalanmış hali.
    32x32'ye küçült -> 3x3 medyan (tuz-biber gürültüsünün etkisini azaltır) -> ortalamayı çıkar -> birim uzunluk.
    İki vektörün iç çarpımı, iki görüntünün korelasyonudur (1 = aynı, 0 = ilgisiz)."""
    X, XF = [], []
    for p in paths:
        g = cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (size, size), interpolation=cv2.INTER_AREA)
        g = cv2.medianBlur(g, 3).astype(np.float32)
        X.append(g.ravel()); XF.append(g[:, ::-1].ravel())
    def nrm(M):
        M = M - M.mean(1, keepdims=True)
        return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-6)
    return nrm(np.stack(X)), nrm(np.stack(XF))


def similarity_matrix(X, XF):
    """Tüm görüntü çiftleri için benzerlik; Roboflow kopyaları aynalanmış olabileceği için aynalı hali de dikkate alınır."""
    S = np.maximum(X @ X.T, X @ XF.T)
    np.fill_diagonal(S, 0)
    return S


def scene_groups(S, names, thr=0.75, name_thr=0.50):
    """Benzer görüntüleri sahne gruplarına toplar.
    1) Ortalama bağlantılı hiyerarşik kümeleme: bir görüntü, grubun geneline ortalama > thr benziyorsa gruba girer
       (tek bağlantılı kümelemedeki 'zincirleme' ile alakasız görüntülerin birleşmesini önler).
    2) Roboflow'un aynı kaynaktan ürettiği kopyalar (dosya adında '.rf.' öncesi aynı) birbirine > name_thr
       benziyorsa aynı gruba alınır ('1.png' gibi genel adlar farklı fotoğraflarda tekrar ettiği için benzerlik şartı var).
    Dönen dizi: her görüntünün sahne numarası (0 = en büyük sahne)."""
    from collections import defaultdict
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    D = np.clip(1 - (S + S.T) / 2, 0, 2)
    np.fill_diagonal(D, 0)
    kume = fcluster(linkage(squareform(D, checks=False), method="average"), t=1 - thr, criterion="distance")
    par = {k: k for k in set(kume)}
    def bul(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    ad = defaultdict(list)
    for i, n in enumerate(names):
        ad[n.split(".rf.")[0]].append(i)
    for idx in ad.values():
        for a in idx:
            for b in idx:
                if a < b and S[a, b] > name_thr:
                    par[bul(kume[a])] = bul(kume[b])
    sahne = np.array([bul(k) for k in kume])
    sira = {s: i for i, s in enumerate(sorted(set(sahne), key=lambda s: (-(sahne == s).sum(), s)))}
    return np.array([sira[s] for s in sahne])


def scene_split(S, scenes, n_weapons, thr=0.75, max_scene=40, targets=(0.80, 0.12, 0.08), seed=0):
    """Sahneleri bütün halinde train/valid/test'e dağıtır.
    - Başka bir sahneyle benzerliği > thr olan (bağlantılı) sahneler ve max_scene'den büyük sahneler train'de kalır;
      böylece valid/test'teki hiçbir görüntünün train'de benzeri olmaz.
    - Diğer sahneler rastgele sırayla, görüntü ve silah sayısı hedefin en çok gerisinde kalan bölüme (valid/test) gider."""
    hedef = dict(zip(SPLITS, targets))
    sahneler = np.unique(scenes)
    order = np.argsort(scenes, kind="stable")
    starts = np.searchsorted(scenes[order], sahneler)
    B = np.maximum.reduceat(np.maximum.reduceat(S[:, order], starts, axis=1)[order], starts, axis=0)
    np.fill_diagonal(B, 0)
    bagli = (B > thr).any(1)
    n = np.bincount(scenes, minlength=len(sahneler)); w = np.bincount(scenes, weights=n_weapons, minlength=len(sahneler))
    N, W = n.sum(), w.sum()
    bolum = np.array(["train"] * len(sahneler), dtype=object)
    say = {"valid": [0, 0], "test": [0, 0]}
    for k in np.random.default_rng(seed).permutation(len(sahneler)):
        if n[k] > max_scene or bagli[k]:
            continue
        acik = {s: (hedef[s] - say[s][0] / N) + (hedef[s] - say[s][1] / W) for s in say}
        s = max(acik, key=acik.get)
        if acik[s] <= 0:
            continue
        bolum[k] = s; say[s][0] += n[k]; say[s][1] += w[k]
    return bolum[scenes]


def apply_split(names, new_split, root=DATA_ROOT):
    """Görüntüleri (ve etiketlerini) yeni bölümlerine taşır. Hiçbir dosya silinmez; zaten yerindeyse dokunmaz.
    Bir şey taşındıysa Ultralytics etiket önbelleklerini (labels.cache) siler. Taşınan görüntü sayısını döndürür."""
    tasinan = 0
    for name, s in zip(names, new_split):
        src = find_image(name, root)
        if src.parent.parent.name == s:
            continue
        dst = Path(root) / s / "images" / name
        shutil.move(str(src), str(dst))
        lab = label_path_for(src)
        if lab.exists():
            shutil.move(str(lab), str(label_path_for(dst)))
        tasinan += 1
    if tasinan:                                   # sadece bir şey taşındıysa önbellekler eskimiştir
        for c in Path(root).glob("*/labels.cache"):
            c.unlink()
    return tasinan
