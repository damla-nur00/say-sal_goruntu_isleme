"""Orijinal veriyle YOLO11s denemesi; 05 ile aynı ayarlar, sadece model ve epoch farklı.
Kullanım: python yolo11s_orijinal.py <proje_klasoru> <model.pt> <epoch> <isim>"""
import sys, time
from pathlib import Path
proj = Path(sys.argv[1]); sys.path.insert(0, str(proj))
import dip_utils as du
from ultralytics import YOLO

MODEL, EPOCHS, NAME = sys.argv[2], int(sys.argv[3]), sys.argv[4]
IMGSZ = int(sys.argv[5]) if len(sys.argv) > 5 else 416
BATCH = int(sys.argv[6]) if len(sys.argv) > 6 else 32
YAML = du.original_yaml()


def main():
    best = du.RUNS / NAME / "weights" / "best.pt"
    if not best.exists():
        t = time.time(); print(f"[{NAME}] {MODEL}, {EPOCHS} epoch eğitim başlıyor", flush=True)
        YOLO(MODEL).train(data=str(YAML), name=NAME, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, device=0, workers=4,
                          seed=0, deterministic=True, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, patience=0, plots=True,
                          verbose=False, exist_ok=True, project=str(du.RUNS))
        print(f"[{NAME}] bitti: {(time.time() - t) / 60:.1f} dk", flush=True)
    r = du.yolo_eval(best, YAML, split="test", imgsz=IMGSZ)
    print("TEST:", {k: round(v, 3) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
