from pathlib import Path
import shutil, time, torch, yaml
from ultralytics import YOLO

ROOT   = Path("/kaggle/input/datasets/henriktrland/roadpolesdata")
IPHONE = ROOT / "Road_poles_iPhone"
V1     = ROOT / "roadpoles_v1"
MSJ    = ROOT / "RoadPoles-MSJ"
RUNS   = Path.cwd() / "runs"
LOCAL  = RUNS / "iphone_local"

MODEL     = "yolo26s.pt"
EPOCHS    = 75
PATIENCE  = 20
IMGSZ     = 1280
V1_REPEAT = 2  # balances 942 iPhone : 644 v1 train images

CONF_IPHONE, IOU_IPHONE = 0.10, 0.45
CONF_V1,     IOU_V1     = 0.03, 0.30  # lower thresholds suit v1's thin-pole geometry

TRAIN_KWARGS = {
    "close_mosaic": 10,
    "dfl":          2.0,
    "weight_decay": 0.0005,
    "mosaic":       0.5,
    "scale":        0.3,
    "lr0":          0.01,
    "lrf":          0.01,
    "momentum":     0.937,
    "box":          7.5,
}

N_GPUS        = torch.cuda.device_count()
HAS_CUDA      = N_GPUS > 0
DEVICE        = list(range(N_GPUS)) if N_GPUS > 1 else (0 if HAS_CUDA else "cpu")
DEVICE_SINGLE = 0 if HAS_CUDA else "cpu"
TRAIN_BATCH   = 16 if N_GPUS > 1 else (-1 if HAS_CUDA else 8)  # -1 = YOLO auto-batch
print(f"GPUs: {N_GPUS} | device={DEVICE} | batch={TRAIN_BATCH}")

# Kaggle mounts /input read-only
RUNS.mkdir(parents=True, exist_ok=True)
for src, dst in [
    (IPHONE / "images/Train/train",    LOCAL / "images/Train/train"),
    (IPHONE / "images/Validation/val", LOCAL / "images/Validation/val"),
    (IPHONE / "images/Test/test",      LOCAL / "images/Test/test"),
    (IPHONE / "labels/Train/train",    LOCAL / "labels/Train/train"),
    (IPHONE / "labels/Validation/val", LOCAL / "labels/Validation/val"),
]:
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)


def count_annotations(lbl_dir: Path) -> tuple[int, int]:
    files = list(lbl_dir.glob("*.txt"))
    anns  = sum(1 for f in files for line in f.open() if line.strip())
    return len(files), anns


ip_tr_n, ip_tr_a = count_annotations(LOCAL / "labels/Train/train")
ip_vl_n, ip_vl_a = count_annotations(LOCAL / "labels/Validation/val")
v1_tr_n, v1_tr_a = count_annotations(V1 / "train/labels")
v1_vl_n, v1_vl_a = count_annotations(V1 / "valid/labels")

print(f"\n  {'':10s} {'train img':>9} {'train ann':>9} {'val img':>7} {'val ann':>7}")
for row in [("iPhone", ip_tr_n, ip_tr_a, ip_vl_n, ip_vl_a),
            ("v1",     v1_tr_n, v1_tr_a, v1_vl_n, v1_vl_a)]:
    print(f"  {row[0]:10s} {row[1]:>9} {row[2]:>9} {row[3]:>7} {row[4]:>7}")
print(f"\n  Training balance: iPhone {ip_tr_n}  vs  v1 {v1_tr_n}×{V1_REPEAT} = {v1_tr_n*V1_REPEAT}")

names = yaml.safe_load((IPHONE / "data.yaml").read_text())["names"]

DATA_YAML = RUNS / "data.yaml"
DATA_YAML.write_text(yaml.safe_dump({
    "path":  "/",
    "train": [str(LOCAL / "images/Train/train")] + [str(V1 / "train/images")] * V1_REPEAT,
    "val":   [str(LOCAL / "images/Validation/val"), str(V1 / "valid/images")],
    "test":  str(LOCAL / "images/Test/test"),
    "names": names,
    "nc":    len(names),
}, sort_keys=False))

NAME = "exp_baseline"
t0      = time.time()
results = YOLO(MODEL).train(
    data=str(DATA_YAML), epochs=EPOCHS, imgsz=IMGSZ,
    batch=TRAIN_BATCH, device=DEVICE,
    cache=False, amp=HAS_CUDA, cos_lr=True, patience=PATIENCE, workers=2,
    project=str(RUNS), name=NAME, exist_ok=True,
    plots=True, save=True, verbose=False,
    **TRAIN_KWARGS,
)
train_time   = time.time() - t0
run_dir      = Path(results.save_dir) if hasattr(results, "save_dir") else RUNS / NAME
best_weights = run_dir / "weights" / "best.pt"
best         = YOLO(str(best_weights))
print(f"Done in {train_time/60:.0f} min  ->  {best_weights}")

metrics = best.val(
    data=str(DATA_YAML), imgsz=IMGSZ, batch=8,
    device=DEVICE_SINGLE, half=HAS_CUDA,
    project=str(RUNS), name=f"{NAME}_val", exist_ok=True,
    plots=False, verbose=False,
)
r = metrics.results_dict
print(
    f"\nVal  P={r['metrics/precision(B)']:.4f}"
    f"  R={r['metrics/recall(B)']:.4f}"
    f"  mAP50={r['metrics/mAP50(B)']:.4f}"
    f"  mAP50-95={r['metrics/mAP50-95(B)']:.4f}"
    f"  {metrics.speed['inference']:.1f} ms/img"
)


def make_submission(label: str, source: Path, conf: float, iou: float) -> tuple[str, str]:
    tag        = f"{NAME}_{label}_c{int(conf*100):02d}_i{int(iou*100):02d}"
    labels_dir = RUNS / "submission" / tag / "labels"
    best.predict(
        source=str(source), imgsz=IMGSZ, device=DEVICE_SINGLE, half=HAS_CUDA,
        conf=conf, iou=iou, save_txt=True, save_conf=True,
        project=str(RUNS / "submission"), name=tag, exist_ok=True, verbose=False,
    )
    labels_dir.mkdir(parents=True, exist_ok=True)
    for img in source.iterdir():
        if img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            (labels_dir / f"{img.stem}.txt").touch(exist_ok=True)
    return tag, shutil.make_archive(str(RUNS / f"submission_{tag}"), "zip", root_dir=labels_dir)


IPHONE_SUB, iphone_zip = make_submission("iphone", LOCAL / "images/Test/test", CONF_IPHONE, IOU_IPHONE)
V1_SUB, v1_zip = make_submission("v1", V1 / "test/images", CONF_V1, IOU_V1)
print(f"\n  [iphone]  conf={CONF_IPHONE} iou={IOU_IPHONE}  ->  {iphone_zip}")
print(f"  [v1]  conf={CONF_V1} iou={IOU_V1}  ->  {v1_zip}")