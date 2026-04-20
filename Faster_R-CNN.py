#celle 1
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch", "torchvision"], check=False)

#celle 2
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
from torchvision.transforms import functional as F

# Samme Kaggle-rotkatalog som i kode7: .../Poles2025/roadpoles_v1
DATASET_ROOT = Path("/kaggle/input/datasets/karli250702/poles-2025/Poles2025/roadpoles_v1")
OUTPUT_DIR = Path("/kaggle/working/runs/fasterrcnn_roadpoles_v1")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_IMAGES = DATASET_ROOT / "train" / "images"
TRAIN_LABELS = DATASET_ROOT / "train" / "labels"
VAL_IMAGES = DATASET_ROOT / "valid" / "images"
VAL_LABELS = DATASET_ROOT / "valid" / "labels"
TEST_IMAGES = DATASET_ROOT / "test" / "images"

NUM_CLASSES = 2
NUM_EPOCHS = 60
BATCH_SIZE = 2
LR = 5e-4
WEIGHT_DECAY = 1e-4
MIN_SIZE = 960
SCORE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5

required = [TRAIN_IMAGES, TRAIN_LABELS, VAL_IMAGES, VAL_LABELS, TEST_IMAGES]
missing = [str(p) for p in required if not p.exists()]
if missing:
    raise FileNotFoundError("Missing required paths:\n" + "\n".join(missing))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def yolo_to_xyxy(xc: float, yc: float, w: float, h: float, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    bw = w * img_w
    bh = h * img_h
    x1 = (xc * img_w) - bw / 2
    y1 = (yc * img_h) - bh / 2
    x2 = (xc * img_w) + bw / 2
    y2 = (yc * img_h) + bh / 2
    return x1, y1, x2, y2


def xyxy_to_yolo(box: torch.Tensor, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = box.tolist()
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    xc = x1 + bw / 2
    yc = y1 + bh / 2
    return xc / img_w, yc / img_h, bw / img_w, bh / img_h


class PoleDataset(Dataset):
    def __init__(self, images_dir: Path, labels_dir: Path | None = None) -> None:
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.image_paths = sorted([p for p in images_dir.iterdir() if p.is_file()])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        img_w, img_h = image.size
        image_t = F.to_tensor(image)

        if self.labels_dir is None:
            return image_t, img_path.name, (img_w, img_h)

        label_path = self.labels_dir / f"{img_path.stem}.txt"
        boxes: List[List[float]] = []
        labels: List[int] = []
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").strip().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id, xc, yc, w, h = map(float, parts[:5])
                x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, w, h, img_w, img_h)
                x1 = max(0.0, min(x1, img_w - 1))
                y1 = max(0.0, min(y1, img_h - 1))
                x2 = max(0.0, min(x2, img_w - 1))
                y2 = max(0.0, min(y2, img_h - 1))
                if x2 <= x1 or y2 <= y1:
                    continue
                boxes.append([x1, y1, x2, y2])
                labels.append(int(cls_id) + 1)

        boxes_t = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        labels_t = torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)
        target: Dict[str, torch.Tensor] = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx]),
            "iscrowd": torch.zeros((labels_t.shape[0],), dtype=torch.int64),
            "area": (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1]) if boxes_t.numel() else torch.zeros((0,), dtype=torch.float32),
        }
        return image_t, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(num_classes: int):
    model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT", min_size=MIN_SIZE)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


@torch.no_grad()
def evaluate_pr_at_iou(model, loader, device, score_thr=SCORE_THRESHOLD, iou_thr=IOU_THRESHOLD):
    model.eval()
    total_tp, total_fp, total_fn = 0, 0, 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        outputs = model(images)
        for pred, gt in zip(outputs, targets):
            gt_boxes = gt["boxes"].to(device)
            pred_boxes = pred["boxes"][pred["scores"] >= score_thr].to(device)
            if gt_boxes.numel() == 0 and pred_boxes.numel() == 0:
                continue
            if gt_boxes.numel() == 0:
                total_fp += pred_boxes.shape[0]
                continue
            if pred_boxes.numel() == 0:
                total_fn += gt_boxes.shape[0]
                continue
            ious = box_iou(pred_boxes, gt_boxes)
            matched_gt = set()
            tp, fp = 0, 0
            for p_idx in range(ious.shape[0]):
                best_iou, best_gt = torch.max(ious[p_idx], dim=0)
                if float(best_iou.item()) >= iou_thr and int(best_gt.item()) not in matched_gt:
                    matched_gt.add(int(best_gt.item()))
                    tp += 1
                else:
                    fp += 1
            fn = gt_boxes.shape[0] - len(matched_gt)
            total_tp += tp
            total_fp += fp
            total_fn += fn
    precision = total_tp / (total_tp + total_fp + 1e-9)
    recall = total_tp / (total_tp + total_fn + 1e-9)
    return precision, recall


def compute_ap(tp: torch.Tensor, fp: torch.Tensor, n_gt: int) -> float:
    if n_gt == 0:
        return 0.0
    tp_cum = torch.cumsum(tp, dim=0)
    fp_cum = torch.cumsum(fp, dim=0)
    recalls = tp_cum / (n_gt + 1e-9)
    precisions = tp_cum / (tp_cum + fp_cum + 1e-9)

    # Interpolated AP (VOC/COCO style envelope integration)
    mrec = torch.cat([torch.tensor([0.0]), recalls, torch.tensor([1.0])])
    mpre = torch.cat([torch.tensor([0.0]), precisions, torch.tensor([0.0])])
    for i in range(mpre.numel() - 1, 0, -1):
        mpre[i - 1] = torch.maximum(mpre[i - 1], mpre[i])
    idx = torch.where(mrec[1:] != mrec[:-1])[0]
    ap = torch.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).item()
    return float(ap)


@torch.no_grad()
def evaluate_map_metrics(model, loader, device):
    model.eval()
    preds = []
    gts = {}
    image_counter = 0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        outputs = model(images)
        for pred, gt in zip(outputs, targets):
            gt_boxes = gt["boxes"].cpu()
            gts[image_counter] = gt_boxes

            p_boxes = pred["boxes"].cpu()
            p_scores = pred["scores"].cpu()
            for b, s in zip(p_boxes, p_scores):
                preds.append((image_counter, float(s.item()), b))
            image_counter += 1

    n_gt = int(sum(v.shape[0] for v in gts.values()))
    preds = sorted(preds, key=lambda x: x[1], reverse=True)

    def ap_for_iou(iou_thr: float) -> float:
        matched = {k: torch.zeros((v.shape[0],), dtype=torch.bool) for k, v in gts.items()}
        tp_list = []
        fp_list = []
        for img_id, _, box in preds:
            gt_boxes = gts[img_id]
            if gt_boxes.numel() == 0:
                tp_list.append(0.0)
                fp_list.append(1.0)
                continue
            ious = box_iou(box.unsqueeze(0), gt_boxes).squeeze(0)
            best_iou, best_idx = torch.max(ious, dim=0)
            if float(best_iou.item()) >= iou_thr and not matched[img_id][best_idx]:
                matched[img_id][best_idx] = True
                tp_list.append(1.0)
                fp_list.append(0.0)
            else:
                tp_list.append(0.0)
                fp_list.append(1.0)

        if not tp_list:
            return 0.0
        tp_t = torch.tensor(tp_list, dtype=torch.float32)
        fp_t = torch.tensor(fp_list, dtype=torch.float32)
        return compute_ap(tp_t, fp_t, n_gt)

    map50 = ap_for_iou(0.50)
    iou_thresholds = [0.50 + i * 0.05 for i in range(10)]
    map50_95 = float(sum(ap_for_iou(t) for t in iou_thresholds) / len(iou_thresholds))
    precision, recall = evaluate_pr_at_iou(model, loader, device, score_thr=SCORE_THRESHOLD, iou_thr=0.50)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "mAP50": float(map50),
        "mAP50_95": float(map50_95),
    }


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    running = 0.0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running += float(loss.item())
    return running / max(1, len(loader))

#celle 3
train_ds = PoleDataset(TRAIN_IMAGES, TRAIN_LABELS)
val_ds = PoleDataset(VAL_IMAGES, VAL_LABELS)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, collate_fn=collate_fn)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)

model = build_model(NUM_CLASSES).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=NUM_EPOCHS,
    eta_min=LR * 0.1,
)

best_f1 = -1.0
best_path = OUTPUT_DIR / "best_fasterrcnn.pt"
history = []

for epoch in range(1, NUM_EPOCHS + 1):
    train_loss = train_one_epoch(model, train_loader, optimizer, device)
    precision, recall = evaluate_pr_at_iou(model, val_loader, device)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    current_lr = optimizer.param_groups[0]["lr"]
    history.append((epoch, train_loss, precision, recall, f1))
    print(
        f"Epoch {epoch:02d}/{NUM_EPOCHS} | lr={current_lr:.6g} | "
        f"loss={train_loss:.4f} | precision={precision:.4f} | recall={recall:.4f} | f1={f1:.4f}"
    )
    if f1 > best_f1:
        best_f1 = f1
        torch.save(model.state_dict(), best_path)
    scheduler.step()

print(f"Best checkpoint saved to: {best_path}")

#celle 4
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

hist_df = pd.DataFrame(history, columns=["epoch", "train_loss", "precision", "recall", "f1"])
display(hist_df.tail())

ax = hist_df.plot(x="epoch", y=["train_loss"], figsize=(8, 3), title="Faster R-CNN Train Loss")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

ax = hist_df.plot(x="epoch", y=["precision", "recall", "f1"], figsize=(8, 3), title="Faster R-CNN Val Metrics")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Load best model and report final validation metrics comparable to YOLO
model.load_state_dict(torch.load(best_path, map_location=device))
val_metrics = evaluate_map_metrics(model, val_loader, device)
print(f"Precision: {val_metrics['precision']:.6f}")
print(f"Recall:    {val_metrics['recall']:.6f}")
print(f"mAP@50:    {val_metrics['mAP50']:.6f}")
print(f"mAP@50-95: {val_metrics['mAP50_95']:.6f}")

#celle 5
model.eval()

test_dataset = PoleDataset(TEST_IMAGES, labels_dir=None)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

# Single inference setup (best so far)
score_thr = 0.03
nms_thr = 0.60
max_det = 50

with torch.no_grad():
    model.roi_heads.score_thresh = score_thr
    model.roi_heads.nms_thresh = nms_thr
    model.roi_heads.detections_per_img = max_det

    run_name = f"frcnn_s{str(score_thr).replace('.', '')}_n{str(nms_thr).replace('.', '')}"
    pred_root = OUTPUT_DIR / run_name
    labels_dir = pred_root / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    for images, names, sizes in test_loader:
        image = images[0].to(device)
        name = names[0]
        img_w, img_h = sizes[0]

        out = model([image])[0]
        boxes = out["boxes"].cpu()
        scores = out["scores"].cpu()
        labels = out["labels"].cpu()

        txt_path = labels_dir / f"{Path(name).stem}.txt"
        lines = []
        for box, score, label in zip(boxes, scores, labels):
            cls_id = int(label.item()) - 1
            if cls_id < 0:
                continue
            xc, yc, w, h = xyxy_to_yolo(box, img_w, img_h)
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f} {float(score.item()):.6f}")
        txt_path.write_text("\n".join(lines), encoding="utf-8")

    zip_path = OUTPUT_DIR / f"{run_name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for txt in sorted(labels_dir.glob("*.txt")):
            zf.write(txt, arcname=txt.name)

print(f"Created single submission: {zip_path}")
