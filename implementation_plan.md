# Clustering-Based Auto-Train → YOLOv8 Online Learning

Train a new YOLOv8 `.pt` model from **unlabeled images** using visual clustering to
auto-generate pseudo-labels, with incremental online re-training as new images arrive.

---

## How It Works (Pipeline Overview)

```
Raw images (no labels)
        │
        ▼
  ┌─────────────────────────────┐
  │  1. Region Proposal         │  Sliding window / SLIC superpixels
  │     (candidate crops)       │  → extract hundreds of image patches
  └─────────────────────────────┘
        │
        ▼
  ┌─────────────────────────────┐
  │  2. Feature Extraction      │  YOLOv8n backbone (or ResNet-18)
  │     (visual embeddings)     │  → 512-dim vector per patch
  └─────────────────────────────┘
        │
        ▼
  ┌─────────────────────────────┐
  │  3. Clustering              │  K-Means (user picks K = # products)
  │     (pseudo-classes)        │  or DBSCAN (auto-discovers clusters)
  └─────────────────────────────┘
        │
        ▼
  ┌─────────────────────────────┐
  │  4. Pseudo-label generation │  Best-confidence patch per cluster
  │     → YOLO .txt files       │  becomes ground-truth box + class
  └─────────────────────────────┘
        │
        ▼
  ┌─────────────────────────────┐
  │  5. YOLOv8 Fine-tuning      │  Train on pseudo-labels
  │     → saves best.pt         │  (yolov8n.pt as starting backbone)
  └─────────────────────────────┘
        │
        ▼
  ┌─────────────────────────────┐
  │  6. Online Re-training      │  New image arrives →
  │     (incremental)           │  merge into dataset → re-cluster → retrain
  └─────────────────────────────┘
```

---

## Proposed Changes

### New Module: `cluster_labeler.py`

Handles stages 1–4:

**Region Proposal**
- Sliding window over image (3 scales, stride=0.5×window)
- Filter out near-duplicate/overlapping windows (NMS on IoU > 0.7)

**Feature Extraction**
- Use `torchvision.models.resnet18(pretrained=True)` (no GPU needed)
- Strip classifier head → output 512-d embedding per crop
- PCA → reduce to 64-d (faster clustering)

**Clustering**
- **K-Means** (default): user specifies `n_clusters` = number of product types
- **DBSCAN** (optional): auto-discovers clusters, no K needed (slower)
- `scikit-learn` for both

**Pseudo-label Generation**
- Each cluster → one class ID
- For each image: take the top-1 crop per cluster (highest silhouette score) as the bounding box
- Write YOLO `.txt` files: `<class_id> <cx> <cy> <w> <h>` (normalized)

---

### New Module: `online_trainer.py`

Handles stage 5–6:

**Initial Training**
```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")   # start from pretrained backbone
model.train(data="data.yaml", epochs=30, imgsz=640, ...)
# saves: runs/train/<job>/weights/best.pt
# copied → Weights_objects/<model_name>/best.pt
```

**Online Re-training (incremental)**
- Persist a job dataset folder per model name
- On new image upload: extract features → assign to nearest cluster centroid → write label → append to dataset
- Re-train from last `best.pt` (fine-tune, not from scratch): `YOLO("last_best.pt").train(..., epochs=10)`
- Cluster centroids updated via mini-batch K-Means

**Job State (`jobs/<job_id>.json`)**
```json
{
  "status": "running|done|failed",
  "progress": 45,
  "log_tail": ["Epoch 12/30 ..."],
  "model_name": "my_chips",
  "n_classes": 3,
  "class_names": ["lays_blue", "lays_green", "lays_red"]
}
```

---

### Modified: `app2.py` — New Flask Routes

| Route | Method | Description |
|---|---|---|
| `/train` | GET | Show training UI |
| `/train/upload` | POST | Upload raw images (jpg/png/zip), no labels needed |
| `/train/cluster-preview` | POST | Run clustering, return cluster thumbnails + suggested class names |
| `/train/start` | POST | Confirm clusters → start YOLOv8 training in background thread |
| `/train/status/<job_id>` | GET | Poll progress %, log tail, status |
| `/train/download/<name>` | GET | Download `best.pt` |
| `/train/register` | POST | Hot-register new model into MODELS dict (no restart) |
| `/train/add-image` | POST | Online learning: add 1 new image → re-train incrementally |

---

### New Template: `template/train.html`

4-step wizard UI:

**Step 1 — Upload Images**
- Drag-and-drop multiple `.jpg`/`.png` OR a single `.zip`
- No labels needed — shown explicitly in the UI
- Shows image grid preview

**Step 2 — Cluster Preview**
- User picks: `K` (number of product types, 2–20) or "Auto-detect (DBSCAN)"
- Click "Analyze Images" → calls `/train/cluster-preview`
- Shows cluster groups as visual thumbnails (one row per cluster)
- User can rename each cluster (e.g., "Lays Classic", "Lays BBQ")

**Step 3 — Configure & Train**
- Epochs slider (10–100, default 30)
- Base model: yolov8n / yolov8s / yolov8m
- Output model name (text input)
- "Start Training" button

**Step 4 — Monitor & Download**
- Animated progress bar (polls every 2s)
- Scrollable live log
- "Download best.pt" button on completion
- "Add to Detection Sectors" toggle

**Bonus — Online Learning Panel**
- After a model is trained, show "Add New Images" panel
- Upload 1–5 new images → auto-assigned to nearest cluster → incremental retrain
- Button: "Re-train (incremental, ~5 epochs)"

---

## New Python Dependencies

```bash
pip install scikit-learn torchvision torch
```
(Torch is already installed via ultralytics; torchvision may be missing)

---

## Limitations & Honest Trade-offs

> [!WARNING]
> **Clustering ≠ perfect labeling.** Pseudo-labels from unsupervised clustering will have noise (~10–30% incorrect boxes). The model will still train but may need 1–2 rounds of online re-training to improve. For best results: start with >30 images per product type.

> [!NOTE]
> **DBSCAN** is better when you don't know how many products are in the image. **K-Means** is faster and works well when you know the count. The UI will offer both.

> [!TIP]
> Online learning via fine-tuning from `last best.pt` only needs 5–10 epochs per new batch, making incremental updates fast (~2–5 mins on CPU).

---

## Files Summary

| File | Status | Purpose |
|---|---|---|
| `cluster_labeler.py` | NEW | Region proposal + feature extraction + clustering + pseudo-label writer |
| `online_trainer.py` | NEW | YOLOv8 training, job tracking, incremental re-train |
| `app2.py` | MODIFY | Add 8 new routes for training API |
| `template/train.html` | NEW | 4-step training wizard UI |

---

## Verification Plan

1. Upload 10 shelf images → cluster into 3 groups → confirm thumbnails look correct
2. Start training → confirm `best.pt` is created in `Weights_objects/<name>/`
3. Register new model → confirm it appears in `/sectors` response
4. Upload 2 more images via online-learning panel → confirm incremental retrain runs
