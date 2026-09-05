"""
cluster_labeler.py
──────────────────
Unsupervised image labeler — no manual annotation needed.

Pipeline:
  1. Sliding-window region proposal (3 scales)
  2. ResNet-18 CNN feature extraction (512-d per patch)
  3. PCA dimensionality reduction (→ 64-d)
  4. K-Means OR DBSCAN clustering
  5. NMS per cluster per image → best bounding boxes
  6. Write YOLO-format .txt pseudo-labels
  7. Return cluster thumbnails (base64) for UI preview
"""

import os
import cv2
import json
import base64
import logging
from PIL import Image

import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms

from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class ClusterLabeler:
    """
    Full unsupervised pseudo-labeling pipeline.
    Usage:
        labeler = ClusterLabeler()
        result  = labeler.process(image_paths, dataset_dir, n_clusters=5)
    """

    # --- Tunables -----------------------------------------------------------
    MIN_VARIANCE   = 150.0   # discard near-uniform (background) patches
    MAX_PATCHES    = 90      # max patches kept per image (by variance rank)
    THUMB_SIZE     = (96, 72)
    # ------------------------------------------------------------------------

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"ClusterLabeler → device: {self.device}")
        self._load_backbone()

    # ── Backbone ─────────────────────────────────────────────────────────────

    def _load_backbone(self):
        """ResNet-18 stripped of its classifier → 512-d embeddings."""
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone = torch.nn.Sequential(*list(m.children())[:-1])
        self.backbone.eval().to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225],
            ),
        ])

    # ── Region proposal ──────────────────────────────────────────────────────

    def _propose_patches(self, img_bgr):
        """
        Sliding window at 3 scale factors.
        Returns list of dicts: {x1, y1, x2, y2, crop, score}.
        score = pixel variance (higher → more texture → more likely an object).
        """
        h, w   = img_bgr.shape[:2]
        result = []

        for scale in (0.25, 0.45, 0.65):
            pw = max(48, int(w * scale))
            ph = max(48, int(h * scale))
            sx = max(16, int(pw * 0.50))
            sy = max(16, int(ph * 0.50))

            for y in range(0, max(1, h - ph + 1), sy):
                for x in range(0, max(1, w - pw + 1), sx):
                    crop  = img_bgr[y: y + ph, x: x + pw]
                    score = float(np.var(crop.astype(np.float32)))
                    if score < self.MIN_VARIANCE:
                        continue
                    result.append(
                        dict(x1=x, y1=y, x2=x + pw, y2=y + ph,
                             crop=crop, score=score)
                    )

        result.sort(key=lambda p: p["score"], reverse=True)
        return result[: self.MAX_PATCHES]

    # ── Feature extraction ────────────────────────────────────────────────────

    @torch.no_grad()
    def _extract_features(self, crops, batch_size=32):
        """Return (N, 512) float32 array."""
        out = []
        for i in range(0, len(crops), batch_size):
            batch = []
            for c in crops[i: i + batch_size]:
                pil = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
                batch.append(self.transform(pil))
            t   = torch.stack(batch).to(self.device)
            emb = self.backbone(t).squeeze(-1).squeeze(-1)
            out.append(emb.cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, 512), dtype=np.float32)

    # ── Clustering ────────────────────────────────────────────────────────────

    def _cluster(self, features, n_clusters=5, method="kmeans"):
        """
        PCA → cluster.
        Returns (labels array, fitted pca, fitted scaler).
        """
        scaler = StandardScaler()
        X      = scaler.fit_transform(features)

        n_comp = min(64, X.shape[0] - 1, X.shape[1])
        pca    = PCA(n_components=n_comp, random_state=42)
        X_pca  = pca.fit_transform(X)

        if method == "dbscan":
            cl     = DBSCAN(eps=0.8, min_samples=3, metric="cosine")
        else:
            k  = min(n_clusters, X_pca.shape[0] - 1)
            cl = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)

        labels = cl.fit_predict(X_pca)
        return labels, pca, scaler

    # ── Patch NMS ─────────────────────────────────────────────────────────────

    @staticmethod
    def _iou(a, b):
        xi1 = max(a["x1"], b["x1"]); yi1 = max(a["y1"], b["y1"])
        xi2 = min(a["x2"], b["x2"]); yi2 = min(a["y2"], b["y2"])
        inter  = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
        area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
        return inter / (area_a + area_b - inter + 1e-9)

    def _nms(self, patches, iou_thresh=0.45):
        patches = sorted(patches, key=lambda p: p["score"], reverse=True)
        kept    = []
        for p in patches:
            if all(self._iou(p, k) < iou_thresh for k in kept):
                kept.append(p)
        return kept

    # ── YOLO label writer ─────────────────────────────────────────────────────

    @staticmethod
    def _write_label(path, img_h, img_w, annotations):
        """annotations: list of (class_id, x1, y1, x2, y2) — pixel coords."""
        with open(path, "w") as f:
            for cid, x1, y1, x2, y2 in annotations:
                cx = (x1 + x2) / 2 / img_w
                cy = (y1 + y2) / 2 / img_h
                bw = (x2 - x1) / img_w
                bh = (y2 - y1) / img_h
                f.write(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

    # ── Thumbnail helper ──────────────────────────────────────────────────────

    def _thumb_b64(self, crop_bgr):
        t = cv2.resize(crop_bgr, self.THUMB_SIZE)
        _, buf = cv2.imencode(".jpg", t, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return base64.b64encode(buf).decode()

    # ── Main pipeline ─────────────────────────────────────────────────────────

    def process(self, image_paths, dataset_dir, n_clusters=5, method="kmeans"):
        """
        Run the full pipeline on a list of image file paths.

        Returns:
            {
              "n_clusters":  int,
              "clusters": [
                { "id": int, "count": int,
                  "thumbnails": [b64str, ...],
                  "suggested_name": str },
                ...
              ],
              "stats": { "total_patches": int, "images_processed": int }
            }
        """
        os.makedirs(os.path.join(dataset_dir, "images", "train"), exist_ok=True)
        os.makedirs(os.path.join(dataset_dir, "labels", "train"), exist_ok=True)

        # ── 1. Collect patches from all images ────────────────────────────────
        all_patches   = []   # flat list of patch dicts
        patch_to_img  = []   # index into img_meta for each patch
        img_meta      = []   # (path, h, w)

        for img_path in image_paths:
            img = cv2.imread(img_path)
            if img is None:
                logger.warning(f"Cannot read: {img_path}")
                continue
            h, w = img.shape[:2]
            img_meta.append((img_path, h, w))
            patches = self._propose_patches(img)
            logger.info(f"  {os.path.basename(img_path)}: {len(patches)} patches")
            for p in patches:
                all_patches.append(p)
                patch_to_img.append(len(img_meta) - 1)

        if len(all_patches) < 2:
            raise ValueError(
                "Too few valid patches found. "
                "Try uploading more images or use higher-resolution images."
            )

        # ── 2. Feature extraction ─────────────────────────────────────────────
        logger.info(f"Extracting features for {len(all_patches)} patches …")
        crops    = [p["crop"] for p in all_patches]
        features = self._extract_features(crops)

        # ── 3. Clustering ─────────────────────────────────────────────────────
        logger.info(f"Clustering ({method}, k={n_clusters}) …")
        labels, pca, scaler = self._cluster(features, n_clusters, method)

        unique_labels = sorted(set(labels) - {-1})   # drop DBSCAN noise
        n_actual      = len(unique_labels)
        remap         = {old: new for new, old in enumerate(unique_labels)}

        # ── 4. NMS + pseudo-label writing ─────────────────────────────────────
        logger.info("Writing pseudo-labels …")

        # Organise: img_idx → cluster_id → [patches]
        img_cluster: dict = {}
        for pi, (patch, lbl) in enumerate(zip(all_patches, labels)):
            if lbl == -1:
                continue
            cid = remap[lbl]
            ii  = patch_to_img[pi]
            img_cluster.setdefault(ii, {}).setdefault(cid, []).append(patch)

        cluster_thumbs: dict = {c: [] for c in range(n_actual)}

        for img_idx, (img_path, h, w) in enumerate(img_meta):
            annotations = []
            for cid, patches in img_cluster.get(img_idx, {}).items():
                best = self._nms(patches, iou_thresh=0.40)[:3]
                for p in best:
                    annotations.append((cid, p["x1"], p["y1"], p["x2"], p["y2"]))
                if len(cluster_thumbs[cid]) < 4:
                    cluster_thumbs[cid].append(best[0]["crop"])

            if not annotations:
                continue

            stem    = os.path.splitext(os.path.basename(img_path))[0]
            dst_img = os.path.join(dataset_dir, "images", "train", stem + ".jpg")
            dst_lbl = os.path.join(dataset_dir, "labels", "train", stem + ".txt")
            cv2.imwrite(dst_img, cv2.imread(img_path))
            self._write_label(dst_lbl, h, w, annotations)

        # ── 5. Build preview payload ──────────────────────────────────────────
        clusters_info = []
        for cid in range(n_actual):
            patch_count = sum(1 for l in labels if remap.get(l, -1) == cid)
            thumbs      = [self._thumb_b64(c) for c in cluster_thumbs.get(cid, [])[:4]]
            clusters_info.append({
                "id":             cid,
                "count":          patch_count,
                "thumbnails":     thumbs,
                "suggested_name": f"class_{cid}",
            })

        return {
            "n_clusters": n_actual,
            "clusters":   clusters_info,
            "stats": {
                "total_patches":     len(all_patches),
                "images_processed":  len(img_meta),
            },
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def save_class_names(dataset_dir, class_names):
        with open(os.path.join(dataset_dir, "class_names.json"), "w") as f:
            json.dump(class_names, f, indent=2)
