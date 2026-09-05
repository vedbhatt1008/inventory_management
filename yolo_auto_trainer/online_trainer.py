"""
online_trainer.py
─────────────────
YOLOv8 training job manager with:
  • Background thread training (non-blocking Flask)
  • Job state persisted as JSON on disk
  • Incremental / online re-training from last best.pt
  • Per-epoch progress callback → live UI updates
"""

import os
import json
import shutil
import threading
import logging
from datetime import datetime

from ultralytics import YOLO

logger = logging.getLogger(__name__)

# Set by app.py at startup
JOBS_DIR    = None
WEIGHTS_DIR = None


# ── Job status constants ───────────────────────────────────────────────────────

class S:
    PENDING = "pending"
    RUNNING = "running"
    DONE    = "done"
    FAILED  = "failed"


# ── Job state helpers ──────────────────────────────────────────────────────────

def _job_path(job_id: str) -> str:
    return os.path.join(JOBS_DIR, f"{job_id}.json")


def create_job(job_id: str, model_name: str, n_classes: int,
               class_names: list) -> dict:
    state = {
        "id":          job_id,
        "model_name":  model_name,
        "n_classes":   n_classes,
        "class_names": class_names,
        "status":      S.PENDING,
        "progress":    0,
        "log":         [],
        "created_at":  datetime.now().isoformat(),
        "pt_path":     None,
        "incremental": False,
    }
    os.makedirs(JOBS_DIR, exist_ok=True)
    _save_job(state)
    return state


def get_job(job_id: str) -> dict | None:
    try:
        with open(_job_path(job_id)) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def _save_job(state: dict):
    with open(_job_path(state["id"]), "w") as f:
        json.dump(state, f, indent=2)


def _update(job_id: str, **kwargs):
    state = get_job(job_id) or {}
    state.update(kwargs)
    _save_job(state)


def _log(job_id: str, line: str):
    state = get_job(job_id) or {}
    log   = state.get("log", [])
    log.append(line)
    log   = log[-80:]    # keep last 80 lines
    _update(job_id, log=log)


# ── data.yaml writer ──────────────────────────────────────────────────────────

def _make_data_yaml(dataset_dir: str, class_names: list) -> str:
    content = (
        f"path: {dataset_dir}\n"
        f"train: images/train\n"
        f"val:   images/train\n"      # use train as val for small datasets
        f"nc: {len(class_names)}\n"
        f"names: {class_names}\n"
    )
    p = os.path.join(dataset_dir, "data.yaml")
    with open(p, "w") as f:
        f.write(content)
    return p


# ── Training thread ───────────────────────────────────────────────────────────

def _train_thread(job_id: str, dataset_dir: str, model_name: str,
                  weights: str, epochs: int, imgsz: int,
                  class_names: list, incremental: bool):
    ts = lambda: datetime.now().strftime("%H:%M:%S")
    try:
        _update(job_id, status=S.RUNNING, progress=0, incremental=incremental)
        _log(job_id, f"[{ts()}] {'Incremental re-' if incremental else ''}Training started")
        _log(job_id, f"  Weights  : {os.path.basename(weights)}")
        _log(job_id, f"  Classes  : {class_names}")
        _log(job_id, f"  Epochs   : {epochs}")
        _log(job_id, f"  Img size : {imgsz}")

        yaml_path = _make_data_yaml(dataset_dir, class_names)
        model     = YOLO(weights)

        # ── Per-epoch progress callback ────────────────────────────────────
        def _on_epoch_end(trainer):
            ep  = trainer.epoch + 1
            pct = int(ep / epochs * 100)
            metrics = getattr(trainer, "metrics", {}) or {}
            # try different attribute names across ultralytics versions
            loss_val = None
            for attr in ("loss", "tloss", "box_loss"):
                v = getattr(trainer, attr, None)
                if v is not None:
                    try:
                        loss_val = float(v)
                    except Exception:
                        pass
                    break
            loss_str = f"  loss={loss_val:.4f}" if loss_val is not None else ""
            _update(job_id, progress=pct)
            _log(job_id, f"[{ts()}] Epoch {ep}/{epochs}{loss_str}")

        model.add_callback("on_train_epoch_end", _on_epoch_end)

        # ── Run training ──────────────────────────────────────────────────
        run_dir = os.path.join(dataset_dir, "runs", job_id)
        model.train(
            data     = yaml_path,
            epochs   = epochs,
            imgsz    = imgsz,
            project  = run_dir,
            name     = "train",
            exist_ok = True,
            verbose  = False,
        )

        # ── Copy best.pt to weights/ ──────────────────────────────────────
        best_pt = os.path.join(run_dir, "train", "weights", "best.pt")
        if not os.path.exists(best_pt):
            raise FileNotFoundError(f"best.pt not found at {best_pt}")

        out_dir = os.path.join(WEIGHTS_DIR, model_name)
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, "best.pt")
        shutil.copy2(best_pt, dst)

        _log(job_id, f"[{ts()}] ✅ Training complete!")
        _log(job_id, f"  Saved → {dst}")
        _update(job_id, status=S.DONE, progress=100, pt_path=dst)

    except Exception as exc:
        logger.exception("Training thread crashed")
        _log(job_id, f"[{ts()}] ❌ ERROR: {exc}")
        _update(job_id, status=S.FAILED)


# ── Public API ─────────────────────────────────────────────────────────────────

def start_training(job_id: str, dataset_dir: str, model_name: str,
                   class_names: list, base_weights: str = "yolov8n.pt",
                   epochs: int = 30, imgsz: int = 640) -> threading.Thread:
    """Start a fresh YOLOv8 training run in a daemon thread."""
    t = threading.Thread(
        target = _train_thread,
        args   = (job_id, dataset_dir, model_name,
                  base_weights, epochs, imgsz, class_names, False),
        daemon = True,
        name   = f"train-{job_id[:8]}",
    )
    t.start()
    return t


def start_incremental(job_id: str, dataset_dir: str, model_name: str,
                      class_names: list, last_pt: str) -> threading.Thread:
    """
    Online learning: fine-tune from the most recent best.pt.
    Uses fewer epochs (10) → fast incremental update (~2-5 min).
    """
    t = threading.Thread(
        target = _train_thread,
        args   = (job_id, dataset_dir, model_name,
                  last_pt, 10, 640, class_names, True),
        daemon = True,
        name   = f"incr-{job_id[:8]}",
    )
    t.start()
    return t


def list_trained_models() -> list[dict]:
    """Return all finished models with their .pt paths."""
    if not WEIGHTS_DIR or not os.path.isdir(WEIGHTS_DIR):
        return []
    result = []
    for name in os.listdir(WEIGHTS_DIR):
        pt = os.path.join(WEIGHTS_DIR, name, "best.pt")
        if os.path.exists(pt):
            result.append({"name": name, "pt_path": pt})
    return result
