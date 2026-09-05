"""
app.py  —  YOLOv8 Auto-Trainer  (standalone Flask app)
────────────────────────────────────────────────────────
Run:  python app.py
URL:  http://localhost:9000
"""

import os
import uuid
import json
import zipfile
import logging
import cv2
import base64
import numpy as np

from flask import (Flask, request, jsonify,
                   render_template, send_file, session)

import online_trainer
import cluster_labeler as cl_mod

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ── Directory layout ──────────────────────────────────────────────────────────

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR  = os.path.join(BASE_DIR, "uploads")
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
JOBS_DIR    = os.path.join(BASE_DIR, "jobs")
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")

for _d in [UPLOAD_DIR, DATASET_DIR, JOBS_DIR, WEIGHTS_DIR]:
    os.makedirs(_d, exist_ok=True)

# Wire into sub-modules
online_trainer.JOBS_DIR    = JOBS_DIR
online_trainer.WEIGHTS_DIR = WEIGHTS_DIR


# ── Flask app ─────────────────────────────────────────────────────────────────

app = Flask(__name__, template_folder="templates")
app.secret_key = "yolo-cluster-trainer-2024"
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024   # 500 MB max upload

# Lazy-load ClusterLabeler (loads ResNet-18 weights once on first request)
_labeler: cl_mod.ClusterLabeler | None = None

def get_labeler() -> cl_mod.ClusterLabeler:
    global _labeler
    if _labeler is None:
        logger.info("Loading ResNet-18 backbone …")
        _labeler = cl_mod.ClusterLabeler()
    return _labeler


# ── Helpers ───────────────────────────────────────────────────────────────────

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def _is_image(fname: str) -> bool:
    return os.path.splitext(fname.lower())[1] in ALLOWED_EXTS

def _thumb_b64(img_path: str, size=(160, 120)) -> str:
    img = cv2.imread(img_path)
    if img is None:
        return ""
    img = cv2.resize(img, size)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return base64.b64encode(buf).decode()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


# ── Step 1: Upload images ─────────────────────────────────────────────────────

@app.route("/upload", methods=["POST"])
def upload():
    """
    Accept multiple images OR a single .zip containing images.
    Returns: { session_id, image_count, previews: [b64, …] }
    """
    session_id = str(uuid.uuid4())
    sess_dir   = os.path.join(UPLOAD_DIR, session_id)
    os.makedirs(sess_dir, exist_ok=True)

    saved = []
    for f in request.files.getlist("images"):
        fname = f.filename or ""
        if fname.lower().endswith(".zip"):
            zpath = os.path.join(sess_dir, "upload.zip")
            f.save(zpath)
            with zipfile.ZipFile(zpath) as zf:
                for member in zf.namelist():
                    if _is_image(member):
                        base = os.path.basename(member)
                        if not base:
                            continue
                        out = os.path.join(sess_dir, base)
                        with open(out, "wb") as out_f:
                            out_f.write(zf.read(member))
                        saved.append(out)
            os.remove(zpath)
        elif _is_image(fname):
            out = os.path.join(sess_dir, os.path.basename(fname))
            f.save(out)
            saved.append(out)

    if not saved:
        return jsonify({"error": "No valid images found in upload."}), 400

    # Persist in session
    session["session_id"]  = session_id
    session["image_paths"] = saved
    session["sess_dir"]    = sess_dir

    previews = [_thumb_b64(p) for p in saved[:8] if _thumb_b64(p)]

    return jsonify({
        "session_id":  session_id,
        "image_count": len(saved),
        "previews":    previews,
    })


# ── Step 2: Cluster preview ───────────────────────────────────────────────────

@app.route("/cluster-preview", methods=["POST"])
def cluster_preview():
    """
    Run the full clustering pipeline.
    Body JSON: { session_id, n_clusters, method }
    Returns cluster thumbnails for the UI review step.
    """
    body       = request.get_json(force=True) or {}
    session_id = body.get("session_id") or session.get("session_id")
    n_clusters = int(body.get("n_clusters", 5))
    method     = body.get("method", "kmeans")   # "kmeans" | "dbscan"

    if not session_id:
        return jsonify({"error": "session_id required"}), 400

    sess_dir = os.path.join(UPLOAD_DIR, session_id)
    images   = sorted(
        os.path.join(sess_dir, f)
        for f in os.listdir(sess_dir)
        if _is_image(f)
    )
    if not images:
        return jsonify({"error": "No images found for this session."}), 400

    dataset_dir = os.path.join(DATASET_DIR, session_id)

    try:
        result = get_labeler().process(
            images, dataset_dir=dataset_dir,
            n_clusters=n_clusters, method=method,
        )
    except Exception as exc:
        logger.exception("Clustering failed")
        return jsonify({"error": str(exc)}), 500

    # Save for training step
    session["dataset_dir"] = dataset_dir
    session["n_clusters"]  = result["n_clusters"]

    return jsonify(result)


# ── Step 3: Start training ────────────────────────────────────────────────────

@app.route("/start-training", methods=["POST"])
def start_training():
    """
    Body JSON:
      { session_id, model_name, class_names: [...],
        epochs, base_model }
    """
    body        = request.get_json(force=True) or {}
    session_id  = body.get("session_id") or session.get("session_id")
    model_name  = (body.get("model_name") or f"model_{session_id[:6]}").strip()
    class_names = body.get("class_names", [])
    epochs      = int(body.get("epochs", 30))
    base_model  = body.get("base_model", "yolov8n.pt")   # yolov8n/s/m.pt

    dataset_dir = (body.get("dataset_dir")
                   or session.get("dataset_dir")
                   or os.path.join(DATASET_DIR, session_id or ""))

    if not os.path.isdir(dataset_dir):
        return jsonify({"error": "Dataset not found — run clustering first."}), 400

    if not class_names:
        # Auto-generate names if user skipped rename
        n = session.get("n_clusters", 3)
        class_names = [f"class_{i}" for i in range(n)]

    # Persist confirmed class names into dataset dir
    get_labeler().save_class_names(dataset_dir, class_names)

    job_id = str(uuid.uuid4())
    online_trainer.create_job(job_id, model_name, len(class_names), class_names)
    online_trainer.start_training(
        job_id, dataset_dir, model_name, class_names,
        base_weights=base_model, epochs=epochs,
    )

    session["job_id"]     = job_id
    session["model_name"] = model_name

    return jsonify({"job_id": job_id, "model_name": model_name})


# ── Step 4: Poll training status ──────────────────────────────────────────────

@app.route("/status/<job_id>")
def get_status(job_id):
    job = online_trainer.get_job(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


# ── Download trained .pt ──────────────────────────────────────────────────────

@app.route("/download/<model_name>")
def download_model(model_name):
    pt = os.path.join(WEIGHTS_DIR, model_name, "best.pt")
    if not os.path.exists(pt):
        return jsonify({"error": "Model not found"}), 404
    return send_file(pt, as_attachment=True,
                     download_name=f"{model_name}_best.pt")


# ── Online learning: add new images → incremental retrain ─────────────────────

@app.route("/add-images", methods=["POST"])
def add_images():
    """
    Add new raw (unlabeled) images to an already-trained model and
    trigger incremental fine-tuning (10 epochs from last best.pt).

    multipart/form-data:
      images[]   — new image files
      job_id     — previous training job
      model_name — name of the model to update
    """
    prev_job_id = request.form.get("job_id", "")
    model_name  = request.form.get("model_name", "")

    prev_job = online_trainer.get_job(prev_job_id)
    if not prev_job:
        return jsonify({"error": "Previous job not found"}), 400

    last_pt = prev_job.get("pt_path", "")
    if not last_pt or not os.path.exists(last_pt):
        return jsonify({"error": "Trained .pt not found"}), 400

    class_names = prev_job.get("class_names", [])
    session_id  = prev_job.get("id", prev_job_id)

    # Save new images
    add_dir = os.path.join(UPLOAD_DIR, f"add_{session_id}")
    os.makedirs(add_dir, exist_ok=True)

    new_images = []
    for f in request.files.getlist("images"):
        fname = f.filename or ""
        if _is_image(fname):
            p = os.path.join(add_dir, os.path.basename(fname))
            f.save(p)
            new_images.append(p)

    if not new_images:
        return jsonify({"error": "No valid images provided"}), 400

    # Re-cluster new images with the same K and append labels
    dataset_dir = os.path.join(DATASET_DIR, session_id)
    try:
        get_labeler().process(
            new_images, dataset_dir=dataset_dir,
            n_clusters=len(class_names), method="kmeans",
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    # Launch incremental training
    new_job_id = str(uuid.uuid4())
    online_trainer.create_job(new_job_id, model_name,
                              len(class_names), class_names)
    online_trainer.start_incremental(
        new_job_id, dataset_dir, model_name, class_names, last_pt,
    )

    return jsonify({"job_id": new_job_id, "new_images": len(new_images)})


# ── List finished models ──────────────────────────────────────────────────────

@app.route("/list-models")
def list_models():
    return jsonify(online_trainer.list_trained_models())


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("🚀  Auto-Trainer starting on http://0.0.0.0:9000")
    app.run(host="0.0.0.0", port=9000, debug=False, threaded=True)
