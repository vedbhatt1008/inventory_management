from flask import Flask, request, render_template, Response, jsonify, session, redirect, url_for
from werkzeug.utils import secure_filename
from functools import wraps
import io
import base64
import numpy as np
from PIL import Image
import cv2
import os

from ultralytics import YOLO

app = Flask(__name__, template_folder='template')
app.config['UPLOAD_FOLDER'] = '/Users/vedbhatt/Desktop/inventory_api/upload'
app.secret_key = 'prototype-secret-key'

# ── Hardcoded credentials (prototype only) ──
VALID_USERNAME = 'vedbhatt'
VALID_PASSWORD = 'ved_1008'

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get('logged_in'):
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# ─────────────────────────────────────────────────────────────────────────────
# Per-model inference settings
# skip_preprocess = True  → send raw image (for color-sensitive models)
# skip_preprocess = False → apply smart adaptive preprocessing
# ─────────────────────────────────────────────────────────────────────────────
MODEL_SETTINGS = {
    'emptyspace': {
        'conf': 0.15, 'imgsz': 1280, 'imgsz_video': 640,
        'iou': 0.35, 'max_det': 300, 'agnostic_nms': True,
        'augment': True, 'multi_scale': False,
        'skip_preprocess': False,
    },
    'cocacola': {
        'conf': 0.35, 'imgsz': 1280, 'imgsz_video': 640,  # lowered from 0.55 — coca-cola class was being filtered out
        'iou': 0.28, 'max_det': 300, 'agnostic_nms': True,
        'augment': True, 'multi_scale': True,
        'skip_preprocess': True,  # color model — don't distort reds
    },
    'chocolet': {
        'conf': 0.18, 'imgsz': 1280, 'imgsz_video': 640,
        'iou': 0.32, 'max_det': 300, 'agnostic_nms': True,
        'augment': True, 'multi_scale': True,
        'skip_preprocess': True,  # wrapper colors matter
    },
    'washing_powder': {
        'conf': 0.22, 'imgsz': 1280, 'imgsz_video': 640,
        'iou': 0.35, 'max_det': 200, 'agnostic_nms': True,
        'augment': True, 'multi_scale': False,
        'skip_preprocess': False,
    },
    'lays': {
        'conf': 0.28, 'imgsz': 1280, 'imgsz_video': 640,
        'iou': 0.38, 'max_det': 300, 'agnostic_nms': True,
        'augment': True, 'multi_scale': True,
        'skip_preprocess': True,  # bag colors are key features
    },
    'tea': {
        'conf': 0.18, 'imgsz': 1280, 'imgsz_video': 640,
        'iou': 0.32, 'max_det': 200, 'agnostic_nms': True,
        'augment': True, 'multi_scale': False,
        'skip_preprocess': False,
    },
    'noodles': {
        'conf': 0.18, 'imgsz': 1280, 'imgsz_video': 640,
        'iou': 0.32, 'max_det': 200, 'agnostic_nms': True,
        'augment': True, 'multi_scale': False,
        'skip_preprocess': False,
    },
}

# ── Distinct BGR color per model for box visualization ────────────────────────
MODEL_COLORS = {
    'cocacola':       (  0, 140, 255),  # Orange
    'chocolet':       (  0, 215, 255),  # Gold
    'lays':           (  0, 200,   0),  # Green
    'tea':            (255, 144,  30),  # Blue
    'noodles':        (147,  20, 255),  # Purple
    'washing_powder': ( 50, 255,  50),  # Lime
    'emptyspace':     (  0,   0, 220),  # Red
}
DEFAULT_COLOR = (200, 200, 200)

# ── Sector definitions ────────────────────────────────────────────────────────
SECTORS = {
    'soft_drink': {
        'label':  'Soft Drink',
        'models': ['cocacola', 'emptyspace'],
    },
    'packed_food': {
        'label':  'Packed Food',
        'models': ['lays', 'noodles', 'chocolet', 'emptyspace'],
    },
    'washing': {
        'label':  'Washing',
        'models': ['washing_powder', 'emptyspace'],
    },
    'all': {
        'label':  'All Sectors',
        'models': [],  # empty → every loaded model
    },
}

CLASS_RENAME_MAP = {
    '100- O-O-S': 'empty_space',
}


# ═════════════════════════════════════════════════════════════════════════════
# Preprocessing
# ═════════════════════════════════════════════════════════════════════════════

def smart_preprocess(img):
    """
    Adaptive preprocessing based on actual image characteristics.
    Measures brightness and sharpness, then applies targeted enhancement.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))
    std_contrast    = float(np.std(gray))

    # ── CLAHE strength based on brightness ────────────────────────────────
    if mean_brightness < 70:
        clip_limit = 3.5    # very dark image → aggressive contrast boost
    elif mean_brightness < 120:
        clip_limit = 2.0    # moderately dark
    elif mean_brightness < 170:
        clip_limit = 1.2    # normal
    else:
        clip_limit = 0.6    # already bright → gentle touch

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l     = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    # ── Sharpening based on contrast (low std → blurry) ──────────────────
    if std_contrast < 35:
        sigma, strength = 1.0, 1.6   # blurry → stronger sharpen
    elif std_contrast < 60:
        sigma, strength = 1.0, 1.3
    else:
        sigma, strength = 1.0, 1.1   # already sharp → barely touch

    blur  = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=sigma)
    sharp = cv2.addWeighted(enhanced, strength, blur, -(strength - 1), 0)

    return sharp


# ═════════════════════════════════════════════════════════════════════════════
# IoU / NMS utilities
# ═════════════════════════════════════════════════════════════════════════════

def compute_iou(b1, b2):
    """Compute Intersection-over-Union for two [x1,y1,x2,y2] boxes."""
    xi1 = max(b1[0], b2[0]);  yi1 = max(b1[1], b2[1])
    xi2 = min(b1[2], b2[2]);  yi2 = min(b1[3], b2[3])
    inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / (union + 1e-9)


def cross_model_nms(detections, iou_thresh=0.45):
    """
    Apply NMS across detections from ALL models combined.
    Groups by class_name so a 'coca-cola' box never suppresses an
    'empty_space' box even if they overlap.

    detections: list of dicts with keys:
        x1, y1, x2, y2, conf, class_name, model_name
    Returns: filtered list.
    """
    if not detections:
        return []

    by_class = {}
    for d in detections:
        by_class.setdefault(d['class_name'], []).append(d)

    kept = []
    for dets in by_class.values():
        dets = sorted(dets, key=lambda x: x['conf'], reverse=True)
        while dets:
            best = dets.pop(0)
            kept.append(best)
            dets = [
                d for d in dets
                if compute_iou(
                    [best['x1'], best['y1'], best['x2'], best['y2']],
                    [d['x1'],    d['y1'],    d['x2'],    d['y2']],
                ) < iou_thresh
            ]
    return kept


# ═════════════════════════════════════════════════════════════════════════════
# Detection class
# ═════════════════════════════════════════════════════════════════════════════

class Detection:
    def __init__(self, model_path, conf=0.25, imgsz=1280, imgsz_video=640,
                 iou=0.35, max_det=300, agnostic_nms=True,
                 augment=True, multi_scale=False, skip_preprocess=False):
        self.model           = YOLO(model_path)
        self.conf            = conf
        self.imgsz           = imgsz
        self.imgsz_video     = imgsz_video
        self.iou             = iou
        self.max_det         = max_det
        self.agnostic_nms    = agnostic_nms
        self.augment         = augment
        self.multi_scale     = multi_scale
        self.skip_preprocess = skip_preprocess

    def _build_kwargs(self, conf, imgsz, video_mode):
        return dict(
            conf         = conf,
            imgsz        = imgsz,
            iou          = self.iou,
            max_det      = self.max_det,
            agnostic_nms = self.agnostic_nms,
            augment      = (self.augment and not video_mode),
            verbose      = False,
        )

    def _run_inference(self, img, conf, imgsz, video_mode):
        """Run YOLO on one image/tile and return raw box dicts."""
        kwargs  = self._build_kwargs(conf, imgsz, video_mode)
        results = self.model.predict(img, **kwargs)
        boxes   = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                boxes.append({
                    'x1':        x1,
                    'y1':        y1,
                    'x2':        x2,
                    'y2':        y2,
                    'conf':      float(box.conf[0]),
                    'cls':       int(box.cls[0]),
                    'class_name': result.names[int(box.cls[0])],
                })
        return boxes

    def predict_with_tiles(self, img, model_name='unknown', video_mode=False):
        """
        FIX 2 — Tiled inference for large images.

        If the image is significantly larger than the model's input size,
        it is sliced into overlapping tiles. Detections from each tile are
        mapped back to original image coordinates and collected.
        Cross-tile NMS is applied afterwards by cross_model_nms().
        """
        h, w    = img.shape[:2]
        conf    = self.conf
        imgsz   = self.imgsz_video if video_mode else self.imgsz
        overlap = 0.25
        stride  = int(imgsz * (1 - overlap))

        all_boxes = []

        # Only tile when image is distinctly larger than model input
        if max(h, w) <= imgsz * 1.5:
            # ── Standard single-pass inference ────────────────────────────
            boxes = self._run_inference(img, conf, imgsz, video_mode)
            all_boxes.extend(boxes)

            # Optional multi-scale second pass
            if self.multi_scale and not video_mode:
                small_sz = max(320, int(imgsz * 0.75))
                boxes2   = self._run_inference(img, conf * 0.9, small_sz, video_mode)
                all_boxes.extend(boxes2)
        else:
            # ── Tiled inference ────────────────────────────────────────────
            ys = list(range(0, h, stride)) if h > imgsz else [0]
            xs = list(range(0, w, stride)) if w > imgsz else [0]

            for y0 in ys:
                for x0 in xs:
                    # Clamp tile so it doesn't go out of bounds
                    x1_t = max(0, min(x0, w - imgsz)) if w >= imgsz else 0
                    y1_t = max(0, min(y0, h - imgsz)) if h >= imgsz else 0
                    x2_t = min(x1_t + imgsz, w)
                    y2_t = min(y1_t + imgsz, h)

                    tile  = img[y1_t:y2_t, x1_t:x2_t]
                    boxes = self._run_inference(tile, conf, imgsz, video_mode)

                    # Offset boxes back to original image coordinates
                    for b in boxes:
                        b['x1'] += x1_t;  b['x2'] += x1_t
                        b['y1'] += y1_t;  b['y2'] += y1_t

                    all_boxes.extend(boxes)

        # Tag every box with the model that found it
        for b in all_boxes:
            b['model_name']  = model_name
            b['class_name']  = CLASS_RENAME_MAP.get(b['class_name'], b['class_name'])

        return all_boxes


# ═════════════════════════════════════════════════════════════════════════════
# Model loading
# ═════════════════════════════════════════════════════════════════════════════

WEIGHTS_BASE = r"/Users/vedbhatt/Desktop/inventory_api/Weights_objects"
DRAFT_BASE   = WEIGHTS_BASE + "/draft1_weights"

MODEL_FILES = {
    'emptyspace':     DRAFT_BASE   + '/bestemptyspace.pt',
    # 'cocacola':       DRAFT_BASE   + '/best_cocacola.pt',
    'cocacola':       WEIGHTS_BASE + '/cocacola/best (1).pt',
    'chocolet':       WEIGHTS_BASE + '/chocolet/best.pt',
    'washing_powder': DRAFT_BASE   + '/best_washing_powder.pt',
    'lays':           WEIGHTS_BASE + '/lays/train_lays/weights/best.pt',
    'tea':            WEIGHTS_BASE + '/tea/train_tea/weights/best.pt',
    'noodles':        WEIGHTS_BASE + '/noodles/train_noodles/weights/best.pt',
}

MODELS = {
    key: Detection(MODEL_FILES[key], **MODEL_SETTINGS[key])
    for key in MODEL_SETTINGS
}


# ═════════════════════════════════════════════════════════════════════════════
# Drawing + Output helpers
# ═════════════════════════════════════════════════════════════════════════════

def draw_detections(img, detections):
    """
    FIX 5 — Color-coded boxes per model.
    Draws bounding boxes with model-specific colors and clean labels.
    """
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness  = 2

    for d in detections:
        x1, y1 = int(d['x1']), int(d['y1'])
        x2, y2 = int(d['x2']), int(d['y2'])
        color   = MODEL_COLORS.get(d['model_name'], DEFAULT_COLOR)
        label   = f"{d['class_name']} {d['conf']:.2f}"

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 4),
                    font, font_scale, (0, 0, 0), 1, cv2.LINE_AA)

    return img


def letterbox_resize(img, max_side=900):
    """
    FIX 4 — Aspect-ratio safe resize.
    Scales the image so the longest side = max_side, then
    pads to a square with neutral gray. No distortion.
    """
    h, w    = img.shape[:2]
    scale   = max_side / max(h, w)
    new_w   = int(w * scale)
    new_h   = int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas  = np.full((max_side, max_side, 3), 50, dtype=np.uint8)
    top     = (max_side - new_h) // 2
    left    = (max_side - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


# ═════════════════════════════════════════════════════════════════════════════
# Core detection pipeline
# ═════════════════════════════════════════════════════════════════════════════

def get_models_for_sector(sector: str) -> dict:
    sector = sector.lower().strip()
    if sector not in SECTORS or sector == 'all':
        return MODELS
    names = list(SECTORS[sector]['models'])
    if 'emptyspace' not in names:
        names.append('emptyspace')
    return {k: MODELS[k] for k in names if k in MODELS}


def detect_all_models(image, video_mode=False, sector: str = 'all'):
    """
    Full improved detection pipeline:
      1. Smart adaptive preprocessing per model type
      2. Tiled inference for large/wide images
      3. Cross-model NMS to eliminate duplicate boxes
      4. Color-coded drawing
    """
    active_models = get_models_for_sector(sector)
    all_detections = []

    for model_name, detector in active_models.items():
        # FIX 1 — Smart adaptive preprocessing
        if video_mode or detector.skip_preprocess:
            input_img = image
        else:
            input_img = smart_preprocess(image)

        # FIX 2 — Tiled inference
        boxes = detector.predict_with_tiles(input_img,
                                            model_name=model_name,
                                            video_mode=video_mode)
        all_detections.extend(boxes)

    # FIX 3 — Cross-model NMS
    filtered = cross_model_nms(all_detections, iou_thresh=0.45)

    # FIX 5 — Color-coded drawing
    annotated = draw_detections(image.copy(), filtered)

    # Count by class name
    counts = {}
    for d in filtered:
        counts[d['class_name']] = counts.get(d['class_name'], 0) + 1

    return annotated, counts


# ═════════════════════════════════════════════════════════════════════════════
# Flask routes  (unchanged)
# ═════════════════════════════════════════════════════════════════════════════

@app.route('/')
def home():
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if session.get('logged_in'):
        return redirect(url_for('index'))
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        if username == VALID_USERNAME and password == VALID_PASSWORD:
            session['logged_in'] = True
            return redirect(url_for('index'))
        else:
            error = 'Invalid username or password.'
    return render_template('login.html', error=error)


@app.route('/logout')
def logout():
    session.clear()
    response = redirect(url_for('login'))
    response.delete_cookie('session', path='/', samesite='Lax')
    return response


@app.route('/object-detection/', methods=['GET', 'POST'])
@login_required
def index():
    if request.method == 'POST':
        if 'image' not in request.files:
            return 'No file part'
        file = request.files['image']
        if file.filename == '':
            return 'No selected file'

        sector = request.form.get('sector') or request.args.get('sector', 'all')

        if file:
            filename  = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            # Load image preserving original resolution
            img = Image.open(file_path).convert('RGB')
            img = np.array(img)

            img, counts = detect_all_models(img, sector=sector)

            # FIX 4 — letterbox resize instead of squash
            img    = letterbox_resize(img, max_side=900)
            output = Image.fromarray(img)

            buf = io.BytesIO()
            output.save(buf, format='PNG')
            buf.seek(0)

            try:
                os.remove(file_path)
            except FileNotFoundError:
                pass

            img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            return jsonify({
                'image':  img_b64,
                'counts': counts,
                'total':  sum(counts.values()),
                'sector': sector,
            })

    return render_template('index.html')


@app.route('/sectors', methods=['GET'])
@login_required
def list_sectors():
    return jsonify({
        k: {
            'label':  v['label'],
            'models': v['models'] if v['models'] else list(MODELS.keys()),
        }
        for k, v in SECTORS.items()
    })


@app.route('/video')
@login_required
def index_video():
    return render_template('video.html')


@app.route('/stat')
@login_required
def index_stat():
    return render_template('stat.html')


def gen_frames(sector: str = 'all'):
    """
    Optimized video feed generator.

    Fixes for webcam lag:
    1. Frame-skip — runs full detection only every DETECT_EVERY frames.
       In between, re-draws the cached bounding boxes on a fresh frame.
    2. Camera buffer flush — reads extra frames to skip stale buffered ones.
    3. Lower video resolution (already set via imgsz_video=640 per model,
       plus multi_scale / augment are disabled in video_mode).
    """
    DETECT_EVERY = 3     # run detection on every Nth frame
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # minimal camera buffer

    frame_count  = 0
    cached_boxes = []    # last set of filtered detections

    while cap.isOpened():
        # Flush camera buffer — read an extra frame to get the latest one
        cap.grab()
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if frame_count % DETECT_EVERY == 0:
            # ── Full detection pass ──────────────────────────────────────
            _, cached_boxes = detect_all_models_video(frame, sector=sector)

        # ── Re-draw cached detections on the current (fresh) frame ─────
        annotated = draw_detections(frame.copy(), cached_boxes)

        ret, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ret:
            frame_count += 1
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        frame_count += 1

    cap.release()


def detect_all_models_video(frame, sector: str = 'all'):
    """
    Lightweight detection path for live video.
    - No tiling (webcam frames are small)
    - No preprocessing (speed over quality)
    - Cross-model NMS still applied to avoid double-counting
    """
    active_models = get_models_for_sector(sector)
    all_detections = []

    for model_name, detector in active_models.items():
        # Direct single-pass inference at video resolution
        kwargs = dict(
            conf         = detector.conf,
            imgsz        = detector.imgsz_video,
            iou          = detector.iou,
            max_det      = detector.max_det,
            agnostic_nms = detector.agnostic_nms,
            augment      = False,
            verbose      = False,
        )
        results = detector.model.predict(frame, **kwargs)

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                cname = result.names[int(box.cls[0])]
                cname = CLASS_RENAME_MAP.get(cname, cname)
                all_detections.append({
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'conf':       float(box.conf[0]),
                    'cls':        int(box.cls[0]),
                    'class_name': cname,
                    'model_name': model_name,
                })

    filtered = cross_model_nms(all_detections, iou_thresh=0.45)

    counts = {}
    for d in filtered:
        counts[d['class_name']] = counts.get(d['class_name'], 0) + 1

    return counts, filtered


@app.route('/video_feed')
def video_feed():
    sector = request.args.get('sector', 'all')
    return Response(gen_frames(sector=sector),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)