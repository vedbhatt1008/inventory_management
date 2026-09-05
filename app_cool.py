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

# -------------------------------------------------
# Per-model settings: (conf_threshold, imgsz_for_images, imgsz_for_video)
MODEL_SETTINGS = {
    'emptyspace':     {'conf': 0.20, 'imgsz': 1280, 'imgsz_video': 640},
    'cocacola':       {'conf': 0.50, 'imgsz': 1280, 'imgsz_video': 640},
    'chocolet':       {'conf': 0.25, 'imgsz': 1280, 'imgsz_video': 640},
    'washing_powder': {'conf': 0.45, 'imgsz': 1280, 'imgsz_video': 640},
    'lays':           {'conf': 0.25, 'imgsz': 1280, 'imgsz_video': 640},
    'tea':            {'conf': 0.25, 'imgsz': 1280, 'imgsz_video': 640},
    'noodles':        {'conf': 0.25, 'imgsz': 1280, 'imgsz_video': 640},
}


class Detection:
    def __init__(self, model_path, conf=0.25, imgsz=1280, imgsz_video=640):
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.imgsz_video = imgsz_video

    def _preprocess(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        kernel = np.array([[0, -0.5, 0],
                           [-0.5, 3, -0.5],
                           [0, -0.5, 0]])
        return cv2.filter2D(enhanced, -1, kernel)

    def predict(self, img, classes=[], conf=None, imgsz=None, video_mode=False):
        conf  = conf  or self.conf
        imgsz = imgsz or (self.imgsz_video if video_mode else self.imgsz)
        kwargs = dict(conf=conf, imgsz=imgsz, iou=0.4, augment=not video_mode)
        if classes:
            kwargs['classes'] = classes
        return self.model.predict(img, **kwargs)


# Base path for all weights
WEIGHTS_BASE  = r"/Users/vedbhatt/Desktop/inventory_api/Weights_objects"


# Load all models at startup
MODEL_FILES = {
    'emptyspace':     WEIGHTS_BASE + '/draft1_weights/bestemptyspace.pt',
    'cocacola':       WEIGHTS_BASE + '/cocacola/best (1).pt',
    'chocolet':       WEIGHTS_BASE + '/chocolet/best.pt',
    'washing_powder': WEIGHTS_BASE + '/draft1_weights/best_washing_powder.pt',
    'lays':           WEIGHTS_BASE + '/lays/train_lays/weights/best.pt',
    'tea':            WEIGHTS_BASE + '/tea/train_tea/weights/best.pt',
    'noodles':        WEIGHTS_BASE + '/noodles/train_noodles/weights/best.pt',
}

MODELS = {
    key: Detection(
        MODEL_FILES[key],
        **MODEL_SETTINGS[key],
    )
    for key in MODEL_SETTINGS
}

CLASS_RENAME_MAP = {
    '100- O-O-S': 'empty_space',
}


def detect_all_models(image, video_mode=False):
    combined_counts = {}
    img = image.copy()

    for model_name, detector in MODELS.items():
        preprocessed = detector._preprocess(img) if not video_mode else img
        results = detector.predict(preprocessed, classes=[], video_mode=video_mode)

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                class_name = CLASS_RENAME_MAP.get(class_name, class_name)
                combined_counts[class_name] = combined_counts.get(class_name, 0) + 1

                label = f"{class_name} {confidence:.2f}"
                color = (255, 255, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
                cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
                cv2.putText(img, label, (x1 + 3, y1 - 5), font, font_scale, (0, 0, 0), 1, cv2.LINE_AA)

    return img, combined_counts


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
    # Explicitly delete the session cookie from the browser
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
        if file:
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            img = Image.open(file_path).convert("RGB")
            img = np.array(img)
            img, counts = detect_all_models(img)
            img = cv2.resize(img, (640, 640))
            output = Image.fromarray(img)

            buf = io.BytesIO()
            output.save(buf, format="PNG")
            buf.seek(0)

            try:
                os.remove(file_path)
            except FileNotFoundError:
                pass

            img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            return jsonify({
                'image': img_b64,
                'counts': counts,
                'total': sum(counts.values())
            })

    return render_template('index.html')


@app.route('/video')
@login_required
def index_video():
    return render_template('video.html')


@app.route('/stat')
@login_required
def index_stat():
    return render_template('stat.html')


def gen_frames():
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frame, _ = detect_all_models(frame, video_mode=True)
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    cap.release()


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8000, debug=True)