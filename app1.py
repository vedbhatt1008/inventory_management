from flask import Flask, request, render_template, send_file, Response, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
import io
import base64
import numpy as np
from PIL import Image
import cv2
import os

from ultralytics import YOLO

app = Flask(__name__, template_folder='template')
app.config['UPLOAD_FOLDER'] = '/Users/vedbhatt/Desktop/inventory_api/upload'

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------÷
# Per-model settings: (conf_threshold, imgsz_for_images, imgsz_for_video)
MODEL_SETTINGS = {
    'emptyspace': {'conf': 0.30, 'imgsz': 1280, 'imgsz_video': 640},
    'cocacola':   {'conf': 0.25, 'imgsz': 1280, 'imgsz_video': 640},
    'chocolet':   {'conf': 0.25, 'imgsz': 1280, 'imgsz_video': 640},
    # 'fruits':     {'conf': 0.25, 'imgsz': 1280, 'imgsz_video': 640},
}


class Detection:
    def __init__(self, model_path, conf=0.25, imgsz=1280, imgsz_video=640):
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz            # used for still images (higher = more accurate)
        self.imgsz_video = imgsz_video  # used for live video (faster)

    # ------------------------------------------------------------------
    # Preprocessing: contrast enhancement + sharpening
    # ------------------------------------------------------------------
    def _preprocess(self, img):
        """Apply CLAHE contrast enhancement and mild sharpening."""
        # Convert to LAB and enhance the L (luminance) channel
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # Sharpen with a mild kernel
        kernel = np.array([[0, -0.5, 0],
                           [-0.5, 3, -0.5],
                           [0, -0.5, 0]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        return sharpened

    # ------------------------------------------------------------------
    # Core prediction
    # ------------------------------------------------------------------
    def predict(self, img, classes=[], conf=None, imgsz=None, video_mode=False):
        conf   = conf   or self.conf
        imgsz  = imgsz  or (self.imgsz_video if video_mode else self.imgsz)
        kwargs = dict(
            conf=conf,
            imgsz=imgsz,
            iou=0.4,          # tighter NMS — fewer duplicate boxes
            augment=not video_mode,  # TTA on images; skip for speed on video
        )
        if classes:
            kwargs['classes'] = classes
        return self.model.predict(img, **kwargs)

    # ------------------------------------------------------------------
    # Predict + draw bounding boxes
    # ------------------------------------------------------------------
    def predict_and_detect(self, img, classes=[], conf=None, video_mode=False):
        preprocessed = self._preprocess(img) if not video_mode else img
        results = self.predict(preprocessed, classes, conf=conf, video_mode=video_mode)
        # overlay = img.copy()

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = (int(box.xyxy[0][0]), int(box.xyxy[0][1]),
                                   int(box.xyxy[0][2]), int(box.xyxy[0][3]))
                confidence = float(box.conf[0])
                label = f"{result.names[int(box.cls[0])]}  {confidence:.0%}"

                for result in results:
                    for box in result.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])

                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        class_name = result.names[class_id]

                        label = f"{class_name} {confidence:.2f}"

                        # Cyan bounding box like in the image
                        color = (255, 255, 0)   # cyan
                        thickness = 2

                        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

                        # Label text
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        font_scale = 0.6

                        (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)

                        # Label background
                        cv2.rectangle(img,
                                    (x1, y1 - th - 10),
                                    (x1 + tw + 6, y1),
                                    color,
                                    -1)

                        # Label text
                        cv2.putText(img,
                                    label,
                                    (x1 + 3, y1 - 5),
                                    font,
                                    font_scale,
                                    (0, 0, 0),
                                    1,
                                    cv2.LINE_AA)

                # # Semi-transparent filled blue box
                # cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), -1)

                # # Label background bar
                # font = cv2.FONT_HERSHEY_SIMPLEX
                # font_scale = 0.20
                # thickness = 2
                # (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
                # cv2.rectangle(img, (x1, y1 - th - baseline - 6), (x1 + tw + 6, y1), (0, 0, 255), -1)

                # # White label text
                # cv2.putText(img, label, (x1 + 3, y1 - baseline - 2),
                #             font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

        # Blend overlay (box fill) with transparency
        # cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
        return img, results

    def detect_from_image(self, image, video_mode=False):
        result_img, results = self.predict_and_detect(image, classes=[], video_mode=video_mode)

        # Count detections per class
        counts = {}
        for result in results:
            for box in result.boxes:
                class_name = result.names[int(box.cls[0])]
                counts[class_name] = counts.get(class_name, 0) + 1

        return result_img, counts


# Load both models at startup with per-model settings
MODEL_FILES = {
    'emptyspace': 'bestemptyspace.pt',
    'cocacola':   'best_cocacola.pt',
    'chocolet':   'chocolet.pt',
    # 'fruits':     'best_fruits_and_chips.pt',
}

MODELS = {
    key: Detection(
        r"/Users/vedbhatt/Desktop/inventory_api/Weights_objects/draft1_weights/" + MODEL_FILES[key],
        **MODEL_SETTINGS[key],
    )
    for key in MODEL_SETTINGS
}
# ---------------------------------------------------------------------------------------------------------------------------------------------------

def get_detector(model_key='emptyspace'):
    """Return the requested model, falling back to emptyspace if unknown."""
    return MODELS.get(model_key, MODELS['emptyspace'])


@app.route('/')
def home():
    return redirect(url_for('index'))


@app.route('/object-detection/', methods=['GET', 'POST'])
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

            # Choose model via form field or query param (default: emptyspace)
            model_key = request.form.get('model', request.args.get('model', 'emptyspace'))
            detector = get_detector(model_key)

            img = Image.open(file_path).convert("RGB")
            img = np.array(img)
            # Run detection and get counts
            img, counts = detector.detect_from_image(img)
            img = cv2.resize(img, (640, 640))
            output = Image.fromarray(img)

            buf = io.BytesIO()
            output.save(buf, format="PNG")
            buf.seek(0)

            os.remove(file_path)

            # Return JSON with base64 image + detection counts
            img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            return jsonify({
                'image': img_b64,
                'counts': counts,
                'total': sum(counts.values())
            })

    return render_template('index.html')


@app.route('/video')
def index_video():
    return render_template('video.html')

@app.route('/stat')
def index_stat():
    return render_template('stat.html')


def gen_frames(model_key='emptyspace'):
    detector = get_detector(model_key)
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frame, _ = detector.detect_from_image(frame, video_mode=True)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    cap.release()


@app.route('/video_feed')
def video_feed():
    # Choose model via query param: ?model=cocacola or ?model=emptyspace (default)
    model_key = request.args.get('model', 'emptyspace')
    return Response(gen_frames(model_key), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # run in debug mode to see server output and enable auto reload
    app.run(host="0.0.0.0", port=8000, debug=True)
    #http://localhost:8000/video for video source
    #http://localhost:8000 for image source~