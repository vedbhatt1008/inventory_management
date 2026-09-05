from flask import Flask, request, render_template, send_file, Response, redirect, url_for
from werkzeug.utils import secure_filename
import io
import numpy as np
from PIL import Image
import cv2
import os

from ultralytics import YOLO

app = Flask(__name__, template_folder='template')
app.config['UPLOAD_FOLDER'] = '/Users/vedbhatt/Desktop/inventory_api/upload'


class Detection:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def predict(self, img, classes=[], conf=0.4):
        if classes:
            results = self.model.predict(img, classes=classes, conf=conf, imgsz=640)
        else:
            results = self.model.predict(img, conf=conf, imgsz=640)

        return results

    def predict_and_detect(self, img, classes=[], conf=0.25):
        results = self.predict(img, classes, conf=conf)
        overlay = img.copy()

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = int(box.xyxy[0][0]), int(box.xyxy[0][1]), \
                                  int(box.xyxy[0][2]), int(box.xyxy[0][3])
                confidence = float(box.conf[0])
                label = f"{result.names[int(box.cls[0])]}  {confidence:.0%}"

                # Semi-transparent filled blue box
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), -1)

                # Label background bar
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.55
                thickness = 2
                (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
                cv2.rectangle(img, (x1, y1 - th - baseline - 6), (x1 + tw + 6, y1), (255, 0, 0), -1)

                # White label text
                cv2.putText(img, label, (x1 + 3, y1 - baseline - 2),
                            font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

        # Blend overlay (box fill) with transparency
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
        return img, results

    def detect_from_image(self, image):
        result_img, _ = self.predict_and_detect(image, classes=[], conf=0.25)
        return result_img


# Load both models at startup
MODELS = {
    'emptyspace': Detection(r"/Users/vedbhatt/Desktop/inventory_api/bestemptyspace.pt"),
    'cocacola':   Detection(r"/Users/vedbhatt/Desktop/inventory_api/best_cocacola.pt"),
}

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
            # Keep original size for detection, then resize for output
            img = detector.detect_from_image(img)
            img = cv2.resize(img, (640, 640))
            output = Image.fromarray(img)

            buf = io.BytesIO()
            output.save(buf, format="PNG")
            buf.seek(0)

            os.remove(file_path)
            return send_file(buf, mimetype='image/png')

    return render_template('index.html')


@app.route('/video')
def index_video():
    return render_template('video.html')

# @app.route('/stat')
# def index_video():
#     return render_template('stat.html')


def gen_frames(model_key='emptyspace'):
    detector = get_detector(model_key)
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frame = detector.detect_from_image(frame)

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