"""
Soft-drink sector detection with:
  - Multi-scale inference (catch cans at different sizes)
  - Lower confidence threshold for better recall
  - Cross-detection NMS to remove duplicate boxes
  - HSV color filter to reject Pepsi blue false positives
"""
import sys, cv2, numpy as np
from ultralytics import YOLO

# ── Model paths ────────────────────────────────────────────────────────────────
DRAFT_BASE  = "/Users/vedbhatt/Desktop/inventory_api/Weights_objects/draft1_weights"
COCACOLA_PT = "/Users/vedbhatt/Desktop/inventory_api/Weights_objects/cocacola/best (1).pt"
EMPTY_PT    = f"{DRAFT_BASE}/bestemptyspace.pt"

CLASS_RENAME = {'100- O-O-S': 'empty_space'}

MODEL_COLORS = {
    'coca-cola':  (0, 140, 255),   # orange
    'diet':       (0, 215, 255),   # gold
    'empty_space':(0, 0, 220),     # red
}


# ── HSV Color filter — reject blue (Pepsi) boxes ───────────────────────────────
def is_red_or_orange_dominant(img_bgr, x1, y1, x2, y2,
                               red_thresh=0.12, blue_reject=0.35):
    h_img, w_img = img_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return False

    hsv   = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    total = crop.shape[0] * crop.shape[1]

    red1   = cv2.inRange(hsv, (0,   80, 80), (10,  255, 255))
    red2   = cv2.inRange(hsv, (170, 80, 80), (180, 255, 255))
    orange = cv2.inRange(hsv, (10,  80, 80), (25,  255, 255))
    blue   = cv2.inRange(hsv, (100, 80, 60), (130, 255, 255))

    red_ratio  = (cv2.countNonZero(red1) + cv2.countNonZero(red2) +
                  cv2.countNonZero(orange)) / total
    blue_ratio = cv2.countNonZero(blue) / total

    if blue_ratio >= blue_reject:
        return False
    return red_ratio >= red_thresh


# ── IoU for NMS ───────────────────────────────────────────────────────────────
def iou(b1, b2):
    xi1, yi1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    xi2, yi2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (area1 + area2 - inter + 1e-9)


def nms(dets, iou_thresh=0.45):
    """NMS grouped by class so different classes don't suppress each other."""
    by_class = {}
    for d in dets:
        by_class.setdefault(d['class_name'], []).append(d)
    kept = []
    for dets_c in by_class.values():
        dets_c = sorted(dets_c, key=lambda x: x['conf'], reverse=True)
        while dets_c:
            best = dets_c.pop(0)
            kept.append(best)
            dets_c = [d for d in dets_c
                      if iou([best['x1'], best['y1'], best['x2'], best['y2']],
                             [d['x1'],    d['y1'],    d['x2'],    d['y2']]) < iou_thresh]
    return kept


# ── Load models ────────────────────────────────────────────────────────────────
print("Loading models…")
coca_model  = YOLO(COCACOLA_PT)
empty_model = YOLO(EMPTY_PT)
print("  cocacola classes :", coca_model.names)
print("  emptyspace classes:", empty_model.names)

# ── Image ─────────────────────────────────────────────────────────────────────
img_path = sys.argv[1] if len(sys.argv) > 1 else "/Users/vedbhatt/Desktop/inventory_api/image.png"
# img_path = sys.argv[1] if len(sys.argv) > 1 else "/Users/vedbhatt/Desktop/inventory_api/download_1.jpeg"
img = cv2.imread(img_path)
if img is None:
    print(f"ERROR: cannot read {img_path}")
    sys.exit(1)
print(f"\nImage: {img_path}  shape={img.shape}")

# ── Multi-scale inference ─────────────────────────────────────────────────────
# Run at 3 different sizes: original res mapping, 640, and 320
# Lower conf to 0.20 so weaker-but-real cans are not discarded early
CONF        = 0.20
SCALES      = [1280, 640, 320]
IOU_THRESH  = 0.45

print(f"\nRunning multi-scale inference at scales={SCALES}, conf={CONF}…")
raw_dets = []

for imgsz in SCALES:
    for results, model_name in [
        (coca_model.predict(img, conf=CONF, imgsz=imgsz, augment=True,
                            iou=0.30, max_det=300, verbose=False), "cocacola"),
        (empty_model.predict(img, conf=CONF, imgsz=imgsz, augment=False,
                             iou=0.35, max_det=300, verbose=False), "emptyspace"),
    ]:
        for r in results:
            for box in r.boxes:
                cname    = CLASS_RENAME.get(r.names[int(box.cls[0])],
                                            r.names[int(box.cls[0])])
                conf_val = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                raw_dets.append({
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'conf': conf_val,
                    'class_name': cname,
                    'model_name': model_name,
                })

print(f"  Raw (all scales, pre-filter): {len(raw_dets)} boxes")

# ── Color filter — remove Pepsi blue false positives ──────────────────────────
color_filtered = []
rejected = 0
for d in raw_dets:
    if d['model_name'] == 'cocacola':
        if not is_red_or_orange_dominant(img, d['x1'], d['y1'], d['x2'], d['y2']):
            rejected += 1
            continue
    color_filtered.append(d)
print(f"  After color filter: {len(color_filtered)} boxes  ({rejected} Pepsi rejects)")

# ── NMS across all scales ─────────────────────────────────────────────────────
final_dets = nms(color_filtered, iou_thresh=IOU_THRESH)
print(f"  After NMS: {len(final_dets)} boxes")

counts = {}
for d in final_dets:
    counts[d['class_name']] = counts.get(d['class_name'], 0) + 1
print(f"\n  Final counts: {counts}")

# ── Draw annotated output ─────────────────────────────────────────────────────
annotated = img.copy()
font = cv2.FONT_HERSHEY_SIMPLEX

for d in final_dets:
    x1, y1, x2, y2 = d['x1'], d['y1'], d['x2'], d['y2']
    cname    = d['class_name']
    conf_val = d['conf']
    color    = MODEL_COLORS.get(cname, (200, 200, 200))
    label    = f"{cname} {conf_val:.2f}"
    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, font, 0.45, 1)
    cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
    cv2.putText(annotated, label, (x1 + 2, y1 - 3),
                font, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

out_path = "/Users/vedbhatt/Desktop/inventory_api/detected_output.jpg"
cv2.imwrite(out_path, annotated)
print(f"\nSaved → {out_path}")
