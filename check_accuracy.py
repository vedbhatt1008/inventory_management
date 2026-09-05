"""
check_accuracy.py
=================
Reads accuracy metrics saved INSIDE each .pt file — no dataset needed!

Run:
  python check_accuracy.py
"""

import torch
import os

WEIGHTS_BASE = r"/Users/vedbhatt/Desktop/inventory_api/Weights_objects"
DRAFT_BASE   = WEIGHTS_BASE + "/draft1_weights"

MODEL_FILES = {
    'cocacola':       WEIGHTS_BASE + '/cocacola/best (1).pt',
    'chocolet':       WEIGHTS_BASE + '/chocolet/best.pt',
    'lays':           WEIGHTS_BASE + '/lays/train_lays/weights/best.pt',
    'tea':            WEIGHTS_BASE + '/tea/train_tea/weights/best.pt',
    'noodles':        WEIGHTS_BASE + '/noodles/train_noodles/weights/best.pt',
    'washing_powder': DRAFT_BASE   + '/best_washing_powder.pt',
    'emptyspace':     DRAFT_BASE   + '/bestemptyspace.pt',
}


def safe_float(v):
    try:
        f = float(v)
        if f != f:  # NaN check
            return None
        return round(f, 4)
    except (TypeError, ValueError):
        return None


def extract_metrics(pt_path):
    ckpt = torch.load(pt_path, map_location='cpu', weights_only=False)
    results = {}

    # ── Class names ───────────────────────────────────────────────────────────
    if 'model' in ckpt and hasattr(ckpt['model'], 'names'):
        names = ckpt['model'].names
        results['classes'] = list(names.values()) if isinstance(names, dict) else list(names)

    # ── Epoch ──────────────────────────────────────────────────────────────────
    if 'epoch' in ckpt and ckpt['epoch'] is not None and ckpt['epoch'] >= 0:
        results['trained_epochs'] = ckpt['epoch']

    # ── train_metrics  (dict like {'metrics/mAP50(B)': 0.87, ...}) ───────────
    for key in ('train_metrics', 'metrics'):
        src = ckpt.get(key)
        if isinstance(src, dict):
            for k, v in src.items():
                fv = safe_float(v)
                if fv is not None:
                    results[k] = fv

    # ── train_results  (may be a CSV string in older ultralytics) ────────────
    src = ckpt.get('train_results')
    if isinstance(src, dict):
        for k, v in src.items():
            fv = safe_float(v)
            if fv is not None and k not in results:
                results[k] = fv
    elif isinstance(src, str) and src.strip():
        # CSV string: "epoch,train/box_loss,...\n0,..."
        lines = [l.strip() for l in src.strip().splitlines() if l.strip()]
        if len(lines) >= 2:
            headers = [h.strip() for h in lines[0].split(',')]
            # Use the LAST row (best epoch)
            vals    = [v.strip() for v in lines[-1].split(',')]
            for h, v in zip(headers, vals):
                fv = safe_float(v)
                if fv is not None:
                    results[h] = fv

    # ── best_fitness ─────────────────────────────────────────────────────────
    if 'best_fitness' in ckpt:
        fv = safe_float(ckpt['best_fitness'])
        if fv is not None:
            results['best_fitness'] = fv

    return results


def pick(m, *keys):
    """Return the first key found in m that has a non-None value."""
    for k in keys:
        v = m.get(k)
        if v is not None:
            return v
    return None


def rating(val):
    if val is None: return ''
    if val >= 0.80: return '🟢 Good'
    if val >= 0.50: return '🟡 OK — needs more training data'
    return '🔴 Low — retrain with more images'


print("\n" + "="*65)
print("  YOLO MODEL ACCURACY  (from .pt checkpoint — no dataset needed)")
print("="*65)

all_results = []

for name, path in MODEL_FILES.items():
    print(f"\n📦 {name.upper()}")

    if not os.path.exists(path):
        print("   ❌ File not found")
        continue

    try:
        m = extract_metrics(path)

        classes = m.get('classes', [])
        epochs  = m.get('trained_epochs', '?')

        if classes:
            print(f"   Classes      : {', '.join(str(c) for c in classes)}")
        print(f"   Trained for  : {epochs} epochs")

        # ── Try all known key variations ──────────────────────────────────────
        map50     = pick(m, 'metrics/mAP50(B)',    'val/map50',    'mAP_0.5',      'mAP50')
        map5095   = pick(m, 'metrics/mAP50-95(B)', 'val/map5095',  'mAP_0.5:0.95', 'mAP50-95')
        precision = pick(m, 'metrics/precision(B)','val/precision','precision',     'Precision')
        recall    = pick(m, 'metrics/recall(B)',   'val/recall',   'recall',        'Recall')
        fitness   = m.get('best_fitness')

        if map50 is not None:
            print(f"   mAP@50       : {map50:.3f}  ({map50*100:.1f}%)  ← main accuracy  {rating(map50)}")
        if map5095 is not None:
            print(f"   mAP@50:95    : {map5095:.3f}  ({map5095*100:.1f}%)")
        if precision is not None:
            print(f"   Precision    : {precision:.3f}  ({precision*100:.1f}%)")
        if recall is not None:
            print(f"   Recall       : {recall:.3f}  ({recall*100:.1f}%)")
        if fitness is not None:
            print(f"   Best fitness : {fitness:.4f}")

        if map50 is None:
            # Dump every key so we can see what's available
            skip = {'classes', 'trained_epochs', 'best_fitness', '_all_keys'}
            metric_keys = {k: v for k, v in m.items() if k not in skip}
            if metric_keys:
                print("   📋 All stored metric keys:")
                for k, v in metric_keys.items():
                    print(f"      {k}: {v}")
            else:
                print("   ⚠️  No numeric metrics found in this checkpoint.")

        all_results.append({
            'model':     name,
            'classes':   ', '.join(str(c) for c in classes),
            'mAP@50':    map50,
            'Precision': precision,
            'Recall':    recall,
            'fitness':   fitness,
        })

    except Exception as e:
        print(f"   ❌ Error: {e}")
        import traceback; traceback.print_exc()

# ── Summary ────────────────────────────────────────────────────────────────────
if all_results:
    print("\n\n" + "="*65)
    print("  SUMMARY")
    print("="*65)
    print(f"  {'Model':<20} {'mAP@50':>8} {'Prec':>7} {'Recall':>7}  Rating")
    print(f"  {'-'*58}")
    for r in all_results:
        m50 = r['mAP@50'];  pre = r['Precision'];  rec = r['Recall']
        m50_s = f"{m50:.3f}" if m50 is not None else 'N/A'
        pre_s = f"{pre:.3f}" if pre is not None else 'N/A'
        rec_s = f"{rec:.3f}" if rec is not None else 'N/A'
        print(f"  {r['model']:<20} {m50_s:>8} {pre_s:>7} {rec_s:>7}  {rating(m50)}")
    print()
