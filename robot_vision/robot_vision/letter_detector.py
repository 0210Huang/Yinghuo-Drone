"""CPU-only trained OpenCV SVM letter detector with manifest/SHA-256 verification.

Image input only; never opens aircraft or camera devices.
"""
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

try:
    from .prepare import proposals
except ImportError:
    from prepare import proposals

HOG = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)


def default_model_dir():
    """Locate bundled models/abcd_svm directory (source tree or ROS 2 share)."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / 'models' / 'abcd_svm',
        here.parent / 'model',
    ]
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.insert(0, Path(get_package_share_directory('robot_vision')) / 'models' / 'abcd_svm')
    except Exception:
        pass
    for candidate in candidates:
        if (candidate / 'letters-svm.xml.gz').is_file():
            return candidate
    return candidates[0]


def normalize(mask, size=48):
    pts = cv2.findNonZero((mask > 0).astype(np.uint8))
    out = np.zeros((size, size), np.uint8)
    if pts is None:
        return out
    x, y, w, h = cv2.boundingRect(pts)
    crop = mask[y:y + h, x:x + w]
    scale = (size - 12) / max(w, h)
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out[(size - nh) // 2:(size - nh) // 2 + nh, (size - nw) // 2:(size - nw) // 2 + nw] = crop
    return out


def feature(mask):
    im = normalize(mask)
    hog = HOG.compute(im).ravel()
    hog /= np.linalg.norm(hog) + 1e-6
    pixels = cv2.resize(im, (16, 16)).ravel().astype(np.float32) / 255.0
    pixels /= np.linalg.norm(pixels) + 1e-6
    # Both terms have fixed norm; HOG supplies stroke structure, occupancy supplies shape.
    return np.concatenate([hog, pixels * 0.65]).astype(np.float32)


class LetterDetector:
    """OpenCV RBF-SVM detector for A/B/C/D letters with startup integrity check."""

    def __init__(self, model_dir=None, verify_sha256=True):
        root = Path(model_dir).expanduser().resolve() if model_dir else default_model_dir()
        manifest_path = root / 'manifest.json'
        weights_path = root / 'letters-svm.xml.gz'
        if not manifest_path.is_file():
            raise FileNotFoundError(f'Missing SVM manifest: {manifest_path}')
        if not weights_path.is_file():
            raise FileNotFoundError(f'Missing SVM weights: {weights_path}')

        self.model_dir = root
        self.meta = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.labels = list(self.meta.get('labels', []))
        if not self.labels or not {'A', 'B', 'C', 'D'}.issubset(set(self.labels)):
            raise ValueError(f'Invalid labels in manifest.json: {self.labels}')

        expected_sha = self.meta.get('sha256')
        if verify_sha256:
            if not expected_sha:
                raise ValueError('manifest.json is missing required sha256 field')
            actual_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(
                    f'SVM weights SHA-256 mismatch: expected {expected_sha}, got {actual_sha}'
                )
            self.sha256 = actual_sha
        else:
            self.sha256 = expected_sha or ''

        self.model = cv2.ml.SVM_load(str(weights_path))
        if self.model is None or not self.model.isTrained():
            raise RuntimeError(f'Failed to load trained OpenCV SVM from {weights_path}')

    def classify(self, mask):
        k = int(self.model.predict(feature(mask)[None])[1][0, 0])
        if not 0 <= k < len(self.labels):
            return 'background'
        label = self.labels[k]
        if label == 'C':
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is not None:
                # A C is open. A substantial enclosed hole identifies a ring-like distractor.
                for contour, links in zip(contours, hierarchy[0]):
                    if links[3] >= 0 and cv2.contourArea(contour) > 0.1 * mask.size:
                        return 'background'
        return label

    def detect(self, bgr):
        """Return list of raw SVM letter detections in input BGR pixel coordinates."""
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError('Input must be a BGR color image')
        height = min(640, bgr.shape[0])
        scale = height / bgr.shape[0]
        work = cv2.resize(bgr, (round(bgr.shape[1] * scale), height))
        results = []
        for p in proposals(work, reference_scale=height / 960.0):
            label = self.classify(p['mask'])
            if label == 'background':
                continue
            x, y, w, h = [float(v / scale) for v in p['box']]
            results.append({
                'label': label,
                'box': [x, y, w, h],
                'center': [x + w / 2.0, y + h / 2.0],
                'classifier': 'SVM',
                'confidence': None,
                'accepted': True,
            })
        return results

    def detect_with_timing(self, bgr):
        """Run detection and return (raw_results, timing_dict) in milliseconds."""
        total_start = time.perf_counter()
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError('Input must be a BGR color image')
        height = min(640, bgr.shape[0])
        scale = height / bgr.shape[0]
        work = cv2.resize(bgr, (round(bgr.shape[1] * scale), height))
        cands = proposals(work, reference_scale=height / 960.0)
        infer_start = time.perf_counter()
        results = []
        for p in cands:
            label = self.classify(p['mask'])
            if label == 'background':
                continue
            x, y, w, h = [float(v / scale) for v in p['box']]
            results.append({
                'label': label,
                'box': [x, y, w, h],
                'center': [x + w / 2.0, y + h / 2.0],
                'classifier': 'SVM',
                'confidence': None,
                'accepted': True,
            })
        inference_ms = (time.perf_counter() - infer_start) * 1000.0
        total_ms = (time.perf_counter() - total_start) * 1000.0
        return results, {'inference_ms': inference_ms, 'total_ms': total_ms}


def draw(image, markers):
    """Draw raw SVM detections (green box, red center cross, label)."""
    out = image.copy()
    for m in markers:
        if 'box' in m:
            x, y, w, h = map(round, m['box'])
            x2, y2 = x + w, y + h
            u, v = map(round, m['center'])
            label = m['label']
        else:
            x, y, x2, y2 = map(round, m['box_xyxy'])
            u, v = map(round, m['center_xy'])
            conf = m.get('confidence')
            label = m['class_name'] if conf is None else f"{m['class_name']} {conf:.2f}"
        cv2.rectangle(out, (x, y), (x2, y2), (0, 200, 0), 2)
        cv2.drawMarker(out, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(out, label, (x, max(20, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2, cv2.LINE_AA)
    return out


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run offline SVM letter detection on an image.')
    parser.add_argument('--image', required=True)
    parser.add_argument('--model-dir', default=None)
    parser.add_argument('--output', default='prediction.jpg')
    args = parser.parse_args()
    im = cv2.imread(args.image)
    if im is None:
        raise SystemExit(f'Image could not be read: {args.image}')
    detector = LetterDetector(args.model_dir)
    markers, timing = detector.detect_with_timing(im)
    cv2.imwrite(args.output, draw(im, markers))
    print(json.dumps({'markers': markers, 'timing': timing}, ensure_ascii=False))
