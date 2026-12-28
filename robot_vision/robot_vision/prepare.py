"""Candidate letter region proposal extraction (adapted from existing model)."""
import cv2
import numpy as np


def proposals(image, reference_scale=1.0, max_candidates=4):
    """Extract dark glyph-like connected components after illumination flattening."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Flatten illumination without writing any camera settings.
    small = cv2.resize(
        gray,
        (max(8, gray.shape[1] // 8), max(8, gray.shape[0] // 8)),
        interpolation=cv2.INTER_AREA,
    )
    bg = cv2.resize(
        cv2.GaussianBlur(small, (0, 0), max(0.5, 25 * reference_scale / 8)),
        (gray.shape[1], gray.shape[0]),
    )
    norm = cv2.divide(gray, bg, scale=220)
    mask = cv2.inRange(norm, 0, 165)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for k in range(1, n):
        x, y, w, h, a = map(int, stats[k])
        if (
            min(w, h) < max(8, 14 * reference_scale)
            or max(w, h) > 330 * reference_scale
            or a < max(36, 90 * reference_scale ** 2)
            or not 0.35 < w / h < 2.8
        ):
            continue
        if x < 2 or y < 2 or x + w > image.shape[1] - 2 or y + h > image.shape[0] - 2:
            continue
        out.append((a, k, [x, y, w, h]))
    if len(out) > max_candidates:
        out.sort(key=lambda item: item[0], reverse=True)
        out = out[:max_candidates]
    results = []
    for _, k, box in out:
        x, y, w, h = box
        patch = (cc[y:y + h, x:x + w] == k).astype('uint8') * 255
        results.append({'box': box, 'mask': patch})
    return sorted(results, key=lambda v: (v['box'][1], v['box'][0]))
