"""Offline visual replay and debug runner (no ROS 2 or PX4 required).

Runs line_node.detect_line, landing_node.SvmLetterAdapter, and mission_node.Mission
in debug_mode=True on a folder of images or a single image, printing body-frame
velocity commands and saving annotated debug images.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import cv2

try:
    from .landing_node import SvmLetterAdapter, draw as draw_landing, observation
    from .line_node import LineConfig, detect_line, draw_debug as draw_line, encode_observation
    from .mission_node import Mission, MissionConfig
except ImportError:
    from landing_node import SvmLetterAdapter, draw as draw_landing, observation
    from line_node import LineConfig, detect_line, draw_debug as draw_line, encode_observation
    from mission_node import Mission, MissionConfig


def make_image_stub(width, height, sec, nanosec):
    return SimpleNamespace(
        width=width,
        height=height,
        header=SimpleNamespace(
            stamp=SimpleNamespace(sec=sec, nanosec=nanosec),
            frame_id='camera_optical_frame',
        ),
    )


def run_offline_debug(image_paths, target_letter, camera_yaw_deg=0.0, model_dir='', output_dir=None):
    adapter = SvmLetterAdapter(model_dir=model_dir, verify_sha256=True)
    line_cfg = LineConfig()
    mission_cfg = MissionConfig(
        target_letter=target_letter,
        flight_enabled=False,
        debug_mode=True,
        camera_yaw_deg=camera_yaw_deg,
    )
    mission = Mission(mission_cfg)
    out_dir = Path(output_dir) if output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for idx, img_path in enumerate(image_paths):
        path = Path(img_path)
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise RuntimeError(f'Cannot read image: {path}')
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        now = 10.0 + idx * 0.15
        sec = int(now)
        nanosec = int(round((now - sec) * 1e9))
        stub = make_image_stub(w, h, sec, nanosec)

        line_det = detect_line(gray, line_cfg)
        line_payload = json.loads(encode_observation(stub.header, w, h, line_det))
        mission.update_line(line_payload, now, now)

        detections, timing = adapter.predict(bgr)
        status = 'ok' if detections else 'no_target'
        landing_payload = json.loads(
            observation(stub, detections, status, stub.header.stamp, timing, timing['total_ms'])
        )
        mission.update_target(landing_payload, now, now)
        sp = mission.preview(now, now)

        record = {
            'image': path.name,
            'shape': [h, w],
            'line_valid': line_det.valid,
            'line_reason': line_det.reason,
            'detected_letters': [d['class_name'] for d in detections],
            'target_letter': target_letter,
            'mission_reason': mission.reason,
            'setpoint_kind': sp.kind,
            'v_forward_body': round(sp.vx, 4),
            'v_right_body': round(sp.vy, 4),
            'yaw_rate_body': round(sp.yaw_rate, 4),
            'actions': sp.actions,
            'inference_ms': round(timing['inference_ms'], 2),
            'total_ms': round(timing['total_ms'], 2),
        }
        results.append(record)

        if out_dir:
            vis = draw_line(bgr, line_det)
            vis = draw_landing(vis, detections)
            cv2.imwrite(str(out_dir / f'debug_{path.name}'), vis)

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Image file or directory of images')
    parser.add_argument('--target', required=True, choices=['A', 'B', 'C', 'D'])
    parser.add_argument('--camera-yaw-deg', type=float, default=0.0)
    parser.add_argument('--model-dir', default='')
    parser.add_argument('--output-dir', default='')
    args = parser.parse_args()

    inp = Path(args.input)
    if inp.is_dir():
        paths = sorted(p for p in inp.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    else:
        paths = [inp]
    if not paths:
        raise SystemExit(f'No images found in {inp}')

    records = run_offline_debug(
        paths,
        target_letter=args.target,
        camera_yaw_deg=args.camera_yaw_deg,
        model_dir=args.model_dir,
        output_dir=args.output_dir or None,
    )
    print(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
