"""A/B/C/D detection ROS 2 node adapted for the team's OpenCV SVM model.

Pure inference and message encoding import without ROS.
Preserves teacher's LatestImage buffer, timeout/stale-image checks, debug image
publisher, and /vision/landing JSON message contract while replacing FastestDetNCNN
with the verified OpenCV RBF-SVM LetterDetector.
"""
from dataclasses import asdict, dataclass
import json
import math
from threading import Lock
import time

import cv2
import numpy as np

try:
    from .letter_detector import LetterDetector, default_model_dir, draw as draw_svm
except ImportError:
    from letter_detector import LetterDetector, default_model_dir, draw as draw_svm


def convert_svm_detections(raw_markers, labels, image_width, image_height):
    """Map raw LetterDetector outputs into teacher's /vision/landing detection schema."""
    label_to_id = {name: idx for idx, name in enumerate(labels)}
    detections = []
    for item in raw_markers:
        label = str(item.get('label', ''))
        box = item.get('box')
        center = item.get('center')
        if not label or box is None or len(box) != 4 or center is None or len(center) != 2:
            continue
        x, y, w, h = (float(v) for v in box)
        cx, cy = (float(v) for v in center)
        if not all(math.isfinite(v) for v in (x, y, w, h, cx, cy)):
            continue
        x1 = max(0.0, min(float(image_width - 1), x))
        y1 = max(0.0, min(float(image_height - 1), y))
        x2 = max(0.0, min(float(image_width - 1), x + w))
        y2 = max(0.0, min(float(image_height - 1), y + h))
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append({
            'class_id': int(label_to_id.get(label, -1)),
            'class_name': label,
            'classifier': str(item.get('classifier', 'SVM')),
            'accepted': bool(item.get('accepted', True)),
            'confidence': None,  # SVM does not emit calibrated probabilities; never fabricate 1.0.
            'box_xyxy': [x1, y1, x2, y2],
            'center_xy': [cx, cy],
        })
    return detections


class SvmLetterAdapter:
    """Drop-in replacement for FastestDetNCNN using the team's OpenCV SVM weights."""

    def __init__(self, model_dir='', verify_sha256=True):
        resolved = model_dir.strip() if isinstance(model_dir, str) else model_dir
        self.detector = LetterDetector(resolved or default_model_dir(), verify_sha256=verify_sha256)
        self.classes = [name for name in self.detector.labels if name != 'background']
        self.model_dir = self.detector.model_dir
        self.sha256 = self.detector.sha256

    def predict(self, frame):
        height, width = frame.shape[:2]
        raw_markers, timing = self.detector.detect_with_timing(frame)
        detections = convert_svm_detections(raw_markers, self.detector.labels, width, height)
        return detections, timing


def draw(frame, detections):
    """Draw detections safely for both SVM (confidence=None) and float-confidence outputs."""
    return draw_svm(frame, detections)


@dataclass(frozen=True)
class LandingConfig:
    model_dir: str = ''
    verify_sha256: bool = True
    detection_rate: float = 8.0
    max_image_age: float = 0.5
    camera_timeout: float = 1.0
    publish_debug: bool = False

    def validate(self):
        for name in ('detection_rate', 'max_image_age', 'camera_timeout'):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f'{name} must be finite')
        if min(self.detection_rate, self.max_image_age, self.camera_timeout) <= 0:
            raise ValueError('detection_rate and timeouts must be positive')


class LatestImage:
    """One pending image; subscription and processing callbacks have separate groups."""

    def __init__(self):
        self.lock = Lock()
        self.pending = None
        self.last_message = None
        self.last_received = None
        self.received = 0
        self.replaced = 0

    def put(self, message, received):
        with self.lock:
            self.received += 1
            self.replaced += int(self.pending is not None)
            self.pending = (message, received)
            self.last_message, self.last_received = message, received

    def take(self):
        with self.lock:
            pending, self.pending = self.pending, None
            return pending, self.last_message, self.last_received


def stamp_dict(stamp):
    return {'sec': int(stamp.sec), 'nanosec': int(stamp.nanosec)}


def observation(image, detections, status, finished_stamp, timing=None, receive_to_result_ms=None):
    """Encode /vision/landing observation as strict JSON.

    `valid` means at least one letter detection exists in this frame, not permission to land.
    """
    payload = {
        'header': {
            'stamp': stamp_dict(image.header.stamp) if image is not None else {'sec': 0, 'nanosec': 0},
            'frame_id': image.header.frame_id if image is not None else '',
        },
        'processed_stamp': stamp_dict(finished_stamp),
        'status': status,
        'valid': status == 'ok' and bool(detections),
        'image_width': int(image.width) if image is not None else 0,
        'image_height': int(image.height) if image is not None else 0,
        'detections': detections if status == 'ok' else [],
        'inference_ms': float(timing['inference_ms']) if timing is not None else None,
        'processing_ms': float(timing['total_ms']) if timing is not None else None,
        'receive_to_result_ms': receive_to_result_ms,
    }
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def create_ros_node():
    from cv_bridge import CvBridge
    from rcl_interfaces.msg import ParameterDescriptor
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    class LandingNode(Node):
        def __init__(self):
            super().__init__('landing_node')
            parameters = {
                name: self.declare_parameter(name, default, ParameterDescriptor(read_only=True)).value
                for name, default in asdict(LandingConfig()).items()
            }
            self.config = LandingConfig(**parameters)
            self.config.validate()
            cv2.setNumThreads(1)
            self.model = SvmLetterAdapter(self.config.model_dir, self.config.verify_sha256)
            self.bridge = CvBridge()
            self.latest = LatestImage()
            self.input_group = MutuallyExclusiveCallbackGroup()
            self.processing_group = MutuallyExclusiveCallbackGroup()
            sensor_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            self.result_publisher = self.create_publisher(String, '/vision/landing', 1)
            self.debug_publisher = (
                self.create_publisher(Image, '/vision/landing_debug', sensor_qos)
                if self.config.publish_debug
                else None
            )
            self.subscription = self.create_subscription(
                Image,
                '/camera/image_raw',
                self.on_image,
                sensor_qos,
                callback_group=self.input_group,
            )
            self.timer = self.create_timer(
                1.0 / self.config.detection_rate,
                self.process_latest,
                callback_group=self.processing_group,
            )
            self.stats_timer = self.create_timer(
                5.0,
                self.log_stats,
                callback_group=self.processing_group,
            )
            self.stats_start = time.perf_counter()
            self.processed = self.found = self.errors = 0
            self.inference_sum = self.processing_sum = self.callback_sum = 0.0
            self.max_processing_ms = 0.0
            self.last_status = 'waiting_for_image'
            self.last_error = ''
            self.get_logger().info(
                f'SVM detector ready: model_dir={self.model.model_dir}, '
                f'sha256={self.model.sha256[:12]}..., rate={self.config.detection_rate} Hz, '
                f'classes={self.model.classes}'
            )
            self.get_logger().info(
                'Input /camera/image_raw; output /vision/landing; latest image only; '
                'pixel origin=top-left, x=right, y=down'
            )

        def on_image(self, image):
            self.latest.put(image, time.perf_counter())

        def send(self, image, detections, status, timing=None, received=None):
            self.last_status = status
            age = (time.perf_counter() - received) * 1000.0 if received is not None else None
            text = observation(image, detections, status, self.get_clock().now().to_msg(), timing, age)
            self.result_publisher.publish(String(data=text))

        def process_latest(self):
            started = time.perf_counter()
            pending, last_image, last_received = self.latest.take()
            if pending is None:
                if last_received is None:
                    self.send(None, [], 'waiting_for_image')
                elif started - last_received > self.config.camera_timeout:
                    self.send(last_image, [], 'camera_timeout', received=last_received)
                return
            image, received = pending
            if started - received > self.config.max_image_age:
                self.send(image, [], 'stale_image', received=received)
                return
            frame = None
            timing = None
            try:
                frame = self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8')
                detections, timing = self.model.predict(frame)
                status = 'ok' if detections else 'no_target'
                if time.perf_counter() - received > self.config.max_image_age:
                    detections, status = [], 'stale_result'
            except Exception as exc:
                detections, status = [], 'processing_error'
                self.errors += 1
                self.last_error = str(exc)
            self.send(image, detections, status, timing, received)
            if (
                self.debug_publisher is not None
                and frame is not None
                and self.debug_publisher.get_subscription_count() > 0
            ):
                try:
                    canvas = draw(frame, detections)
                    cv2.putText(
                        canvas,
                        f'SVM {status}',
                        (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 180, 0) if status == 'ok' else (0, 140, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    debug = self.bridge.cv2_to_imgmsg(canvas, encoding='bgr8')
                    debug.header = image.header
                    self.debug_publisher.publish(debug)
                except Exception as exc:
                    self.get_logger().warning(f'Debug image failed: {exc}')
            self.processed += 1
            self.found += int(status == 'ok')
            if timing is not None:
                self.inference_sum += timing['inference_ms']
                self.processing_sum += timing['total_ms']
                self.max_processing_ms = max(self.max_processing_ms, timing['total_ms'])
            self.callback_sum += (time.perf_counter() - started) * 1000.0

        def log_stats(self):
            elapsed = time.perf_counter() - self.stats_start
            completed = self.processed - self.errors
            inference = self.inference_sum / completed if completed else 0.0
            processing = self.processing_sum / completed if completed else 0.0
            callback = self.callback_sum / self.processed if self.processed else 0.0
            detail = f'; error={self.last_error}' if self.errors else ''
            self.get_logger().info(
                f'Processed FPS={self.processed / max(elapsed, 1e-9):.2f}, '
                f'target_frames={self.found}/{self.processed}, errors={self.errors}, '
                f'mean inference={inference:.2f} ms, mean total={processing:.2f} ms, '
                f'max total={self.max_processing_ms:.2f} ms, '
                f'mean callback={callback:.2f} ms; last={self.last_status}{detail}'
            )
            self.stats_start = time.perf_counter()
            self.processed = self.found = self.errors = 0
            self.inference_sum = self.processing_sum = self.callback_sum = 0.0
            self.max_processing_ms = 0.0

    return LandingNode()


def main(args=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor

    rclpy.init(args=args)
    node = executor = None
    failed = False
    try:
        node = create_ros_node()
        executor = MultiThreadedExecutor(num_threads=2)
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        failed = True
        print(f'Landing node failed: {exc}')
    finally:
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
