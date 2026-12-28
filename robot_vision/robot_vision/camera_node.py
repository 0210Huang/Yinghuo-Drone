"""USB camera publisher for robot_vision (ROS 2 Jazzy).

Based on teacher's camera_node.py. Adds `configure_exposure` (default False)
so existing working UVC exposure controls on Orange Pi are preserved unless
explicitly requested.
"""

import subprocess
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import Image


class CameraNode(Node):
    def __init__(self):
        super().__init__('camera_node')
        self.cap = None
        self.capture_timer = None

        defaults = {
            'device': '/dev/video1',
            'width': 640,
            'height': 480,
            'pixel_format': 'YUYV',
            'fps': 30,
            'configure_exposure': False,  # Preserve existing camera exposure by default.
            'auto_exposure': True,
            'exposure': 200,  # Used only when configure_exposure=True and auto_exposure=False; unit 0.1 ms.
            'frame_id': 'camera_optical_frame',
        }
        self.settings = {}
        for name, default in defaults.items():
            parameter = self.declare_parameter(
                name, default, ParameterDescriptor(read_only=True)
            )
            self.settings[name] = parameter.value

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.image_publisher = self.create_publisher(
            Image, '/camera/image_raw', qos
        )
        self.bridge = CvBridge()
        self.failed_reads = 0
        self.published_frames = 0
        self.stats_start = 0.0

    def camera_control(self, argument):
        """Run v4l2-ctl without a shell, with a bounded control timeout."""
        try:
            result = subprocess.run(
                ['v4l2-ctl', '-d', self.settings['device'], argument],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return result.stdout.strip()
        except FileNotFoundError as exc:
            raise RuntimeError('v4l2-ctl not found; install v4l-utils') from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or str(exc)).strip()
            raise RuntimeError(f'Camera control failed: {detail}') from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('Camera control timed out after 5 seconds') from exc

    def configure_exposure(self):
        """Apply this camera's UVC mode and verify it without fixing auto time."""
        if not self.settings['configure_exposure']:
            return 'unchanged (existing device setting preserved)'
        automatic = self.settings['auto_exposure']
        exposure = self.settings['exposure']
        if not automatic and not 3 <= exposure <= 2047:
            raise ValueError('For this camera exposure must be between 3 and 2047')

        # This camera reports mode 3 = Aperture Priority, mode 1 = Manual.
        requested_mode = 3 if automatic else 1
        self.camera_control(f'--set-ctrl=auto_exposure={requested_mode}')
        if automatic:
            controls = self.camera_control('--get-ctrl=auto_exposure')
        else:
            self.camera_control(f'--set-ctrl=exposure_time_absolute={exposure}')
            controls = self.camera_control(
                '--get-ctrl=auto_exposure,exposure_time_absolute'
            )

        actual_controls = {}
        for line in controls.splitlines():
            name, value = line.split(':', 1)
            actual_controls[name.strip()] = int(value.strip().split()[0])
        if actual_controls.get('auto_exposure') != requested_mode:
            raise RuntimeError(f'Requested exposure mode was not applied: {controls}')
        if automatic:
            return 'auto (camera controlled)'
        if actual_controls.get('exposure_time_absolute') != exposure:
            raise RuntimeError(f'Requested exposure was not applied: {controls}')
        return f'manual ({exposure / 10:.1f} ms)'

    def start_camera(self):
        settings = self.settings
        if settings['width'] <= 0 or settings['height'] <= 0 or settings['fps'] <= 0:
            raise ValueError('width, height and fps must be positive')
        if settings['pixel_format'] not in ('YUYV', 'MJPG'):
            raise ValueError('pixel_format must be YUYV or MJPG')
        if not settings['device'] or not settings['frame_id']:
            raise ValueError('device and frame_id must not be empty')

        self.cap = cv2.VideoCapture(settings['device'], cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera: {settings['device']}")

        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*settings['pixel_format']),
        )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings['width'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings['height'])
        self.cap.set(cv2.CAP_PROP_FPS, settings['fps'])
        if not self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 2):
            self.get_logger().warning(
                'Camera backend did not accept a two-frame buffer; '
                'ROS queue depth alone does not guarantee low capture latency'
            )

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        pixel_format = ''.join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
        nominal_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if (width, height) != (settings['width'], settings['height']):
            raise RuntimeError(f'Unexpected camera size: {width}x{height}')
        if pixel_format != settings['pixel_format']:
            raise RuntimeError(f'Unexpected camera pixel format: {pixel_format!r}')

        exposure_description = self.configure_exposure()

        self.get_logger().info(
            f"Camera configured: {settings['device']}, {width}x{height}, "
            f'{pixel_format}, nominal FPS={nominal_fps:.2f}, '
            f'exposure={exposure_description}'
        )
        self.get_logger().info('Publishing /camera/image_raw as bgr8')
        self.stats_start = time.perf_counter()
        self.capture_timer = self.create_timer(
            1.0 / settings['fps'], self.capture_and_publish
        )

    def capture_and_publish(self):
        ok, frame = self.cap.read()
        stamp = self.get_clock().now().to_msg()
        if not ok or frame is None:
            self.failed_reads += 1
            self.get_logger().warning(f'Camera read failed ({self.failed_reads}/3)')
            if self.failed_reads >= 3:
                raise RuntimeError('Camera read failed 3 consecutive times')
            return
        self.failed_reads = 0

        expected_shape = (self.settings['height'], self.settings['width'], 3)
        if frame.shape != expected_shape or frame.dtype.name != 'uint8':
            raise RuntimeError(
                f'Unexpected decoded image: shape={frame.shape}, dtype={frame.dtype}'
            )

        message = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        message.header.stamp = stamp
        message.header.frame_id = self.settings['frame_id']
        self.image_publisher.publish(message)

        self.published_frames += 1
        now = time.perf_counter()
        elapsed = now - self.stats_start
        if elapsed >= 5.0:
            self.get_logger().info(
                f'Actual publish FPS={self.published_frames / elapsed:.2f}'
            )
            self.published_frames = 0
            self.stats_start = now

    def close_camera(self):
        if self.capture_timer is not None:
            self.capture_timer.cancel()
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def main(args=None):
    rclpy.init(args=args)
    node = None
    failed = False
    try:
        node = CameraNode()
        node.start_camera()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        failed = True
        if node is not None:
            node.get_logger().error(str(exc))
        else:
            print(f'Camera node initialization failed: {exc}')
    finally:
        if node is not None:
            node.close_camera()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
