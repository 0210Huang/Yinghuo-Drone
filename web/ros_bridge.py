"""ROS 2 topic bridge, MJPEG frame builder, and MAVROS AUTO.LAND service client.

Subscribes strictly to existing ROS 2 topics (never opens /dev/video* directly).
Provides low-CPU on-demand JPEG encoding and fallback visual overlay when
line_node/landing_node are running with publish_debug:=false.
"""
from collections import deque
import json
import math
import threading
import time
from typing import Any, Callable, Dict, Optional

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


def _quat_to_yaw_deg(x: float, y: float, z: float, w: float) -> Optional[float]:
    if not all(math.isfinite(v) for v in (x, y, z, w)):
        return None
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-6:
        return None
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    yaw_enu = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(yaw_enu)


def _imgmsg_to_bgr(msg):
    """Zero-cv_bridge-crash image decoder supporting bgr8, rgb8, and mono8."""
    if np is None or cv2 is None:
        return None
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    if h <= 0 or w <= 0:
        return None
    enc = (msg.encoding or '').lower()
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc in ('bgr8', 'rgb8'):
        if step < w * 3 or buf.size < step * h:
            return None
        rows = buf[:step * h].reshape(h, step)
        img = rows[:, :w * 3].reshape(h, w, 3).copy()
        if enc == 'rgb8':
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img
    if enc in ('mono8', '8uc1'):
        if step < w or buf.size < step * h:
            return None
        rows = buf[:step * h].reshape(h, step)
        gray = rows[:, :w].reshape(h, w)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return None


def _make_placeholder_jpeg(text: str, width: int = 640, height: int = 480) -> bytes:
    if cv2 is None or np is None:
        return b''
    canvas = np.full((height, width, 3), (24, 28, 36), dtype=np.uint8)
    cv2.rectangle(canvas, (16, 16), (width - 16, height - 16), (55, 65, 81), 2)
    cv2.putText(canvas, 'FIREFLY UAV GCS - NO SIGNAL', (width // 2 - 195, height // 2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (148, 163, 184), 2, cv2.LINE_AA)
    cv2.putText(canvas, text, (width // 2 - 195, height // 2 + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (100, 116, 139), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode('.jpg', canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return buf.tobytes() if ok else b''


class RateTracker:
    """Sliding-window message rate (Hz) tracker."""

    def __init__(self, window_s: float = 3.0):
        self.window_s = window_s
        self.stamps = deque()

    def hit(self, now: float):
        self.stamps.append(now)
        cutoff = now - self.window_s
        while self.stamps and self.stamps[0] < cutoff:
            self.stamps.popleft()

    def hz(self, now: float) -> Optional[float]:
        cutoff = now - self.window_s
        while self.stamps and self.stamps[0] < cutoff:
            self.stamps.popleft()
        if len(self.stamps) < 2:
            return 0.0 if len(self.stamps) == 1 else None
        span = max(self.stamps[-1] - self.stamps[0], 1e-3)
        return round((len(self.stamps) - 1) / span, 1)


class RosBridge:
    """Thread-safe ROS 2 bridge running in a background executor thread."""

    def __init__(self, log_fn: Callable[[str, str, str], None], target_letter: str = 'B'):
        self.log = log_fn
        self.target_letter = target_letter
        self.lock = threading.Lock()
        self.ros_available = False
        self.ros_error = ''
        self._stop = threading.Event()
        self._thread = None
        self._node = None
        self._set_mode_client = None
        self._trigger_mission_client = None

        # Latest raw BGR frames per view
        self.frames: Dict[str, Optional[Any]] = {
            'raw': None,
            'line': None,
            'landing': None,
            'mask': None,
        }
        self.frame_times: Dict[str, float] = {k: 0.0 for k in self.frames}
        self.rates = {
            'camera': RateTracker(),
            'pose': RateTracker(),
            'state': RateTracker(),
            'line': RateTracker(),
            'landing': RateTracker(),
        }

        # Telemetry state (strictly None when unavailable; never fabricated)
        self.state: Dict[str, Any] = {
            'fcu_connected': None,
            'fcu_mode': None,
            'armed': None,
            'landed_state': None,
            'battery_voltage': None,
            'battery_percent': None,
            'altitude_m': None,
            'horizontal_speed_mps': None,
            'yaw_deg': None,
            'line_valid': None,
            'line_reason': None,
            'line_center': None,
            'line_tangent': None,
            'landing_status': None,
            'landing_letters': None,
            'landing_detections': [],
            'landing_inference_ms': None,
            'landing_processing_ms': None,
            'mission_stage': None,
            'mission_reason': None,
            'mission_target_letter': None,
            'mission_debug_mode': None,
            'mission_flight_enabled': None,
            'mission_velocity_body': None,
            'last_update': {},
        }
        self._last_mission_stage = None
        self._last_letters_key = None

    def start(self):
        self._thread = threading.Thread(target=self._run_ros, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _run_ros(self):
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
            from geometry_msgs.msg import PoseStamped, TwistStamped
            from sensor_msgs.msg import BatteryState, Image
            from std_msgs.msg import String
        except Exception as exc:
            self.ros_available = False
            self.ros_error = str(exc)
            self.log('WARN', 'ros_bridge', f'ROS 2 未加载（离线演示模式）: {exc}')
            return

        mavros_loaded = False
        try:
            from mavros_msgs.msg import ExtendedState, State
            from mavros_msgs.srv import SetMode
            mavros_loaded = True
        except Exception as exc:
            self.log('WARN', 'ros_bridge', f'mavros_msgs 不可用，飞控话题暂未订阅: {exc}')

        try:
            if not rclpy.ok():
                rclpy.init()
            node = Node('yinghuo_web_gcs')
            self._node = node
            sensor_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )

            node.create_subscription(Image, '/camera/image_raw', lambda m: self._on_image('raw', m), sensor_qos)
            node.create_subscription(Image, '/vision/line_debug', lambda m: self._on_image('line', m), sensor_qos)
            node.create_subscription(Image, '/vision/landing_debug', lambda m: self._on_image('landing', m), sensor_qos)
            node.create_subscription(Image, '/vision/line_mask', lambda m: self._on_image('mask', m), sensor_qos)

            node.create_subscription(String, '/vision/line', self._on_line_json, 1)
            node.create_subscription(String, '/vision/landing', self._on_landing_json, 1)
            node.create_subscription(String, '/mission/status', self._on_mission_json, 1)

            node.create_subscription(PoseStamped, '/mavros/local_position/pose', self._on_pose, qos_profile_sensor_data)
            node.create_subscription(TwistStamped, '/mavros/local_position/velocity_local', self._on_velocity, qos_profile_sensor_data)
            node.create_subscription(BatteryState, '/mavros/battery', self._on_battery, qos_profile_sensor_data)

            if mavros_loaded:
                node.create_subscription(State, '/mavros/state', self._on_state, qos_profile_sensor_data)
                node.create_subscription(ExtendedState, '/mavros/extended_state', self._on_extended_state, qos_profile_sensor_data)
                self._set_mode_client = node.create_client(SetMode, '/mavros/set_mode')

            try:
                from std_srvs.srv import Trigger
                self._trigger_mission_client = node.create_client(Trigger, '/mission/trigger_takeoff')
            except Exception:
                self._trigger_mission_client = None

            self.ros_available = True
            self.log('INFO', 'ros_bridge', 'ROS 2 话题订阅已启动（仅订阅已有话题，不占用摄像头与串口）')

            executor = SingleThreadedExecutor()
            executor.add_node(node)
            while not self._stop.is_set() and rclpy.ok():
                executor.spin_once(timeout_sec=0.1)
            executor.shutdown()
            node.destroy_node()
        except Exception as exc:
            self.ros_available = False
            self.ros_error = str(exc)
            self.log('ERROR', 'ros_bridge', f'ROS 2 桥接运行异常: {exc}')

    def _on_image(self, view: str, msg):
        frame = _imgmsg_to_bgr(msg)
        if frame is None:
            return
        now = time.monotonic()
        with self.lock:
            self.frames[view] = frame
            self.frame_times[view] = now
            if view == 'raw':
                self.rates['camera'].hit(now)

    def _on_line_json(self, msg):
        now = time.monotonic()
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        with self.lock:
            self.rates['line'].hit(now)
            self.state['line_valid'] = bool(data.get('valid', False))
            self.state['line_reason'] = 'ok' if data.get('valid') else 'invalid'
            if data.get('valid') and data.get('center_x') is not None:
                self.state['line_center'] = [float(data['center_x']), float(data['center_y'])]
                self.state['line_tangent'] = [float(data['tangent_x']), float(data['tangent_y'])]
            else:
                self.state['line_center'] = None
                self.state['line_tangent'] = None
            self.state['last_update']['line'] = now

    def _on_landing_json(self, msg):
        now = time.monotonic()
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        dets = data.get('detections') or []
        letters = [str(d.get('class_name', '?')) for d in dets]
        proc_ms = data.get('processing_ms')
        infer_ms = data.get('inference_ms')
        with self.lock:
            self.rates['landing'].hit(now)
            self.state['landing_status'] = data.get('status')
            self.state['landing_detections'] = dets
            self.state['landing_letters'] = letters
            self.state['landing_inference_ms'] = round(float(infer_ms), 1) if infer_ms is not None else None
            self.state['landing_processing_ms'] = round(float(proc_ms), 1) if proc_ms is not None else None
            self.state['last_update']['landing'] = now

        if proc_ms is not None and float(proc_ms) > 500.0:
            self.log('WARN', 'landing_node', f'字母识别单帧耗时过高: {float(proc_ms):.1f} ms (>500 ms)，可能触发过期丢帧')
        letters_key = tuple(letters)
        if letters and letters_key != self._last_letters_key:
            self._last_letters_key = letters_key
            self.log('INFO', 'landing_node', f'识别到字母: {", ".join(letters)} (耗时 {self.state["landing_processing_ms"]} ms)')
        elif not letters:
            self._last_letters_key = None

    def _on_mission_json(self, msg):
        now = time.monotonic()
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        stage = data.get('state')
        reason = data.get('reason')
        with self.lock:
            self.state['mission_stage'] = stage
            self.state['mission_reason'] = reason
            self.state['mission_target_letter'] = data.get('target_letter')
            self.state['mission_debug_mode'] = data.get('debug_mode')
            self.state['mission_flight_enabled'] = data.get('flight_enabled')
            self.state['mission_velocity_body'] = data.get('velocity_body')
            self.state['last_update']['mission'] = now
        if stage and stage != self._last_mission_stage:
            self._last_mission_stage = stage
            self.log('INFO', 'mission_node', f'任务阶段切换 -> {stage}: {reason}')

    def _on_state(self, msg):
        now = time.monotonic()
        with self.lock:
            self.rates['state'].hit(now)
            self.state['fcu_connected'] = bool(msg.connected)
            self.state['fcu_mode'] = str(msg.mode) if msg.mode else None
            self.state['armed'] = bool(msg.armed)
            self.state['last_update']['state'] = now

    def _on_extended_state(self, msg):
        now = time.monotonic()
        mapping = {0: 'UNDEFINED', 1: 'ON_GROUND', 2: 'IN_AIR', 3: 'TAKEOFF', 4: 'LANDING'}
        with self.lock:
            self.state['landed_state'] = mapping.get(int(msg.landed_state), str(msg.landed_state))
            self.state['last_update']['extended_state'] = now

    def _on_pose(self, msg):
        now = time.monotonic()
        p = msg.pose.position
        q = msg.pose.orientation
        alt = float(p.z) if math.isfinite(float(p.z)) else None
        yaw = _quat_to_yaw_deg(float(q.x), float(q.y), float(q.z), float(q.w))
        with self.lock:
            self.rates['pose'].hit(now)
            self.state['altitude_m'] = round(alt, 3) if alt is not None else None
            self.state['yaw_deg'] = round(yaw, 1) if yaw is not None else None
            self.state['last_update']['pose'] = now

    def _on_velocity(self, msg):
        now = time.monotonic()
        v = msg.twist.linear
        if all(math.isfinite(float(val)) for val in (v.x, v.y)):
            speed = math.hypot(float(v.x), float(v.y))
        else:
            speed = None
        with self.lock:
            self.state['horizontal_speed_mps'] = round(speed, 3) if speed is not None else None
            self.state['last_update']['velocity'] = now

    def _on_battery(self, msg):
        now = time.monotonic()
        volt = float(msg.voltage) if math.isfinite(float(msg.voltage)) and float(msg.voltage) > 0 else None
        pct = float(msg.percentage) if math.isfinite(float(msg.percentage)) and 0.0 <= float(msg.percentage) <= 1.0 else None
        with self.lock:
            self.state['battery_voltage'] = round(volt, 2) if volt is not None else None
            self.state['battery_percent'] = round(pct * 100.0, 1) if pct is not None else None
            self.state['last_update']['battery'] = now

    def trigger_mission_start(self) -> Dict[str, Any]:
        """Trigger an already-prewarmed STANDBY mission_node for 1-2s instant takeoff."""
        if not self.ros_available or self._trigger_mission_client is None:
            return {'ok': False, 'message': '触发服务未就绪'}
        if not self._trigger_mission_client.service_is_ready():
            return {'ok': False, 'message': 'mission_node 未处于 STANDBY 待命状态'}
        try:
            from std_srvs.srv import Trigger
            future = self._trigger_mission_client.call_async(Trigger.Request())
            deadline = time.monotonic() + 1.5
            while not future.done() and time.monotonic() < deadline:
                time.sleep(0.03)
            if not future.done():
                return {'ok': False, 'message': '触发待命起飞超时'}
            resp = future.result()
            if resp and resp.success:
                self.log('INFO', 'gcs', f'已秒触发 STANDBY 待命任务: {resp.message}')
                return {'ok': True, 'message': '已秒触发待命任务，正在预流并准备起飞！'}
            return {'ok': False, 'message': getattr(resp, 'message', '待命任务拒绝触发')}
        except Exception as exc:
            return {'ok': False, 'message': f'调用秒飞触发服务失败: {exc}'}

    def request_auto_land(self) -> Dict[str, Any]:
        """Call real MAVROS /mavros/set_mode(custom_mode='AUTO.LAND'). Never fake by killing processes."""
        if not self.ros_available or self._set_mode_client is None:
            msg = 'MAVROS /mavros/set_mode 服务不可用（ROS 2/MAVROS 未就绪），请立即使用遥控器切降落模式！'
            self.log('ERROR', 'land_cmd', msg)
            return {'ok': False, 'message': msg}
        if not self._set_mode_client.service_is_ready():
            msg = 'MAVROS /mavros/set_mode 服务未连接（请确认 MAVROS 已连接飞控），如在空中请立即用遥控器接管！'
            self.log('ERROR', 'land_cmd', msg)
            return {'ok': False, 'message': msg}
        try:
            from mavros_msgs.srv import SetMode
            req = SetMode.Request()
            req.base_mode = 0
            req.custom_mode = 'AUTO.LAND'
            future = self._set_mode_client.call_async(req)
            deadline = time.monotonic() + 2.5
            while not future.done() and time.monotonic() < deadline:
                time.sleep(0.05)
            if not future.done():
                msg = 'AUTO.LAND 服务请求超时，请检查飞控状态或用遥控器接管！'
                self.log('WARN', 'land_cmd', msg)
                return {'ok': False, 'message': msg}
            resp = future.result()
            sent = bool(resp.mode_sent)
            msg = '已向 PX4 发送 AUTO.LAND 正常降落请求（mode_sent=True）' if sent else 'PX4 拒绝或未发送 AUTO.LAND 请求（mode_sent=False），请使用遥控器接管！'
            self.log('INFO' if sent else 'ERROR', 'land_cmd', msg)
            return {'ok': sent, 'message': msg}
        except Exception as exc:
            msg = f'调用 AUTO.LAND 服务异常: {exc}'
            self.log('ERROR', 'land_cmd', msg)
            return {'ok': False, 'message': msg}

    def get_telemetry(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self.lock:
            lu = self.state['last_update']
            cam_fresh = (now - self.frame_times['raw']) <= 2.0
            fcu_fresh = (now - lu.get('state', 0.0)) <= 3.0
            pose_fresh = (now - lu.get('pose', 0.0)) <= 2.0
            vel_fresh = (now - lu.get('velocity', 0.0)) <= 2.0
            bat_fresh = (now - lu.get('battery', 0.0)) <= 5.0
            line_fresh = (now - lu.get('line', 0.0)) <= 2.0
            landing_fresh = (now - lu.get('landing', 0.0)) <= 3.0
            mission_fresh = (now - lu.get('mission', 0.0)) <= 2.5

            return {
                'ros_available': self.ros_available,
                'ros_error': self.ros_error,
                'fcu_connected': self.state['fcu_connected'] if fcu_fresh else False,
                'fcu_mode': self.state['fcu_mode'] if fcu_fresh else None,
                'armed': self.state['armed'] if fcu_fresh else None,
                'landed_state': self.state['landed_state'] if (now - lu.get('extended_state', 0.0)) <= 3.0 else None,
                'camera_connected': cam_fresh,
                'camera_fps': self.rates['camera'].hz(now) if cam_fresh else None,
                'pose_hz': self.rates['pose'].hz(now) if pose_fresh else None,
                'state_hz': self.rates['state'].hz(now) if fcu_fresh else None,
                'battery_voltage': self.state['battery_voltage'] if bat_fresh else None,
                'battery_percent': self.state['battery_percent'] if bat_fresh else None,
                'altitude_m': self.state['altitude_m'] if pose_fresh else None,
                'horizontal_speed_mps': self.state['horizontal_speed_mps'] if vel_fresh else None,
                'yaw_deg': self.state['yaw_deg'] if pose_fresh else None,
                'line_valid': self.state['line_valid'] if line_fresh else None,
                'line_fps': self.rates['line'].hz(now) if line_fresh else None,
                'landing_status': self.state['landing_status'] if landing_fresh else None,
                'landing_letters': self.state['landing_letters'] if landing_fresh else None,
                'landing_inference_ms': self.state['landing_inference_ms'] if landing_fresh else None,
                'landing_processing_ms': self.state['landing_processing_ms'] if landing_fresh else None,
                'landing_fps': self.rates['landing'].hz(now) if landing_fresh else None,
                'mission_stage': self.state['mission_stage'] if mission_fresh else None,
                'mission_reason': self.state['mission_reason'] if mission_fresh else None,
                'mission_target_letter': self.state['mission_target_letter'] if mission_fresh else None,
                'mission_debug_mode': self.state['mission_debug_mode'] if mission_fresh else None,
                'mission_flight_enabled': self.state['mission_flight_enabled'] if mission_fresh else None,
                'mission_velocity_body': self.state['mission_velocity_body'] if mission_fresh else None,
                'views_available': {
                    k: (now - self.frame_times[k]) <= 2.5 for k in ('raw', 'line', 'landing', 'mask')
                },
            }

    def get_jpeg_frame(self, view: str = 'raw') -> bytes:
        """Encode current view to JPEG on demand; draw fallback overlay if debug topic is inactive."""
        if cv2 is None or np is None:
            return b''
        if view not in ('raw', 'line', 'landing', 'mask'):
            view = 'raw'
        now = time.monotonic()
        with self.lock:
            frame = self.frames.get(view)
            age = now - self.frame_times.get(view, 0.0)
            raw = self.frames.get('raw')
            raw_age = now - self.frame_times.get('raw', 0.0)
            line_center = self.state['line_center']
            line_tangent = self.state['line_tangent']
            line_valid = self.state['line_valid']
            dets = list(self.state['landing_detections'])
            vel_body = self.state['mission_velocity_body']
            target_letter = self.state['mission_target_letter'] or self.target_letter
            proc_ms = self.state['landing_processing_ms']

        if frame is not None and age <= 2.5:
            canvas = frame.copy()
            # Also overlay steering vector if mission_node is publishing velocity_body
            if view in ('line', 'landing') and vel_body and len(vel_body) == 2:
                self._draw_steering(canvas, vel_body)
            ok, buf = cv2.imencode('.jpg', canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            return buf.tobytes() if ok else b''

        # Fallback: if line/landing debug topic isn't active, draw JSON detections onto raw frame
        if view in ('line', 'landing') and raw is not None and raw_age <= 2.5:
            canvas = raw.copy()
            h, w = canvas.shape[:2]
            cv2.drawMarker(canvas, (w // 2, h // 2), (200, 200, 200), cv2.MARKER_CROSS, 18, 1)
            if view == 'line':
                if line_valid and line_center and line_tangent:
                    cx, cy = int(round(line_center[0])), int(round(line_center[1]))
                    tx, ty = int(round(cx + 65 * line_tangent[0])), int(round(cy + 65 * line_tangent[1]))
                    cv2.circle(canvas, (cx, cy), 6, (0, 255, 0), -1)
                    cv2.arrowedLine(canvas, (cx, cy), (tx, ty), (0, 255, 0), 2, tipLength=0.25)
                    cv2.putText(canvas, 'LINE OK (JSON overlay)', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
                else:
                    cv2.putText(canvas, 'LINE: NO DETECTION', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2, cv2.LINE_AA)
            else:
                for d in dets:
                    box = d.get('box_xyxy')
                    ctr = d.get('center_xy')
                    name = str(d.get('class_name', '?'))
                    if box and len(box) == 4:
                        x1, y1, x2, y2 = (int(round(v)) for v in box)
                        is_tgt = (name == target_letter)
                        col = (0, 255, 0) if is_tgt else (0, 200, 255)
                        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
                        cv2.putText(canvas, f'{name}{"*" if is_tgt else ""}', (x1, max(20, y1 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)
                    if ctr and len(ctr) == 2:
                        cv2.drawMarker(canvas, (int(round(ctr[0])), int(round(ctr[1]))), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
                ms_txt = f'{proc_ms}ms' if proc_ms is not None else 'N/A'
                cv2.putText(canvas, f'SVM TARGET={target_letter} ({ms_txt})', (10, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (56, 189, 248), 2, cv2.LINE_AA)
            if vel_body and len(vel_body) == 2:
                self._draw_steering(canvas, vel_body)
            ok, buf = cv2.imencode('.jpg', canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            return buf.tobytes() if ok else b''

        return _make_placeholder_jpeg(f'Waiting for topic ({view}) ...')

    @staticmethod
    def _draw_steering(canvas, vel_body):
        h, w = canvas.shape[:2]
        vx, vy = float(vel_body[0]), float(vel_body[1])
        if not (math.isfinite(vx) and math.isfinite(vy)):
            return
        cx, cy = w // 2, h // 2
        # Display body forward (+vx) upward and body right (+vy) rightward
        ex = int(round(cx + max(-120, min(120, vy * 300))))
        ey = int(round(cy - max(-120, min(120, vx * 300))))
        if math.hypot(ex - cx, ey - cy) > 5:
            cv2.arrowedLine(canvas, (cx, cy), (ex, ey), (56, 189, 248), 3, tipLength=0.25)
        cv2.putText(canvas, f'CMD fwd={vx:+.2f} right={vy:+.2f} m/s', (10, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (56, 189, 248), 2, cv2.LINE_AA)
