#!/usr/bin/env python3
"""萤火飞行实验室（firefly-lab-v5.3.1）完整任务代码：巡线 + 指定数字二维码降落。

可直接复制到 firefly-lab-v5.3.1 根目录覆盖 mission.py，或在网页编辑器中运行。
设计原则：
1. 复用真机 mission_node 的核心状态机（TAKEOFF -> HOVER -> FOLLOW -> BRAKE -> OBSERVE -> ALIGN -> DESCEND -> LAND）、
   坐标变换与跳变/丢线/丢目标防护逻辑。
2. 视觉输入适配仿真平台的下视相机（/firefly/camera/image_raw）与数字二维码（0-9 字符串）。
3. 图像处理在独立后台线程中仅处理最新帧，绝不阻塞 20 Hz PX4 Offboard 速度控制定时器。
4. 纯视觉与状态机核心可在无 ROS 2 环境下直接导入进行离线测试。
"""
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

# ===================== 任务默认配置（可按助教要求修改） =====================
TARGET_DIGIT = os.environ.get('FIREFLY_TARGET_DIGIT', '7').strip()
# ==========================================================================


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def rotate_2d(vec: Tuple[float, float], yaw: float) -> Tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * vec[0] - s * vec[1], s * vec[0] + c * vec[1])


def clip_vec(vec: Tuple[float, float], limit: float) -> Tuple[float, float]:
    length = math.hypot(vec[0], vec[1])
    if length <= limit or length < 1e-12:
        return vec
    scale = limit / length
    return (vec[0] * scale, vec[1] * scale)


def image_to_body_frd(vec_xy: Tuple[float, float], camera_yaw_deg: float = 0.0) -> Tuple[float, float]:
    """仿真相机 optical_to_body_frd: 图像上方(-y)=机身前(+x)，图像右方(+x)=机身右(+y)。"""
    return rotate_2d((-vec_xy[1], vec_xy[0]), math.radians(camera_yaw_deg))


def normalize_qr_corners(pts) -> Optional[np.ndarray]:
    """将单码 (1,4,2) 与多码 (4,2) 角点统一规整为 (4, 2) float64 数组。"""
    if pts is None:
        return None
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if arr.shape != (4, 2) or not np.isfinite(arr).all():
        return None
    return arr


def is_single_digit(value) -> bool:
    return isinstance(value, str) and len(value) == 1 and value.isdigit()


def scan_qr_digits(gray: np.ndarray, detector: cv2.QRCodeDetector):
    """识别图像中的单个数字二维码，返回 [{'digit', 'center', 'corners', 'box'}, ...]。"""
    raw = []
    try:
        found, values, corners, _ = detector.detectAndDecodeMulti(gray)
        if found and values is not None and corners is not None:
            for val, pts in zip(values, corners):
                if is_single_digit(val):
                    c4 = normalize_qr_corners(pts)
                    if c4 is not None:
                        raw.append((val, c4))
    except cv2.error:
        pass

    if not raw:
        try:
            val, pts, _ = detector.detectAndDecode(gray)
            if is_single_digit(val):
                c4 = normalize_qr_corners(pts)
                if c4 is not None:
                    raw.append((val, c4))
        except cv2.error:
            pass

    results = []
    for val, c4 in raw:
        center = c4.mean(axis=0)
        x1, y1 = c4.min(axis=0)
        x2, y2 = c4.max(axis=0)
        results.append({
            'digit': val,
            'center': (float(center[0]), float(center[1])),
            'corners': c4,
            'box': (float(x1), float(y1), float(x2), float(y2)),
        })
    return results


def detect_sim_line(gray: np.ndarray, qr_items=None, threshold: int = 90):
    """在仿真下视灰度图中提取黑线最近点与局部切线（先屏蔽二维码区域，避免干扰）。"""
    h, w = gray.shape[:2]
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)

    # 屏蔽二维码所在区域（外扩 10 像素），防止二维码黑块被当成巡线连通区
    if qr_items:
        for item in qr_items:
            x1, y1, x2, y2 = item['box']
            ix1 = max(0, int(math.floor(x1)) - 10)
            iy1 = max(0, int(math.floor(y1)) - 10)
            ix2 = min(w, int(math.ceil(x2)) + 10)
            iy2 = min(h, int(math.ceil(y2)) + 10)
            binary[iy1:iy2, ix1:ix2] = 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    best_label = None
    best_span = -1.0
    for label in range(1, count):
        x, y, bw, bh, area = map(int, stats[label])
        if area < 120 or area > 0.55 * gray.size:
            continue
        span = math.hypot(bw, bh)
        if span > best_span:
            best_span = span
            best_label = label

    if best_label is None or best_span < 35.0:
        return {'valid': False, 'reason': 'no black line'}

    mask = (labels == best_label).astype(np.uint8) * 255
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return {'valid': False, 'reason': 'too few line pixels'}

    # 按行/列中心抽样提取中心线点，兼顾速度与弯道精度
    cx_img, cy_img = (w - 1) / 2.0, (h - 1) / 2.0
    pts = np.column_stack((xs, ys)).astype(np.float64)
    # 下采样至最多 400 点，找距图像中心最近的局部邻域做 Huber 直线拟合
    if len(pts) > 400:
        idx = np.linspace(0, len(pts) - 1, 400, dtype=int)
        pts_sub = pts[idx]
    else:
        pts_sub = pts
    dists = np.hypot(pts_sub[:, 0] - cx_img, pts_sub[:, 1] - cy_img)
    closest_idx = int(np.argmin(dists))
    anchor = pts_sub[closest_idx]

    local_mask = np.hypot(pts_sub[:, 0] - anchor[0], pts_sub[:, 1] - anchor[1]) <= 65.0
    local_pts = pts_sub[local_mask]
    if len(local_pts) < 8:
        return {'valid': False, 'reason': 'insufficient local line points'}

    center = local_pts.mean(axis=0)
    tx, ty, _, _ = cv2.fitLine(local_pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
    t_norm = math.hypot(float(tx), float(ty))
    if not math.isfinite(t_norm) or t_norm < 1e-6:
        return {'valid': False, 'reason': 'invalid line tangent'}
    tangent = (float(tx) / t_norm, float(ty) / t_norm)
    # 约定显示符号向上（y <= 0），实际前进方向由状态机连续性决定
    if tangent[1] > 0 or (tangent[1] == 0 and tangent[0] < 0):
        tangent = (-tangent[0], -tangent[1])

    return {
        'valid': True,
        'reason': 'ok',
        'center': (float(center[0]), float(center[1])),
        'tangent': tangent,
        'span': float(best_span),
    }


@dataclass
class SimMissionConfig:
    target_digit: str = '7'
    takeoff_height: float = 1.5
    hover_seconds: float = 1.5
    forward_speed: float = 0.25
    line_kp: float = 0.35
    align_kp: float = 0.45
    yaw_kp: float = 0.8
    max_horizontal_speed: float = 0.45
    max_yaw_rate: float = 0.45
    line_confirm_count: int = 3
    target_confirm_count: int = 2
    brake_speed: float = 0.10
    brake_seconds: float = 0.5
    observe_seconds: float = 2.0
    observe_min_frames: int = 3
    target_jump_limit: float = 0.35
    align_error: float = 0.08
    align_seconds: float = 1.2
    align_min_frames: int = 3
    align_lost_seconds: float = 2.0
    vision_timeout: float = 0.6
    descent_speed: float = 0.15
    final_land_height: float = 0.40

    def validate(self):
        if not is_single_digit(self.target_digit):
            raise ValueError(f'target_digit must be a single digit string "0"-"9", got {self.target_digit!r}')


class SimMissionCore:
    """仿真任务核心状态机（与真机 mission_node 逻辑保持一致，不依赖 ROS）。"""

    def __init__(self, cfg: SimMissionConfig):
        cfg.validate()
        self.cfg = cfg
        self.state = 'TAKEOFF'
        self.entered = 0.0
        self.reason = 'climbing to target height'
        self.yaw_cmd = 0.0
        self.last_direction_ned = None
        self.line_count = 0
        self.target_count = 0
        self.observe_frames = 0
        self.observe_start = 0.0
        self.observe_last_seq = -1
        self.align_frames = 0
        self.align_last_seq = -1
        self.align_last_valid = -math.inf
        self.stable_since = None
        self.last_target_err_ned = None
        self.last_target_time = -math.inf
        self.last_obs_seq = -1
        self.landing_xy = None
        self.hold_xy = None

    def enter(self, state: str, now: float, reason: str, pos_xy=None):
        self.state = state
        self.entered = now
        self.reason = reason
        self.stable_since = None
        self.align_frames = 0
        self.align_last_seq = -1
        if state == 'HOVER':
            self.line_count = 0
            self.last_direction_ned = None
        elif state == 'FOLLOW':
            self.target_count = 0
            self.landing_xy = None
        elif state == 'BRAKE':
            self.hold_xy = pos_xy
        elif state == 'OBSERVE':
            self.observe_frames = 0
            self.observe_start = now
            self.observe_last_seq = -1
            self.hold_xy = pos_xy
        elif state == 'ALIGN':
            self.align_last_valid = now
            self.hold_xy = pos_xy
        elif state == 'DESCEND':
            self.landing_xy = pos_xy

    def _error_ned(self, center_xy, w, h, yaw):
        scale = min(w, h) / 2.0
        img_err = ((center_xy[0] - (w - 1) / 2.0) / scale, (center_xy[1] - (h - 1) / 2.0) / scale)
        body = image_to_body_frd(img_err, 0.0)
        return rotate_2d(body, yaw)

    def _hold_velocity(self, pos_ned, target_xy, vz):
        if target_xy is None:
            return (0.0, 0.0, vz)
        vn = max(-0.3, min(0.3, (target_xy[0] - pos_ned[0]) * 0.8))
        ve = max(-0.3, min(0.3, (target_xy[1] - pos_ned[1]) * 0.8))
        return (vn, ve, vz)

    def step(self, now: float, dt: float, pos_ned, vel_ned, yaw: float, origin_ned, vision_obs: Optional[dict]):
        """返回 (velocity_ned, yaw_cmd, should_land, land_reason)。"""
        north0, east0, down0 = origin_ned
        x, y, z = pos_ned
        vx, vy, vz_cur = vel_ned
        horiz_speed = math.hypot(vx, vy)
        target_down = down0 - self.cfg.takeoff_height
        vz_hold = max(-0.6, min(0.6, target_down - z))

        # 1. 处理最新视觉观测（按 seq 去重，防重复帧计数）
        obs_fresh = (
            vision_obs is not None
            and 0.0 <= now - vision_obs['stamp'] <= self.cfg.vision_timeout
        )
        new_obs = obs_fresh and vision_obs['seq'] > self.last_obs_seq
        line_err_ned = None
        line_tan_ned = None
        target_err_ned = None
        target_valid = False

        if obs_fresh:
            w, h = vision_obs['width'], vision_obs['height']
            # 解析指定数字二维码
            matching = [q for q in vision_obs['qrs'] if q['digit'] == self.cfg.target_digit]
            if len(matching) == 1:
                cand_err = self._error_ned(matching[0]['center'], w, h, yaw)
                jumped = False
                if self.last_target_err_ned is not None and (now - self.last_target_time) <= self.cfg.vision_timeout:
                    dist = math.hypot(cand_err[0] - self.last_target_err_ned[0], cand_err[1] - self.last_target_err_ned[1])
                    if dist > self.cfg.target_jump_limit:
                        jumped = True
                if jumped:
                    self.target_count = 0
                    self.observe_frames = 0
                    self.stable_since = None
                    self.align_frames = 0
                else:
                    target_err_ned = cand_err
                    target_valid = True
                    if new_obs:
                        self.last_target_err_ned = cand_err
                        self.last_target_time = now
                        if self.state == 'FOLLOW':
                            self.target_count += 1
                        elif self.state == 'OBSERVE' and vision_obs['stamp'] > self.observe_start and vision_obs['seq'] != self.observe_last_seq:
                            self.observe_frames += 1
                            self.observe_last_seq = vision_obs['seq']
                        elif self.state == 'ALIGN':
                            self.align_last_valid = now
            elif new_obs:
                # 无目标、错数字或同帧重复目标 -> 打断连续计数
                self.target_count = 0
                if self.state == 'OBSERVE':
                    self.observe_frames = 0

            # 解析黑线
            line = vision_obs['line']
            if line and line.get('valid'):
                line_err_ned = self._error_ned(line['center'], w, h, yaw)
                body_tan = image_to_body_frd(line['tangent'], 0.0)
                world_tan = rotate_2d(body_tan, yaw)
                if self.last_direction_ned is None:
                    sim = body_tan[0]
                    if abs(sim) >= 0.05:
                        line_tan_ned = world_tan if sim > 0 else (-world_tan[0], -world_tan[1])
                else:
                    sim = world_tan[0] * self.last_direction_ned[0] + world_tan[1] * self.last_direction_ned[1]
                    if abs(sim) >= 0.05:
                        line_tan_ned = world_tan if sim > 0 else (-world_tan[0], -world_tan[1])
                if line_tan_ned is not None and new_obs:
                    self.last_direction_ned = line_tan_ned
                    self.line_count += 1
            elif new_obs:
                self.line_count = 0

            if new_obs:
                self.last_obs_seq = vision_obs['seq']
        else:
            self.line_count = 0
            self.target_count = 0

        # 2. 状态机流转
        if self.state == 'TAKEOFF':
            if abs(target_down - z) <= 0.12 and horiz_speed <= 0.15:
                self.enter('HOVER', now, 'reached height; waiting for camera and line', (x, y))
            vn, ve, vz = self._hold_velocity(pos_ned, (north0, east0), vz_hold)
            return (vn, ve, vz), self.yaw_cmd, False, ''

        if self.state == 'HOVER':
            if now - self.entered >= self.cfg.hover_seconds and self.line_count >= self.cfg.line_confirm_count:
                self.enter('FOLLOW', now, 'line confirmed; start following')
            elif now - self.entered >= self.cfg.hover_seconds + 3.0 and obs_fresh and target_valid:
                # 兼容“识别练习场”等起飞即看到目标的场景
                self.enter('BRAKE', now, 'target visible on hover; braking to observe', (x, y))
            vn, ve, vz = self._hold_velocity(pos_ned, (north0, east0), vz_hold)
            return (vn, ve, vz), self.yaw_cmd, False, ''

        if self.state == 'FOLLOW':
            if self.target_count >= self.cfg.target_confirm_count:
                self.enter('BRAKE', now, f'candidate digit {self.cfg.target_digit} seen; braking', (x, y))
                return (0.0, 0.0, vz_hold), self.yaw_cmd, False, ''
            if line_tan_ned is None or line_err_ned is None or self.line_count < self.cfg.line_confirm_count:
                # 丢线立即悬停保持，绝不盲目前飞
                self.reason = 'line lost/unconfirmed; holding'
                return (0.0, 0.0, vz_hold), self.yaw_cmd, False, ''
            normal = (-line_tan_ned[1], line_tan_ned[0])
            lat_err = line_err_ned[0] * normal[0] + line_err_ned[1] * normal[1]
            vn_raw = self.cfg.forward_speed * line_tan_ned[0] + self.cfg.line_kp * lat_err * normal[0]
            ve_raw = self.cfg.forward_speed * line_tan_ned[1] + self.cfg.line_kp * lat_err * normal[1]
            vn, ve = clip_vec((vn_raw, ve_raw), self.cfg.max_horizontal_speed)
            desired_yaw = math.atan2(line_tan_ned[1], line_tan_ned[0])
            yaw_err = wrap_angle(desired_yaw - yaw)
            yaw_step = max(-self.cfg.max_yaw_rate, min(self.cfg.max_yaw_rate, self.cfg.yaw_kp * yaw_err)) * max(dt, 0.0)
            self.yaw_cmd = wrap_angle(yaw + yaw_step)
            self.reason = 'following line'
            return (vn, ve, vz_hold), self.yaw_cmd, False, ''

        if self.state == 'BRAKE':
            if horiz_speed <= self.cfg.brake_speed:
                if self.stable_since is None:
                    self.stable_since = now
                if now - self.stable_since >= self.cfg.brake_seconds:
                    self.enter('OBSERVE', now, f'settled; verifying digit {self.cfg.target_digit}', (x, y))
            else:
                self.stable_since = None
            return self._hold_velocity(pos_ned, self.hold_xy, vz_hold), self.yaw_cmd, False, ''

        if self.state == 'OBSERVE':
            if horiz_speed > self.cfg.brake_speed + 0.05:
                self.enter('BRAKE', now, 'drifted during observe; re-braking', (x, y))
                return (0.0, 0.0, vz_hold), self.yaw_cmd, False, ''
            if self.observe_frames >= self.cfg.observe_min_frames:
                self.enter('ALIGN', now, f'digit {self.cfg.target_digit} confirmed; aligning center', (x, y))
                return (0.0, 0.0, vz_hold), self.yaw_cmd, False, ''
            if now - self.entered >= self.cfg.observe_seconds:
                self.enter('FOLLOW', now, 'observe timeout; resume line following')
                return (0.0, 0.0, vz_hold), self.yaw_cmd, False, ''
            return self._hold_velocity(pos_ned, self.hold_xy, vz_hold), self.yaw_cmd, False, ''

        if self.state == 'ALIGN':
            if now - self.align_last_valid >= self.cfg.align_lost_seconds:
                self.enter('FOLLOW', now, 'target lost during align; resume line following')
                return (0.0, 0.0, vz_hold), self.yaw_cmd, False, ''
            if not target_valid or target_err_ned is None:
                self.stable_since = None
                self.align_frames = 0
                self.reason = 'align target temporarily missing; holding'
                return self._hold_velocity(pos_ned, self.hold_xy, vz_hold), self.yaw_cmd, False, ''

            err_norm = math.hypot(target_err_ned[0], target_err_ned[1])
            if err_norm <= self.cfg.align_error and horiz_speed <= self.cfg.brake_speed:
                if self.stable_since is None:
                    self.stable_since = now
                if vision_obs['seq'] != self.align_last_seq:
                    self.align_frames += 1
                    self.align_last_seq = vision_obs['seq']
                if now - self.stable_since >= self.cfg.align_seconds and self.align_frames >= self.cfg.align_min_frames:
                    self.enter('DESCEND', now, f'aligned on digit {self.cfg.target_digit}; descending', (x, y))
                    return (0.0, 0.0, self.cfg.descent_speed), self.yaw_cmd, False, ''
            else:
                self.stable_since = None
                self.align_frames = 0

            vn, ve = clip_vec((self.cfg.align_kp * target_err_ned[0], self.cfg.align_kp * target_err_ned[1]),
                              self.cfg.max_horizontal_speed)
            self.reason = f'aligning digit {self.cfg.target_digit} (err={err_norm:.3f})'
            return (vn, ve, vz_hold), self.yaw_cmd, False, ''

        if self.state == 'DESCEND':
            height = down0 - z
            if height <= self.cfg.final_land_height:
                return (0.0, 0.0, 0.0), self.yaw_cmd, True, f'已对准数字 {self.cfg.target_digit} 并降至 {height:.2f}m，请求 PX4 降落'
            vn, ve, _ = self._hold_velocity(pos_ned, self.landing_xy, self.cfg.descent_speed)
            return (vn, ve, self.cfg.descent_speed), self.yaw_cmd, False, ''

        return (0.0, 0.0, vz_hold), self.yaw_cmd, False, ''


def run_sim_node():
    """在 firefly-lab-v5.3.1 环境中启动 ROS 2 + PX4 SIH 仿真任务节点。"""
    here = Path(__file__).resolve().parent
    for extra in (here / 'runtime', here / 'runtime' / 'examples'):
        if extra.is_dir() and str(extra) not in sys.path:
            sys.path.insert(0, str(extra))

    from sensor_msgs.msg import Image
    from ros_contract import namespace, sensor_qos
    from velocity_offboard import VelocityDemo, main as velocity_main

    class FireflyLineAndDigitMission(VelocityDemo):
        """巡线 + 指定数字二维码降落仿真任务。"""
        horizontal_limit = 8.0
        mission_timeout_s = 120.0

        def __init__(self, args):
            super().__init__(args)
            self.cfg = SimMissionConfig(target_digit=TARGET_DIGIT, takeoff_height=args.height)
            self.core = SimMissionCore(self.cfg)
            self.last_fly_t = None
            self.last_logged_state = None

            self._frame_lock = threading.Lock()
            self._latest_raw = None
            self._obs_lock = threading.Lock()
            self._latest_obs = None
            self._obs_seq = 0
            self._stop_event = threading.Event()
            self._worker = threading.Thread(target=self._vision_loop, daemon=True)
            self._worker.start()

            cam_topic = namespace() + '/camera/image_raw'
            qos = sensor_qos()
            qos.depth = 1
            self.create_subscription(Image, cam_topic, self._on_image, qos)
            self.get_logger().info(
                f'仿真任务就绪：目标数字="{self.cfg.target_digit}"，高度={self.cfg.takeoff_height:.2f}m，相机={cam_topic}'
            )

        def _on_image(self, msg):
            if msg.encoding != 'bgr8' or min(msg.height, msg.width) < 16:
                return
            if msg.step < msg.width * 3 or len(msg.data) != msg.step * msg.height:
                return
            with self._frame_lock:
                self._latest_raw = (bytes(msg.data), msg.width, msg.height, msg.step, time.monotonic())

        def _vision_loop(self):
            cv2.setNumThreads(1)
            qr_detector = cv2.QRCodeDetector()
            while not self._stop_event.is_set():
                with self._frame_lock:
                    item = self._latest_raw
                    self._latest_raw = None
                if item is None:
                    time.sleep(0.01)
                    continue
                buf, w, h, step, stamp = item
                rows = np.frombuffer(buf, dtype=np.uint8).reshape(h, step)
                bgr = rows[:, :w * 3].reshape(h, w, 3)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                qrs = scan_qr_digits(gray, qr_detector)
                line = detect_sim_line(gray, qr_items=qrs)
                with self._obs_lock:
                    self._obs_seq += 1
                    self._latest_obs = {
                        'seq': self._obs_seq,
                        'stamp': stamp,
                        'width': w,
                        'height': h,
                        'qrs': qrs,
                        'line': line,
                    }

        def fly(self, p, now):
            dt = 0.05 if self.last_fly_t is None else max(0.0, min(0.2, now - self.last_fly_t))
            self.last_fly_t = now
            with self._obs_lock:
                obs = self._latest_obs
            yaw = float(p.heading) if math.isfinite(float(p.heading)) else 0.0
            vel, yaw_cmd, should_land, land_reason = self.core.step(
                now=now,
                dt=dt,
                pos_ned=(p.x, p.y, p.z),
                vel_ned=(p.vx, p.vy, p.vz),
                yaw=yaw,
                origin_ned=self.origin,
                vision_obs=obs,
            )
            if self.core.state != self.last_logged_state:
                self.last_logged_state = self.core.state
                self.get_logger().info(f'[状态切换] -> {self.core.state} ({self.core.reason})')
            if should_land:
                self._stop_event.set()
                self.land(land_reason)
                return
            self.stream(list(vel), yaw=yaw_cmd)

        def destroy_node(self):
            self._stop_event.set()
            super().destroy_node()

    return velocity_main(FireflyLineAndDigitMission)


if __name__ == '__main__':
    sys.exit(run_sim_node())
