"""Visual mission state machine, visual PI plus velocity damping, MAVROS adapter.

Default flight_enabled=True: execute the mission when readiness checks pass.
Explicit debug_mode=True computes body-frame commands without sending PX4 commands.
MAVROS imports are delayed; debug requires no MAVROS connection. Core logic can be tested without ROS, numpy or a flight
controller. Velocities/setpoints use local NED; image coordinates are right/down.
M20261211-10: default height is EKF local height relative to a frozen ground
origin; estimator flags are advisory. This is not terrain-following AGL control.
M20261215-02: optional analytic vertical velocity feedforward during TAKEOFF.
M20261215-03: hold position after armed/Offboard feedback before starting climb.
M20261215-04: bounded visual position integral; native PX4 position holds unchanged.
M20261216-03: two-stage target confirmation, observation fallback and ALIGN diagnostics.
M20261216-04: fixed XY landing after alignment; optional ALIGN target-loss fallback.
M20261216-05: EKF velocity damping only for visual line correction and ALIGN.
"""
import json
import math
import time
from dataclasses import dataclass, asdict, field
from typing import Optional


def rotate(vector, angle):
    x, y = vector
    c, s = math.cos(angle), math.sin(angle)
    return (c*x-s*y, s*x+c*y)


def norm(vector):
    return math.hypot(*vector)


def dot(a, b):
    return a[0]*b[0]+a[1]*b[1]


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def limited(vector, maximum):
    length = norm(vector)
    scale = min(1., maximum/max(length, 1e-12))
    return tuple(v*scale for v in vector)


def image_to_body(vector, camera_yaw_deg):
    """0deg: image up=body forward. +90deg: image up=body right."""
    return rotate((-vector[1], vector[0]), math.radians(camera_yaw_deg))


@dataclass(frozen=True)
class MissionConfig:
    target_letter: str = ''  # Must be explicitly specified as A/B/C/D at launch
    flight_enabled: bool = False  # Safe default: never arm/fly unless explicitly enabled
    debug_mode: bool = True  # Safe default: ground preview mode with zero PX4 output
    standby_mode: bool = False  # Pre-warmed STANDBY state; waits for /mission/trigger_takeoff before arming
    debug_output_rate: float = 5.0
    status_log_period: float = 2.0
    preview_mode: str = 'line'
    camera_yaw_deg: float = 0.0
    reference_offset_x_px: float = 0.0
    reference_offset_y_px: float = 0.0
    takeoff_height: float = 1.0  # desired estimated ground clearance, m
    takeoff_duration: float = 2.0
    takeoff_velocity_feedforward: bool = True
    takeoff_mode: str = 'position'  # 'position' (Plan A) or 'hybrid' (Plan B: vel climb out of blind zone then position)
    takeoff_vel_clear_height: float = 0.40  # hybrid mode handover height, m
    takeoff_vel_climb_speed: float = 0.30  # hybrid mode initial vertical climb speed, m/s
    pre_takeoff_seconds: float = 3.0
    height_source: str = 'local_ekf'
    altitude_timeout: float = 0.5
    auto_configure_altitude: bool = True
    altitude_rate: float = 20.0
    altitude_rate_retry_seconds: float = 2.0
    altitude_rate_response_timeout: float = 3.0
    min_agl: float = 0.0
    max_agl: float = 5.0
    landing_handover_timeout: float = 3.0
    hover_seconds: float = 3.0
    control_rate: float = 20.0
    line_ki: float = 0.03  # normalized image error / s -> m/s
    align_ki: float = 0.03
    line_kd: float = 0.20  # dimensionless velocity damping; experimental, 0 disables
    align_kd: float = 0.20
    integral_speed_limit: float = 0.05  # bound each integral velocity vector, m/s
    line_kp: float = 0.20
    forward_speed: float = 0.15
    align_kp: float = 0.20
    yaw_kp: float = 1.0
    max_horizontal_speed: float = 0.30
    max_yaw_rate: float = 0.50
    line_confirm_count: int = 3
    target_confirm_count: int = 2
    target_confidence: float = 0.8  # confirmation and alignment confidence
    candidate_confidence: float = 0.6
    observation_seconds: float = 2.0
    observation_min_frames: int = 5  # SVM multi-frame confirmation default
    target_jump_limit: float = 0.35
    alignment_error: float = 0.06
    alignment_seconds: float = 1.5
    align_lost_seconds: float = 2.0  # no new valid target; 0 disables fallback
    alignment_min_frames: int = 3
    stop_speed: float = 0.10
    brake_seconds: float = 0.5
    takeoff_tolerance: float = 0.20
    takeoff_vz_tolerance: float = 0.15
    vision_timeout: float = 0.5
    telemetry_timeout: float = 0.5
    status_timeout: float = 2.0
    estimator_flags_warning_only: bool = True
    future_stamp_tolerance: float = 0.10
    prestream_seconds: float = 1.5
    arming_timeout: float = 10.0
    takeoff_timeout: float = 20.0
    descent_mode: str = 'fixed_xy'  # legacy 'visual' is an alias for fixed_xy
    descent_speed: float = 0.10
    final_land_height: float = 0.4
    max_control_gap: float = 0.5
    command_interval: float = 1.0
    status_topic: str = '/mavros/state'
    position_topic: str = '/mavros/local_position/pose'
    velocity_topic: str = '/mavros/local_position/velocity_local'
    landed_topic: str = '/mavros/extended_state'
    estimator_topic: str = '/mavros/estimator_status'
    altitude_topic: str = '/mavros/altitude'
    message_interval_service: str = '/mavros/set_message_interval'
    setpoint_topic: str = '/mavros/setpoint_raw/local'
    mode_service: str = '/mavros/set_mode'
    arm_service: str = '/mavros/cmd/arming'
    statustext_topic: str = '/mavros/statustext/recv'

    def validate(self):
        if self.height_source not in ('local_ekf', 'agl'):
            raise ValueError('height_source must be local_ekf or agl')
        if self.target_letter not in ('A','B','C','D'):
            raise ValueError('target_letter must be A, B, C or D')
        if self.descent_mode not in ('fixed_xy','visual','px4_auto'):
            raise ValueError('descent_mode must be fixed_xy or px4_auto (visual is a legacy alias)')
        if self.preview_mode not in ('line','align'):
            raise ValueError('preview_mode must be line or align')
        if self.takeoff_mode not in ('position', 'hybrid'):
            raise ValueError('takeoff_mode must be position or hybrid')
        values=asdict(self)
        for name,value in values.items():
            if isinstance(value,(int,float)) and not isinstance(value,bool) and not math.isfinite(value):
                raise ValueError(f'{name} must be finite')
        for name in ('takeoff_height','control_rate','debug_output_rate','status_log_period','max_horizontal_speed','max_yaw_rate',
                     'alignment_error','stop_speed','takeoff_tolerance','takeoff_vz_tolerance',
                     'vision_timeout','telemetry_timeout','status_timeout','prestream_seconds','arming_timeout',
                     'takeoff_timeout','descent_speed','final_land_height','max_control_gap',
                     'command_interval','target_jump_limit','takeoff_duration','altitude_timeout',
                     'takeoff_vel_clear_height','takeoff_vel_climb_speed',
                     'max_agl','landing_handover_timeout','altitude_rate',
                     'altitude_rate_retry_seconds','altitude_rate_response_timeout','observation_seconds'):
            if values[name] <= 0:
                raise ValueError(f'{name} must be positive')
        for name in ('hover_seconds','line_kp','forward_speed','align_kp','yaw_kp',
                     'alignment_seconds','brake_seconds','future_stamp_tolerance','min_agl',
                     'pre_takeoff_seconds','line_ki','align_ki','line_kd','align_kd','integral_speed_limit','align_lost_seconds'):
            if values[name] < 0:
                raise ValueError(f'{name} must be nonnegative')
        for name in ('line_confirm_count','target_confirm_count','alignment_min_frames','observation_min_frames'):
            if not isinstance(values[name],int) or values[name] < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.control_rate < 5 or self.prestream_seconds < 1.0:
            raise ValueError('control_rate must be >=5Hz; prestream_seconds must be >=1s')
        if not 0 < self.target_confidence <= 1:
            raise ValueError('target_confidence must be in (0,1]')
        if not 0 < self.candidate_confidence <= self.target_confidence:
            raise ValueError('Require 0 < candidate_confidence <= target_confidence')
        if self.final_land_height >= self.takeoff_height:
            raise ValueError('final_land_height must be below takeoff_height')
        if not self.min_agl < self.final_land_height < self.takeoff_height <= self.max_agl:
            raise ValueError('Require min_agl < final_land_height < takeoff_height <= max_agl')
        if self.takeoff_duration >= self.takeoff_timeout:
            raise ValueError('takeoff_duration must be below takeoff_timeout')
        if self.takeoff_vel_clear_height >= self.takeoff_height:
            raise ValueError('takeoff_vel_clear_height must be below takeoff_height')


@dataclass
class Vehicle:
    x: float = 0.
    y: float = 0.
    z: float = 0.
    vx: float = 0.
    vy: float = 0.
    vz: float = 0.
    yaw: float = 0.
    estimate_valid: bool = False
    armed: bool = False
    offboard: bool = False
    auto_land: bool = False
    failsafe: bool = False
    preflight_ok: bool = True
    landed: bool = False
    position_received: float = -math.inf
    status_received: float = -math.inf
    landed_received: float = -math.inf
    reset_counters: tuple = (0,0,0)
    # Both numbers come from the SAME MAVLink ALTITUDE sample, not pose + range.
    altitude_local_up: float = 0.0
    agl: float = 0.0
    altitude_valid: bool = False
    altitude_received: float = -math.inf


@dataclass
class VisualSample:
    key: tuple
    received: float
    stamp: float
    error_ned: tuple
    tangent_ned: tuple = (0.,0.)
    point_px: tuple = (math.nan, math.nan)
    confidence: Optional[float] = None
    classifier: str = 'SVM'
    accepted: bool = True
    stamp_ns: int = 0


@dataclass
class Setpoint:
    kind: str = 'none'  # position / velocity_xy use z position; velocity_xyz is recovery only
    x: float = 0.
    y: float = 0.
    z: float = 0.
    vx: float = 0.
    vy: float = 0.
    vz: float = 0.
    yaw: float = 0.
    yaw_rate: float = 0.
    use_yaw_rate: bool = False
    use_vertical_velocity_feedforward: bool = False
    actions: list = field(default_factory=list)  # offboard, arm, land


class Mission:
    def __init__(self, config=None):
        self.cfg=config or MissionConfig()
        self.cfg.validate()
        self.vehicle=Vehicle()
        if self.cfg.standby_mode and self.cfg.flight_enabled and not self.cfg.debug_mode:
            self.state='STANDBY'
            self.reason='standing by for operator takeoff trigger'
        else:
            self.state='WAIT_READY'
            self.reason='waiting for PX4 and perception'
        self.entered=0.
        self.last_tick=None
        self.line=self.target=None
        self.last_direction=None
        self.line_input = dict(status='not_received', reason='line message not received',
                               received=None, stamp=None)
        self.line_input_counts = dict(accepted=0, rejected=0, ignored=0)
        self.line_count=self.target_count=0
        self.landing_xy = None
        self.landing_yaw = 0.0
        self.align_last_valid_received = -math.inf
        self.observation_frames = 0
        self.observation_last_key = None
        self.observation_start_ros = math.inf
        self.observation_start_ns = None
        self.target_input_reason = 'target message not received'
        self.last_line_key=self.last_target_key=None
        self.last_line_stamp=self.last_target_stamp=-math.inf
        self.last_line_ns = -1
        self.last_target_ns = -1
        self.last_accepted_target = None
        self.jump_candidate = None
        self.jump_streak = 0
        self.line_health=self.target_health=-math.inf
        self.home=self.hold=None
        self.z_hold=0.
        self.height_reference=0.
        self.takeoff_start_height=0.
        self.takeoff_started_at=0.
        self.takeoff_vel_cleared=True
        self.height_failure=None
        self.yaw_hold=0.
        self.hold_active=False
        self.stable_since=None
        self.alignment_frames=0
        self.alignment_last_key=None
        self.last_command=-math.inf
        self.reference_resets=None
        self.control_now = None
        self.pi_mode = None
        self.pi_time = None
        self.integral_velocity = (0.0, 0.0)

    def _metadata(self,payload,now,ros_now):
        width,height=int(payload['image_width']),int(payload['image_height'])
        if min(width,height)<2:
            raise ValueError('invalid image dimensions')
        stamp=payload['header']['stamp']
        sec,nanosec=int(stamp['sec']),int(stamp['nanosec'])
        if sec<0 or not 0<=nanosec<1000000000:
            raise ValueError('invalid image stamp')
        key=(sec,nanosec)
        stamp_ns=sec*1000000000+nanosec
        seconds=sec+nanosec*1e-9
        age=ros_now-seconds
        if stamp_ns<=0 or age>self.cfg.vision_timeout or age < -self.cfg.future_stamp_tolerance:
            raise ValueError(f'image age={age:.3f}s outside '
                             f'[-{self.cfg.future_stamp_tolerance:.3f}, '
                             f'{self.cfg.vision_timeout:.3f}]s')
        scale=min(width,height)/2.
        center=((width-1)/2+self.cfg.reference_offset_x_px,
                (height-1)/2+self.cfg.reference_offset_y_px)
        if not (0<=center[0]<width and 0<=center[1]<height):
            raise ValueError('image reference is outside the image')
        return key,seconds,stamp_ns,width,height,scale,center

    def _error(self,point,center,scale):
        if len(point)!=2 or not all(math.isfinite(float(v)) for v in point):
            raise ValueError('invalid image point')
        image=((float(point[0])-center[0])/scale,(float(point[1])-center[1])/scale)
        body=image_to_body(image,self.cfg.camera_yaw_deg)
        if self.cfg.debug_mode:
            return body
        return rotate(body,self.vehicle.yaw)

    def update_line(self,payload,now,ros_now):
        self.line_input = dict(status='processing', reason='', received=now, stamp=None)
        try:
            key,stamp,stamp_ns,w,h,scale,center=self._metadata(payload,now,ros_now)
            self.line_input['stamp'] = stamp
            if stamp_ns<=self.last_line_ns:
                self.line_input.update(status='ignored', reason='duplicate/out-of-order line image')
                self.line_input_counts['ignored'] += 1
                return
            self.last_line_key,self.last_line_stamp,self.last_line_ns=key,stamp,stamp_ns
            self.line_health=now
            if payload.get('valid') is not True:
                raise ValueError('line invalid')
            if not self.cfg.debug_mode and (
                not self.vehicle.estimate_valid or
                now-self.vehicle.position_received>self.cfg.telemetry_timeout
            ):
                raise ValueError('heading feedback unavailable')
            point=(float(payload['center_x']),float(payload['center_y']))
            if not (0<=point[0]<w and 0<=point[1]<h):
                raise ValueError('line point outside image')
            tangent=(float(payload['tangent_x']),float(payload['tangent_y']))
            length=norm(tangent)
            if not math.isfinite(length) or length<1e-6:
                raise ValueError('invalid line tangent')
            body=image_to_body(tuple(v/length for v in tangent),self.cfg.camera_yaw_deg)
            self.line_input['raw_tangent_body'] = body
            world=body if self.cfg.debug_mode else rotate(body,self.vehicle.yaw)
            if self.last_direction is None:
                similarity=body[0]
                if abs(similarity)<0.05:
                    raise ValueError('initial direction is perpendicular to heading')
            else:
                similarity=dot(world,self.last_direction)
                if abs(similarity)<0.50:
                    raise ValueError('direction discontinuity')
            chosen=world if similarity>0 else tuple(-v for v in world)
            if self.line is None or not self.fresh(self.line,now,ros_now):
                self.line_count=0
            self.line=VisualSample(
                key, now, stamp, self._error(point,center,scale), chosen,
                point_px=point, confidence=None, classifier='LINE', accepted=True, stamp_ns=stamp_ns
            )
            self.last_direction=chosen
            self.line_count+=1
            self.line_input.update(status='accepted', reason='line accepted')
            self.line_input_counts['accepted'] += 1
        except (KeyError,ValueError,TypeError,OverflowError) as exc:
            self.line=None
            self.line_count=0
            if self.pi_mode == 'line':
                self.reset_visual_integral()
            self.line_input.update(status='rejected', reason=str(exc))
            self.line_input_counts['rejected'] += 1

    def line_debug_report(self, now, ros_now):
        """Observe existing gates without refreshing samples or changing control."""
        report = dict(self.line_input)
        received, stamp = report.pop('received'), report.pop('stamp')
        report['last_message_age_s'] = None if received is None else now-received
        report['last_image_age_s'] = None if stamp is None else ros_now-stamp
        report['counts'] = dict(self.line_input_counts)
        report['fresh'] = self.fresh(self.line, now, ros_now)
        if self.line is not None:
            report['accepted_image_age_s'] = ros_now-self.line.stamp
            report['accepted_message_age_s'] = now-self.line.received
            if not report['fresh']:
                report['reason'] = ('accepted line expired: image_age='
                    f'{ros_now-self.line.stamp:.3f}s, '
                    f'receive_age={now-self.line.received:.3f}s, '
                    f'limit={self.cfg.vision_timeout:.3f}s')
        return report

    def reset_visual_integral(self):
        self.pi_mode = None
        self.pi_time = None
        self.integral_velocity = (0.0, 0.0)

    def visual_pi(self, mode, error, kp, ki, base=(0.0, 0.0), normal=None):
        """Integrate fresh held observations by elapsed control time, once per tick.

        Integral is a velocity contribution in the same axes as error. Project
        line memory onto the current normal so it cannot add forward motion.
        Conditional integration prevents growth against the horizontal limit.
        """
        now = self.control_now
        if mode != self.pi_mode:
            self.reset_visual_integral()
            self.pi_mode = mode
        dt = 0.0 if now is None or self.pi_time is None else now-self.pi_time
        self.pi_time = now
        if dt < 0.0 or dt > self.cfg.max_control_gap:
            self.integral_velocity = (0.0, 0.0)
            dt = 0.0
        old = self.integral_velocity
        if normal is not None:
            old = tuple(dot(old, normal)*v for v in normal)
        if ki == 0.0:
            old = (0.0, 0.0)
        candidate = limited(tuple(i+ki*e*dt for i, e in zip(old, error)),
                            self.cfg.integral_speed_limit)
        proposed = tuple(b+kp*e+i for b, e, i in zip(base, error, candidate))
        clipped = limited(proposed, self.cfg.max_horizontal_speed)
        excess = tuple(a-b for a, b in zip(proposed, clipped))
        self.integral_velocity = old if dot(error, excess) > 1e-12 else candidate
        return limited(tuple(b+kp*e+i for b, e, i in
                             zip(base, error, self.integral_velocity)),
                       self.cfg.max_horizontal_speed)

    def visual_feedback_velocity(self):
        """Fresh EKF horizontal velocity, in the same NED axes as flight errors.

        position_received is the adapter's MIN(pose, velocity) receive time.
        Debug intentionally has no FCU subscription; do not invent feedback.
        """
        v, now = self.vehicle, self.control_now
        if (self.cfg.debug_mode or now is None or not v.estimate_valid
                or not 0 <= now-v.position_received <= self.cfg.telemetry_timeout
                or not all(math.isfinite(value) for value in (v.vx, v.vy))):
            return (0.0, 0.0)
        return (v.vx, v.vy)

    def visual_velocity_damping(self, mode, normal=None):
        velocity = self.visual_feedback_velocity()
        if mode == 'line':
            if normal is None:
                raise ValueError('line damping requires the line normal')
            return tuple(-self.cfg.line_kd*dot(velocity, normal)*n for n in normal)
        if mode == 'align':
            return tuple(-self.cfg.align_kd*v for v in velocity)
        return (0.0, 0.0)

    def line_velocity_components(self):
        """Pre-limit components, in body axes in debug and NED in flight."""
        tangent = self.line.tangent_ned
        normal = (-tangent[1], tangent[0])
        error = dot(self.line.error_ned, normal)
        along = tuple(self.cfg.forward_speed*t for t in tangent)
        damping = self.visual_velocity_damping('line', normal)
        correction = tuple(self.cfg.line_kp*error*n+i+d
                           for n, i, d in zip(normal, self.integral_velocity, damping))
        return along, correction

    def _reset_target_tracking(self):
        self.target = None
        self.target_count = 0
        if self.state == 'OBSERVE':
            self.observation_frames = 0
            self.observation_last_key = None
        if self.pi_mode == 'align':
            self.reset_visual_integral()
        if self.state in ('ALIGN', 'DESCEND'):
            self.stable_since = None
            self.alignment_frames = 0
            self.alignment_last_key = None

    def update_target(self, payload, now, ros_now):
        try:
            key, stamp, stamp_ns, w, h, scale, center = self._metadata(payload, now, ros_now)
            if stamp_ns <= self.last_target_ns:
                return
            self.last_target_key, self.last_target_stamp, self.last_target_ns = key, stamp, stamp_ns
            if payload.get('status') not in ('ok', 'no_target'):
                raise ValueError('detector unavailable')
            self.target_health = now
            if payload.get('status') != 'ok' or payload.get('valid') is not True:
                raise ValueError('no target')
            if not self.cfg.debug_mode and (
                not self.vehicle.estimate_valid
                or now - self.vehicle.position_received > self.cfg.telemetry_timeout
            ):
                raise ValueError('heading feedback unavailable')

            threshold = (self.cfg.candidate_confidence
                         if self.state in ('FOLLOW', 'BRAKE', 'OBSERVE')
                         else self.cfg.target_confidence)
            svm_candidates = []
            prob_candidates = []
            for item in payload['detections']:
                if item.get('class_name') != self.cfg.target_letter:
                    continue
                raw_point = item.get('center_xy')
                if raw_point is None or len(raw_point) != 2:
                    continue
                point = (float(raw_point[0]), float(raw_point[1]))
                if not all(math.isfinite(v) for v in point) or not (0 <= point[0] < w and 0 <= point[1] < h):
                    continue
                raw_conf = item.get('confidence')
                classifier = str(item.get('classifier') or ('SVM' if raw_conf is None else 'FastestDet'))
                if classifier == 'SVM' or raw_conf is None:
                    if item.get('accepted') is not True or raw_conf is not None:
                        continue
                    error = self._error(point, center, scale)
                    svm_candidates.append((None, error, point, 'SVM', True))
                else:
                    confidence = float(raw_conf)
                    if not math.isfinite(confidence) or not threshold <= confidence <= 1.0:
                        continue
                    error = self._error(point, center, scale)
                    prob_candidates.append((confidence, error, point, classifier, True))

            if svm_candidates and prob_candidates:
                raise ValueError('mixed SVM and probabilistic detections in one frame')
            if svm_candidates:
                # SVM has no calibrated confidence: ambiguous duplicate target in one frame is rejected.
                if len(svm_candidates) != 1:
                    raise ValueError(f'ambiguous duplicate {self.cfg.target_letter} detections ({len(svm_candidates)})')
                candidates = svm_candidates
            elif prob_candidates:
                candidates = prob_candidates
            else:
                raise ValueError(f'no valid {self.cfg.target_letter} target in frame')

            # Anchor against the most recent fresh accepted target (including across a rejected jump frame).
            anchor = None
            if self.fresh(self.target, now, ros_now):
                anchor = self.target
            elif self.fresh(self.last_accepted_target, now, ros_now):
                anchor = self.last_accepted_target

            if anchor is not None:
                chosen = min(
                    candidates,
                    key=lambda item: norm(tuple(a - b for a, b in zip(item[1], anchor.error_ned))),
                )
                confidence, error, point, classifier, accepted = chosen
                distance = norm(tuple(a - b for a, b in zip(error, anchor.error_ned)))
                if distance > self.cfg.target_jump_limit:
                    # Reject jump frame: hold position (target=None), reset streaks/integrals,
                    # and require target_confirm_count consistent frames before adopting new location.
                    if self.jump_candidate is not None and norm(
                        tuple(a - b for a, b in zip(error, self.jump_candidate))
                    ) <= self.cfg.target_jump_limit:
                        self.jump_streak += 1
                    else:
                        self.jump_streak = 1
                    self.jump_candidate = error
                    if self.jump_streak < self.cfg.target_confirm_count:
                        self._reset_target_tracking()
                        self.target_input_reason = (
                            f'target jump rejected ({distance:.3f} > {self.cfg.target_jump_limit:.3f})'
                        )
                        return
                    # New location persisted across target_confirm_count consistent frames; re-acquire cleanly.
                    self.jump_candidate = None
                    self.jump_streak = 0
                    self._reset_target_tracking()
                else:
                    self.jump_candidate = None
                    self.jump_streak = 0
            else:
                if candidates[0][0] is None:
                    confidence, error, point, classifier, accepted = candidates[0]
                else:
                    confidence, error, point, classifier, accepted = max(candidates, key=lambda item: item[0])
                self.target_count = 0
                self.jump_candidate = None
                self.jump_streak = 0

            sample = VisualSample(
                key, now, stamp, error,
                point_px=point, confidence=confidence,
                classifier=classifier, accepted=accepted, stamp_ns=stamp_ns,
            )
            self.target = sample
            self.last_accepted_target = sample
            self.target_input_reason = 'accepted'
            if self.state == 'ALIGN':
                self.align_last_valid_received = now
            if self.state == 'FOLLOW':
                self.target_count += 1
            obs_ok = (
                (classifier == 'SVM' and accepted is True and confidence is None)
                or (confidence is not None and confidence >= self.cfg.target_confidence)
            )
            obs_after_start = (
                self.observation_start_ns is not None and stamp_ns > self.observation_start_ns
            )
            if (self.state == 'OBSERVE'
                    and 0 <= now - self.entered <= self.cfg.observation_seconds
                    and obs_after_start
                    and obs_ok
                    and key != self.observation_last_key):
                self.observation_frames += 1
                self.observation_last_key = key
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            self.target_input_reason = str(exc)
            self.jump_candidate = None
            self.jump_streak = 0
            self._reset_target_tracking()

    def fresh(self,sample,now,ros_now):
        return sample is not None and 0<=now-sample.received<=self.cfg.vision_timeout \
            and -self.cfg.future_stamp_tolerance<=ros_now-sample.stamp<=self.cfg.vision_timeout

    def vehicle_ready(self,now):
        v=self.vehicle
        return v.estimate_valid and all(math.isfinite(value) for value in
            (v.x,v.y,v.z,v.vx,v.vy,v.vz,v.yaw)) and \
            0<=now-v.position_received<=self.cfg.telemetry_timeout and \
            0<=now-v.status_received<=self.cfg.status_timeout

    def height_ready(self, now):
        v = self.vehicle
        minimum = (-self.cfg.max_agl if self.cfg.height_source == 'local_ekf'
                   else self.cfg.min_agl)
        return (v.altitude_valid
                and math.isfinite(v.agl) and math.isfinite(v.altitude_local_up)
                and minimum <= v.agl <= self.cfg.max_agl
                and 0 <= now-v.altitude_received <= self.cfg.altitude_timeout)

    def set_height_reference(self, height):
        """Local mode: z_sp = frozen_origin_down - relative_height_reference.

        Legacy fields agl/altitude_local_up carry relative height/local up in
        local_ekf mode. Their difference is the frozen origin, not terrain.
        In agl mode the same expression follows the paired ALTITUDE terrain.
        """
        self.height_reference = height
        self.z_hold = -self.vehicle.altitude_local_up + self.vehicle.agl - height

    def takeoff_reference(self, now):
        phase = max(0., min(1., (now-self.entered)/self.cfg.takeoff_duration))
        blend = phase**3 * (10. - 15.*phase + 6.*phase**2)
        return self.takeoff_start_height + (self.cfg.takeoff_height-self.takeoff_start_height)*blend

    def takeoff_reference_velocity_up(self, now):
        """Analytic height-reference derivative, m/s upward; zero outside climb."""
        phase = max(0., min(1., (now-self.entered)/self.cfg.takeoff_duration))
        return ((self.cfg.takeoff_height-self.takeoff_start_height)
                * 30.*phase**2*(1.-phase)**2/self.cfg.takeoff_duration)

    def takeoff_setpoint(self, now, capture=False):
        raw_ref = self.takeoff_reference(now)
        # Keep target height within +0.25m above current height and monotonically non-decreasing
        # so the 1.5-2s spool-up delay on the ground never builds a large jump error.
        lead_cap = min(self.cfg.takeoff_height, max(self.takeoff_start_height, self.vehicle.agl) + 0.25)
        bounded_ref = min(raw_ref, lead_cap)
        if not capture:
            bounded_ref = max(self.height_reference, bounded_ref)
        self.set_height_reference(bounded_ref)
        result = self.hold_setpoint(capture=capture)
        if self.cfg.takeoff_velocity_feedforward:
            result.use_vertical_velocity_feedforward = True
            result.vz = -self.takeoff_reference_velocity_up(now)  # NED down-positive.
        return result

    def height_report(self, now):
        valid = self.height_ready(now)
        age = now-self.vehicle.altitude_received
        local = self.cfg.height_source == 'local_ekf'
        return dict(valid=valid, source=(self.cfg.position_topic + '.pose.position.z'
                                        if local else self.cfg.altitude_topic + '.bottom_clearance'),
                    height_source=self.cfg.height_source,
                    age=age if math.isfinite(age) else None,
                    clearance=self.vehicle.agl if valid and not local else None,
                    relative_height=self.vehicle.agl if valid and local else None,
                    reference=self.height_reference,
                    error=self.height_reference-self.vehicle.agl if valid else None,
                    local_z_setpoint=self.z_hold if valid else None,
                    loss_reason=self.height_failure)

    def recover_height(self, now):
        """Bounded AUTO.LAND handover; never reuse a fixed local-z target."""
        v = self.vehicle
        if not 0 <= now-v.status_received <= self.cfg.status_timeout:
            return self.abort(now, 'height recovery: state stale; leave recovery to PX4/pilot')
        if not v.armed:
            if v.landed and 0 <= now-v.landed_received <= self.cfg.status_timeout:
                self.enter('DONE', now, 'height recovery: landed and disarmed')
                return Setpoint()
            return self.abort(now, 'height recovery: disarmed; do not re-arm')
        if v.auto_land:
            self.reason = 'height feedback lost; PX4 AUTO.LAND confirmed; no offboard output'
            return Setpoint()
        if not v.offboard or v.failsafe:
            return self.abort(now, 'height recovery: mode changed or failsafe; do not retake control')
        if now-self.entered >= self.cfg.landing_handover_timeout:
            return self.abort(now, 'height recovery: AUTO.LAND not confirmed before handover deadline')
        # If local estimates are unusable, send ONLY a landing service request.
        # A valid velocity estimate allows zero XYZ velocity while awaiting mode feedback.
        result = (Setpoint(kind='velocity_xyz', yaw=self.yaw_hold)
                  if self.vehicle_ready(now) else Setpoint())
        if now-self.last_command >= self.cfg.command_interval:
            result.actions = ['land']
            self.last_command = now
        return result

    def enter(self,state,now,reason):
        self.reset_visual_integral()
        self.state,self.entered,self.reason=state,now,reason
        self.stable_since=None
        self.alignment_frames=0
        self.alignment_last_key=None
        self.hold_active=False
        if state=='HOVER':
            self.line_count=0
            self.line=None
            self.last_direction=None
        if state=='FOLLOW':
            self.target_count=0
            self.landing_xy = None
        if state == 'ALIGN':
            self.align_last_valid_received = now
        if state in ('DESCEND', 'AUTO_LAND') and self.landing_xy is None:
            self.landing_xy = (self.vehicle.x, self.vehicle.y)
            self.landing_yaw = self.vehicle.yaw
        if state == 'OBSERVE':
            self.observation_frames = 0
            self.observation_last_key = None
            self.observation_start_ns = None
        if state in ('FOLLOW', 'HOVER', 'BRAKE'):
            self.jump_candidate = None
            self.jump_streak = 0
        if state in ('BRAKE','OBSERVE','ALIGN'):
            self.hold=(self.vehicle.x,self.vehicle.y)
            self.yaw_hold=self.vehicle.yaw
        if state in ('AUTO_LAND', 'RECOVERY_LAND'):
            self.last_command=-math.inf

    def abort(self,now,reason):
        self.enter('ABORT',now,reason)
        return Setpoint()

    def trigger_takeoff(self, now):
        if self.state != 'STANDBY':
            return False, f'cannot trigger takeoff from state {self.state}'
        self.last_tick = now
        self.enter('WAIT_READY', now, 'operator triggered takeoff; running readiness checks')
        return True, 'takeoff triggered'

    def capture_home(self):
        v=self.vehicle
        self.home=(v.x,v.y,v.z)
        self.hold=(v.x,v.y)
        self.set_height_reference(v.agl)
        self.yaw_hold=v.yaw
        self.reference_resets=v.reset_counters

    def hold_setpoint(self,capture=False):
        self.reset_visual_integral()
        if capture or not self.hold_active:
            self.hold=(self.vehicle.x,self.vehicle.y)
            if self.state=='FOLLOW':
                self.yaw_hold=self.vehicle.yaw
            self.hold_active=True
        return Setpoint(kind='position',x=self.hold[0],y=self.hold[1],z=self.z_hold,yaw=self.yaw_hold)

    def locked_landing_setpoint(self):
        """Native PX4 horizontal position hold, with the existing vertical reference."""
        if self.landing_xy is None:
            raise RuntimeError('landing position has not been captured')
        return Setpoint(kind='position', x=self.landing_xy[0], y=self.landing_xy[1],
                        z=self.z_hold, yaw=self.landing_yaw)

    def line_setpoint(self):
        tangent=self.line.tangent_ned
        normal=(-tangent[1],tangent[0])
        error=dot(self.line.error_ned,normal)
        heading = 0.0 if self.cfg.debug_mode else self.vehicle.yaw
        yaw_error=wrap(math.atan2(tangent[1],tangent[0])-heading)
        damping = self.visual_velocity_damping('line', normal)
        velocity=self.visual_pi(
            'line', tuple(error*n for n in normal), self.cfg.line_kp,
            self.cfg.line_ki, tuple(self.cfg.forward_speed*t+d for t, d in zip(tangent, damping)),
            normal=normal)
        yaw_rate=max(-self.cfg.max_yaw_rate,min(self.cfg.max_yaw_rate,self.cfg.yaw_kp*yaw_error))
        return Setpoint(kind='velocity_xy',z=self.z_hold,vx=velocity[0],vy=velocity[1],
                        use_yaw_rate=True,yaw_rate=yaw_rate)

    def alignment_target_usable(self, now, ros_now):
        if not self.fresh(self.target, now, ros_now):
            return False
        if self.target.classifier == 'SVM' and self.target.confidence is None:
            return self.target.accepted is True
        return (self.target.confidence is not None
                and self.target.confidence >= self.cfg.target_confidence)

    def landing_progress(self, now, ros_now):
        blockers = []
        elapsed = 0.0 if self.stable_since is None else max(0.0, now-self.stable_since)
        speed = math.hypot(self.vehicle.vx, self.vehicle.vy)
        if not self.fresh(self.target, now, ros_now):
            if self.target is None:
                blockers.append('target invalid: ' + self.target_input_reason)
            else:
                blockers.append(f'target timeout: receive_age={now-self.target.received:.2f}s; '
                                f'image_age={ros_now-self.target.stamp:.2f}s; '
                                f'limit={self.cfg.vision_timeout:.2f}s')
        elif self.target.classifier == 'SVM' and self.target.confidence is None:
            if self.target.accepted is not True:
                blockers.append('SVM target not accepted')
        elif self.target.confidence is None or self.target.confidence < self.cfg.target_confidence:
            conf_text = 'none' if self.target.confidence is None else f'{self.target.confidence:.2f}'
            blockers.append(f'confidence {conf_text} < {self.cfg.target_confidence:.2f}')
        if self.alignment_target_usable(now, ros_now) and norm(self.target.error_ned) > self.cfg.alignment_error:
            blockers.append(f'center_error {norm(self.target.error_ned):.3f} > {self.cfg.alignment_error:.3f}')
        if speed > self.cfg.stop_speed:
            blockers.append(f'horizontal_speed {speed:.3f} > {self.cfg.stop_speed:.3f} m/s')
        if elapsed < self.cfg.alignment_seconds:
            blockers.append('stable duration not reached')
        if self.alignment_frames < self.cfg.alignment_min_frames:
            blockers.append('not enough distinct aligned frames')
        return dict(blockers=blockers, stable_seconds=elapsed,
                    required_seconds=self.cfg.alignment_seconds,
                    frames=self.alignment_frames, required_frames=self.cfg.alignment_min_frames)

    def landing_progress_lines(self, now, ros_now):
        if self.state == 'OBSERVE':
            mode_label = (
                'SVM multi-frame consistency'
                if self.target is not None and self.target.classifier == 'SVM'
                else f'confidence >= {self.cfg.target_confidence:.2f} or SVM'
            )
            return [f'  OBSERVE ({mode_label}): '
                    f'new_frames={self.observation_frames}/{self.cfg.observation_min_frames}; '
                    f'remaining={max(0.0, self.cfg.observation_seconds-(now-self.entered)):.2f}s']
        if self.state != 'ALIGN':
            return []
        progress = self.landing_progress(now, ros_now)
        fallback = ([] if self.cfg.align_lost_seconds == 0 else
                    [f'  ALIGN_TARGET_LOSS: {max(0.0, now-self.align_last_valid_received):.2f}/'
                     f'{self.cfg.align_lost_seconds:.2f}s without a new valid target; then FOLLOW'])
        return (fallback + ['  LANDING_BLOCKER: ' + reason for reason in progress['blockers']]
                + [f'  ALIGN_PROGRESS: stable={progress["stable_seconds"]:.2f}/'
                   f'{progress["required_seconds"]:.2f}s; '
                   f'new_frames={progress["frames"]}/{progress["required_frames"]}'])

    def target_setpoint(self):
        velocity=self.visual_pi('align', self.target.error_ned,
                                self.cfg.align_kp, self.cfg.align_ki,
                                base=self.visual_velocity_damping('align'))
        return Setpoint(kind='velocity_xy',z=self.z_hold,vx=velocity[0],vy=velocity[1],yaw=self.yaw_hold)

    def preview(self,now,ros_now):
        """Ground inspection: compute body-frame commands without PX4 control."""
        self.control_now = now
        self.state='PREVIEW'
        if self.cfg.debug_mode:
            if self.fresh(self.target,now,ros_now):
                self.reason='debug: landing alignment has priority'
                return self.target_setpoint()
            if self.fresh(self.line,now,ros_now):
                self.reason='debug: following line'
                return self.line_setpoint()
            self.reset_visual_integral()
            self.reason='debug: ' + self.line_debug_report(now,ros_now)['reason']
            return Setpoint()
        if not self.vehicle_ready(now):
            self.reason='preview: waiting for PX4 estimates/status'
            return Setpoint()
        self.z_hold=self.vehicle.z
        self.yaw_hold=self.vehicle.yaw
        if self.cfg.preview_mode=='line':
            if self.fresh(self.line,now,ros_now):
                self.reason='preview line control only; no PX4 commands'
                return self.line_setpoint()
        elif self.fresh(self.target,now,ros_now):
            self.reason='preview alignment only; no PX4 commands'
            return self.target_setpoint()
        self.reason='preview: waiting for selected perception'
        return Setpoint()

    def tick(self, now, ros_now, ros_now_ns=None):
        self.control_now = now
        if self.state in ('ABORT','DONE'):
            return Setpoint()
        if self.state == 'STANDBY':
            self.last_tick = now
            self.reason = 'standing by for operator takeoff trigger'
            return Setpoint()
        if self.last_tick is not None and (now<self.last_tick or now-self.last_tick>self.cfg.max_control_gap) \
                and self.state not in ('WAIT_READY','PRESTREAM'):
            return self.abort(now,'control timer gap; leave recovery to PX4/pilot')
        dt=0. if self.last_tick is None else max(0.,now-self.last_tick)
        self.last_tick=now
        v=self.vehicle
        if self.state == 'RECOVERY_LAND':
            return self.recover_height(now)
        # Confirmed PX4 landing no longer needs an Offboard height reference.
        landing_owned_by_px4 = self.state == 'AUTO_LAND' and (v.auto_land or not v.armed)
        if not landing_owned_by_px4 and not self.height_ready(now):
            if self.state in ('WAIT_READY', 'PRESTREAM'):
                self.enter('WAIT_READY', now, 'waiting for height input: ' + self.cfg.height_source)
                return Setpoint()
            if self.state == 'ARMING' and not v.armed:
                return self.abort(now, 'height unavailable during arming; no automatic retry')
            if self.state == 'ARMING' and not v.offboard:
                return self.abort(now, 'height unavailable and OFFBOARD inactive; do not retake control')
            self.height_failure = 'height feedback invalid or stale: ' + self.cfg.height_source
            self.enter('RECOVERY_LAND', now, self.height_failure)
            return self.recover_height(now)
        if not landing_owned_by_px4:
            self.set_height_reference(self.height_reference)
        if self.state=='WAIT_READY':
            if not self.vehicle_ready(now):
                self.reason='waiting for fresh valid PX4 position/velocity/status'
                return Setpoint()
            if v.armed or v.failsafe or not v.preflight_ok:
                self.reason='waiting for disarmed, preflight-ready vehicle'
                return Setpoint()
            if not v.landed or not 0<=now-v.landed_received<=self.cfg.status_timeout:
                self.reason='waiting for fresh PX4 landed confirmation'
                return Setpoint()
            if v.agl >= self.cfg.takeoff_height-self.cfg.takeoff_tolerance:
                self.reason='ground clearance already near/above takeoff target; check height source'
                return Setpoint()
            if max(now-self.line_health,now-self.target_health)>self.cfg.vision_timeout:
                self.reason='waiting for healthy perception streams'
                return Setpoint()
            self.capture_home()
            self.enter('PRESTREAM',now,'streaming hold setpoints before arming')
        elif not self.vehicle_ready(now):
            if self.state=='PRESTREAM':
                self.enter('WAIT_READY',now,'telemetry unavailable')
                return Setpoint()
            return self.abort(now,'PX4 telemetry/estimate unavailable')
        if self.state=='AUTO_LAND' and not v.armed:
            if v.landed and 0<=now-v.landed_received<=self.cfg.status_timeout:
                self.enter('DONE',now,'PX4 confirms landed and disarmed')
            else:
                return self.abort(now,'disarmed without fresh touchdown confirmation')
            return Setpoint()
        if self.state not in ('WAIT_READY','PRESTREAM','ARMING'):
            if v.failsafe:
                return self.abort(now,'PX4 failsafe active')
            if self.state!='AUTO_LAND' and (not v.armed or not v.offboard):
                return self.abort(now,'disarmed or offboard exited; do not retake control')
            if v.reset_counters!=self.reference_resets:
                return self.abort(now,'PX4 estimator reference reset')
        ground_sp = (
            Setpoint(kind='velocity_xyz',vx=0.0,vy=0.0,vz=0.0,yaw=self.yaw_hold,use_yaw_rate=False)
            if self.cfg.takeoff_mode == 'hybrid'
            else None
        )
        if self.state=='PRESTREAM':
            self.capture_home()
            if v.armed or v.failsafe:
                return self.abort(now,'vehicle state changed during prestream')
            if now-self.entered>=self.cfg.prestream_seconds:
                self.enter('ARMING',now,'request offboard and arm; wait for feedback')
                self.last_command=-math.inf
            else:
                return ground_sp if ground_sp is not None else self.hold_setpoint(capture=True)
        if self.state=='ARMING':
            self.capture_home()
            result=ground_sp if ground_sp is not None else self.hold_setpoint(capture=True)
            if v.armed and v.offboard:
                self.capture_home()
                if v.agl >= self.cfg.takeoff_height-self.cfg.takeoff_tolerance:
                    return self.abort(now, 'ground clearance already near/above takeoff target; check height source')
                self.enter('ARMED_HOLD',now,'armed and OFFBOARD confirmed; hold before climb')
                if self.cfg.pre_takeoff_seconds > 0.0:
                    return ground_sp if ground_sp is not None else self.hold_setpoint(capture=True)
            if v.armed and not v.offboard:
                return self.abort(now,'armed but offboard is not active')
            if self.state == 'ARMING' and (v.failsafe or now-self.entered>self.cfg.arming_timeout):
                return self.abort(now,'arming/offboard request not confirmed')
            if self.state == 'ARMING' and now-self.last_command>=self.cfg.command_interval:
                result.actions=['arm'] if v.offboard else ['offboard']
                self.last_command=now
            if self.state == 'ARMING':
                return result
        if self.state=='ARMED_HOLD':
            self.capture_home()
            if now-self.entered < self.cfg.pre_takeoff_seconds:
                return ground_sp if ground_sp is not None else self.hold_setpoint(capture=True)
            if v.agl >= self.cfg.takeoff_height-self.cfg.takeoff_tolerance:
                return self.abort(now, 'ground clearance already near/above takeoff target; check height source')
            self.takeoff_start_height=v.agl
            self.takeoff_started_at=now
            self.capture_home()
            if self.cfg.takeoff_mode == 'hybrid' and v.agl < self.cfg.takeoff_vel_clear_height:
                self.takeoff_vel_cleared=False
                self.enter('TAKEOFF',now,'hybrid takeoff phase 1: locked-yaw velocity climb out of blind zone')
                return Setpoint(
                    kind='velocity_xyz', vx=0.0, vy=0.0,
                    vz=-self.cfg.takeoff_vel_climb_speed,
                    yaw=self.yaw_hold, use_yaw_rate=False,
                )
            self.takeoff_vel_cleared=True
            self.enter('TAKEOFF',now,'smooth climb; height source=' + self.cfg.height_source)
            return self.takeoff_setpoint(now, capture=True)
        if self.state=='TAKEOFF':
            if now-self.takeoff_started_at>self.cfg.takeoff_timeout:
                self.set_height_reference(v.agl)
                self.enter('AUTO_LAND',now,'takeoff timeout; request PX4 landing')
                return self.hold_setpoint()
            if self.cfg.takeoff_mode == 'hybrid' and not self.takeoff_vel_cleared:
                if v.agl >= self.cfg.takeoff_vel_clear_height:
                    self.takeoff_vel_cleared=True
                    self.takeoff_start_height=v.agl
                    self.entered=now
                    self.capture_home()
                    self.reason='hybrid takeoff phase 2: smooth position climb to target height'
                    return self.takeoff_setpoint(now, capture=True)
                return Setpoint(
                    kind='velocity_xyz', vx=0.0, vy=0.0,
                    vz=-self.cfg.takeoff_vel_climb_speed,
                    yaw=self.yaw_hold, use_yaw_rate=False,
                )
            if now-self.entered>=self.cfg.takeoff_duration \
                    and abs(v.agl-self.cfg.takeoff_height)<=self.cfg.takeoff_tolerance \
                    and abs(v.vz)<=self.cfg.takeoff_vz_tolerance and math.hypot(v.vx,v.vy)<=self.cfg.stop_speed:
                self.set_height_reference(self.cfg.takeoff_height)
                self.enter('HOVER',now,'hover and wait for fresh line direction')
            return self.takeoff_setpoint(now) if self.state=='TAKEOFF' else self.hold_setpoint()
        if self.state=='HOVER':
            at_height=abs(v.agl-self.height_reference)<=self.cfg.takeoff_tolerance \
                and abs(v.vz)<=self.cfg.takeoff_vz_tolerance and math.hypot(v.vx,v.vy)<=self.cfg.stop_speed
            if not at_height:
                self.stable_since=None
            elif self.stable_since is None:
                self.stable_since=now
            if self.stable_since is not None and now-self.stable_since>=self.cfg.hover_seconds \
                    and self.fresh(self.line,now,ros_now) and self.line_count>=self.cfg.line_confirm_count:
                self.enter('FOLLOW',now,'follow selected line direction')
            else:
                return self.hold_setpoint()
        if self.state=='FOLLOW':
            if not self.fresh(self.target,now,ros_now):
                self.target_count=0
            if self.target_count>=self.cfg.target_confirm_count:
                self.enter('BRAKE',now,'candidate target detected; stop line following')
                return self.hold_setpoint(capture=True)
            if not self.fresh(self.line,now,ros_now) or self.line_count<self.cfg.line_confirm_count:
                if not self.fresh(self.line,now,ros_now):
                    self.line_count=0
                self.reason='line missing/stale; hold until new confirmed observations'
                return self.hold_setpoint()
            self.hold_active=False
            self.reason='following line'
            return self.line_setpoint()
        if self.state=='BRAKE':
            if math.hypot(v.vx,v.vy)<=self.cfg.stop_speed:
                if self.stable_since is None:self.stable_since=now
                if now-self.stable_since>=self.cfg.brake_seconds:
                    self.enter('OBSERVE',now,'stopped; observe confirmed target')
                    self.observation_start_ros = ros_now
                    self.observation_start_ns = (
                        int(ros_now_ns) if ros_now_ns is not None
                        else int(round(ros_now * 1000000000))
                    )
            else:
                self.stable_since=None
            return self.hold_setpoint()
        if self.state == 'OBSERVE':
            if math.hypot(v.vx, v.vy) > self.cfg.stop_speed:
                self.enter('BRAKE', now, 'vehicle moving; settle before restarting observation')
                return self.hold_setpoint(capture=True)
            if self.observation_frames >= self.cfg.observation_min_frames:
                self.enter('ALIGN', now, 'high-confidence target confirmed; align specified target')
                return self.hold_setpoint()
            if now-self.entered >= self.cfg.observation_seconds:
                self.enter('FOLLOW', now, 'observation expired; resume line following')
                return self.hold_setpoint()
            self.reason = 'observing specified target; hold position and height'
            return self.hold_setpoint()
        if self.state=='ALIGN':
            if (self.cfg.align_lost_seconds > 0
                    and now-self.align_last_valid_received >= self.cfg.align_lost_seconds):
                self.enter('FOLLOW', now, 'alignment target lost; resume line following')
                return self.hold_setpoint(capture=True)
            if not self.alignment_target_usable(now, ros_now):
                self.stable_since=None
                self.alignment_frames=0
                self.alignment_last_key=None
                self.reason='target missing/stale; hold position and height'
                return self.hold_setpoint()
            self.hold_active=False
            within=norm(self.target.error_ned)<=self.cfg.alignment_error \
                and math.hypot(v.vx,v.vy)<=self.cfg.stop_speed
            if within:
                if self.stable_since is None:
                    self.stable_since=now
                if self.target.key!=self.alignment_last_key:
                    self.alignment_frames+=1
                    self.alignment_last_key=self.target.key
                if now-self.stable_since>=self.cfg.alignment_seconds \
                        and self.alignment_frames>=self.cfg.alignment_min_frames:
                    next_state='AUTO_LAND' if self.cfg.descent_mode=='px4_auto' else 'DESCEND'
                    self.enter(next_state,now,'alignment stable; lock horizontal position and begin landing')
                    return self.locked_landing_setpoint()
            else:
                self.stable_since=None
                self.alignment_frames=0
                self.alignment_last_key=None
            self.reason='aligning target'
            return self.target_setpoint()
        if self.state=='DESCEND':
            # Commit to the aligned EKF position; image loss does not redirect landing.
            height=v.agl
            if height<=self.cfg.final_land_height:
                self.set_height_reference(v.agl)
                self.enter('AUTO_LAND',now,'final height reached; PX4 completes touchdown')
                return self.locked_landing_setpoint()
            self.set_height_reference(max(self.height_reference-self.cfg.descent_speed*dt,
                                          self.cfg.final_land_height))
            return self.locked_landing_setpoint()
        if self.state=='AUTO_LAND':
            if v.auto_land:
                self.reason='PX4 landing mode confirmed; stop offboard stream'
                return Setpoint()
            if not v.offboard:
                return self.abort(now,'other mode selected during landing; do not retake control')
            result=self.locked_landing_setpoint()
            if now-self.last_command>=self.cfg.command_interval:
                result.actions=['land']
                self.last_command=now
            return result
        return self.hold_setpoint()



def ned_to_enu(vector):
    """Convert local NED position/velocity to MAVROS local ENU (SI units)."""
    north, east, down = vector
    return (east, north, -down)


def ned_yaw_to_enu(yaw_ned):
    return wrap(math.pi / 2.0 - yaw_ned)


def mavros_target_fields(setpoint):
    """MAVROS input is ENU, even though coordinate_frame says LOCAL_NED.

    The setpoint_raw plugin converts these values back to NED before MAVLink.
    Mask values match mavros_msgs/PositionTarget. Ignore fields by mask, not NaN.
    """
    if setpoint.kind not in ('position', 'velocity_xy', 'velocity_xyz'):
        raise ValueError('No active setpoint to publish')
    ignore_acceleration = 64 | 128 | 256
    if setpoint.kind == 'position':
        # Use only vertical feedforward when requested; keep VX and VY ignored.
        mask = ignore_acceleration | 8 | 16
        if not setpoint.use_vertical_velocity_feedforward:
            mask |= 32
        position_enu = ned_to_enu((setpoint.x, setpoint.y, setpoint.z))
        velocity_enu = ((0.0, 0.0, -setpoint.vz)
                        if setpoint.use_vertical_velocity_feedforward else (0.0, 0.0, 0.0))
    elif setpoint.kind == 'velocity_xy':
        # Keep dynamic AGL-derived LOCAL Z position; use LOCAL X/Y velocity.
        mask = ignore_acceleration | 1 | 2 | 32
        position_enu = (0.0, 0.0, -setpoint.z)
        velocity_enu = ned_to_enu((setpoint.vx, setpoint.vy, 0.0))
    else:
        mask = ignore_acceleration | 1 | 2 | 4  # IGNORE position, use XYZ velocity
        position_enu = (0.0, 0.0, 0.0)
        velocity_enu = ned_to_enu((setpoint.vx, setpoint.vy, setpoint.vz))
    if setpoint.use_yaw_rate:
        mask |= 1024  # IGNORE_YAW
        yaw_enu = 0.0
        yaw_rate_enu = -setpoint.yaw_rate
    else:
        mask |= 2048  # IGNORE_YAW_RATE
        yaw_enu = ned_yaw_to_enu(setpoint.yaw)
        yaw_rate_enu = 0.0
    return dict(coordinate_frame=1, type_mask=mask, position=position_enu,
                velocity=velocity_enu, yaw=yaw_enu, yaw_rate=yaw_rate_enu)


class MavrosTelemetry:
    """Combine separate MAVROS streams into the unchanged internal NED vehicle.

    No PX4 reset counters are supplied by these MAVROS messages. The inherited
    reset-counter check therefore cannot detect all estimator origin/yaw resets.
    """

    def __init__(self, vehicle, config):
        self.vehicle = vehicle
        self.cfg = config
        self.connected = False
        self.estimator_valid = False
        self.received = {name: -math.inf for name in ('pose', 'velocity', 'estimator')}
        self.last_stamp = {}
        # Fixed-size observations only; none of these values enable flight.
        self.input_diagnostics = {
            name: dict(raw_received=None, raw_stamp=None, last_result='not received',
                       rejection_count=0, last_rejection=None, last_rejected_at=None)
            for name in ('pose', 'velocity', 'estimator', 'state', 'landed', 'altitude')
        }
        self.estimator_flags = {}
        self.local_height_origin_up = None
        self.mode = 'UNKNOWN'
        self.system_status = None
        self.landed_state = None

    def record_rejection(self, name, reason, now):
        observation = self.input_diagnostics[name]
        observation['last_result'] = reason
        observation['last_rejection'] = reason
        observation['last_rejected_at'] = now
        observation['rejection_count'] += 1

    def accept_header(self, name, message, now, ros_now, timeout):
        observation = self.input_diagnostics[name]
        observation['raw_received'] = now
        observation['raw_stamp'] = None
        try:
            stamp = message.header.stamp
            seconds = int(stamp.sec) + int(stamp.nanosec) * 1e-9
            age = ros_now - seconds
            observation['raw_stamp'] = seconds if math.isfinite(seconds) else None
            if not math.isfinite(seconds) or seconds <= self.last_stamp.get(name, -math.inf):
                if not math.isfinite(seconds):
                    reason = 'header timestamp is not finite'
                elif seconds == self.last_stamp.get(name):
                    reason = 'header timestamp repeated'
                else:
                    reason = 'header timestamp went backwards'
                self.record_rejection(name, reason, now)
                return False
            if seconds <= 0 or not -self.cfg.future_stamp_tolerance <= age <= timeout:
                if seconds <= 0:
                    reason = 'header timestamp is zero or negative'
                elif age < -self.cfg.future_stamp_tolerance:
                    reason = 'header timestamp is in the future'
                else:
                    reason = 'header timestamp is too old'
                self.record_rejection(name, reason, now)
                return False
            self.last_stamp[name] = seconds
            self.received[name] = now
            observation['last_result'] = 'accepted'
            return True
        except (AttributeError, TypeError, ValueError, OverflowError):
            self.record_rejection(name, 'header timestamp is malformed or missing', now)
            return False

    def update_state(self, message, now, ros_now):
        if not self.accept_header('state', message, now, ros_now, self.cfg.status_timeout):
            return
        v = self.vehicle
        self.connected = bool(message.connected)
        v.armed = bool(message.armed)
        self.mode = str(message.mode)
        v.offboard = message.mode == 'OFFBOARD'
        v.auto_land = message.mode == 'AUTO.LAND'
        # MAV_STATE CRITICAL/EMERGENCY/FLIGHT_TERMINATION, not PX4 failsafe bool.
        v.failsafe = int(message.system_status) in (5, 6, 8)
        # A readiness approximation, NOT the original PX4 pre_flight_checks_pass.
        # Actual PX4 arming checks still decide whether CommandBool succeeds.
        v.preflight_ok = self.connected and int(message.system_status) in (3, 4)
        v.status_received = now
        self.system_status = int(message.system_status)

    def update_pose(self, message, now, ros_now):
        if not self.accept_header('pose', message, now, ros_now, self.cfg.telemetry_timeout):
            return
        p, q = message.pose.position, message.pose.orientation
        values = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
        if not all(math.isfinite(float(value)) for value in values):
            self.received['pose'] = -math.inf
            self.record_rejection('pose', 'pose contains non-finite values', now)
            return
        length = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
        if length < 1e-6:
            self.received['pose'] = -math.inf
            self.record_rejection('pose', 'pose quaternion norm is too small', now)
            return
        qx, qy, qz, qw = (value / length for value in (q.x, q.y, q.z, q.w))
        yaw_enu = math.atan2(2.0*(qw*qz + qx*qy), 1.0-2.0*(qy*qy + qz*qz))
        v = self.vehicle
        v.x, v.y, v.z = ned_to_enu((float(p.x), float(p.y), float(p.z)))
        v.yaw = ned_yaw_to_enu(yaw_enu)  # transformation is its own inverse

    def update_velocity(self, message, now, ros_now):
        if not self.accept_header('velocity', message, now, ros_now, self.cfg.telemetry_timeout):
            return
        velocity = message.twist.linear
        values = tuple(float(value) for value in (velocity.x, velocity.y, velocity.z))
        if not all(math.isfinite(value) for value in values):
            self.received['velocity'] = -math.inf
            self.record_rejection('velocity', 'velocity contains non-finite values', now)
            return
        self.vehicle.vx, self.vehicle.vy, self.vehicle.vz = ned_to_enu(values)

    def update_estimator(self, message, now, ros_now):
        if not self.accept_header('estimator', message, now, ros_now, self.cfg.status_timeout):
            return
        required = ('attitude_status_flag', 'velocity_horiz_status_flag',
                    'velocity_vert_status_flag', 'pos_horiz_rel_status_flag',
                    'pos_vert_abs_status_flag', 'pred_pos_horiz_rel_status_flag')
        # No GPS/global-horizontal-position requirement for indoor optical flow.
        # PX4 1.16.2 also sets const_pos_mode while the vehicle is at rest.
        # Require active horizontal aiding instead of vetoing that flag alone.
        self.estimator_valid = all(bool(getattr(message, name, False)) for name in required)
        self.estimator_valid = self.estimator_valid and not bool(
            getattr(message, 'accel_error_status_flag', False))
        # These are the latest accepted flags, not flags from rejected messages.
        self.estimator_flags = {
            name: bool(getattr(message, name, False))
            for name in required + ('accel_error_status_flag',)
        }

    def update_altitude(self, message, now, ros_now):
        if self.cfg.height_source != 'agl':
            return
        v = self.vehicle
        if not self.accept_header('altitude', message, now, ros_now, self.cfg.altitude_timeout):
            # A repeated/out-of-order packet cannot refresh the last good sample.
            # An existing valid sample expires normally under altitude_timeout.
            return
        v.altitude_valid = False
        try:
            local_up, clearance = float(message.local), float(message.bottom_clearance)
            if not math.isfinite(local_up) or not math.isfinite(clearance):
                raise ValueError('ALTITUDE local/bottom_clearance is not finite (PX4 may mark AGL invalid)')
            if not self.cfg.min_agl <= clearance <= self.cfg.max_agl:
                raise ValueError('ALTITUDE bottom_clearance is outside configured AGL bounds')
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            self.received['altitude'] = -math.inf
            self.record_rejection('altitude', str(exc), now)
            return
        v.altitude_local_up, v.agl = local_up, clearance
        v.altitude_received, v.altitude_valid = now, True

    def update_landed(self, message, now, ros_now):
        if not self.accept_header('landed', message, now, ros_now, self.cfg.status_timeout):
            return
        self.vehicle.landed = int(message.landed_state) == 1  # ON_GROUND
        self.vehicle.landed_received = now
        self.landed_state = int(message.landed_state)

    def refresh(self, now):
        v = self.vehicle
        if self.cfg.height_source == 'local_ekf':
            pose_fresh = 0 <= now-self.received['pose'] <= self.cfg.telemetry_timeout
            if (self.local_height_origin_up is None and pose_fresh
                    and not v.armed and v.landed
                    and 0 <= now-v.landed_received <= self.cfg.status_timeout
                    and 0 <= now-v.status_received <= self.cfg.status_timeout):
                self.local_height_origin_up = -v.z
            v.altitude_valid = pose_fresh and self.local_height_origin_up is not None
            if v.altitude_valid:
                v.altitude_local_up = -v.z
                v.agl = -v.z-self.local_height_origin_up
                v.altitude_received = self.received['pose']
        v.position_received = min(self.received['pose'], self.received['velocity'])
        fresh = all(0 <= now-self.received[name] <= timeout for name, timeout in (
            ('pose', self.cfg.telemetry_timeout),
            ('velocity', self.cfg.telemetry_timeout)))
        estimator_ok = (self.cfg.estimator_flags_warning_only or (
            self.estimator_valid
            and 0 <= now-self.received['estimator'] <= self.cfg.status_timeout))
        # estimate_valid describes this node's gate, not proof of navigation health.
        v.estimate_valid = self.connected and estimator_ok and fresh

    def diagnostics(self, now, ros_now):
        """Explain existing gates without changing their values or refreshing data."""
        def age_of(clock, timestamp):
            if timestamp is None or not math.isfinite(timestamp):
                return None
            age = clock - timestamp
            return age if math.isfinite(age) else None

        inputs = {}
        height_failures = []
        estimate_failures = []
        estimator_warnings = []
        if not self.connected:
            estimate_failures.append('MAVROS is not connected')
        for name, observation in self.input_diagnostics.items():
            if name == 'altitude' and self.cfg.height_source == 'local_ekf':
                continue
            timeout = (self.cfg.altitude_timeout if name == 'altitude' else
                       self.cfg.telemetry_timeout if name in ('pose', 'velocity')
                       else self.cfg.status_timeout)
            accepted_age = age_of(now, self.received.get(name))
            fresh = accepted_age is not None and 0 <= accepted_age <= timeout
            inputs[name] = dict(
                accepted_age=accepted_age,
                raw_age=age_of(now, observation['raw_received']),
                accepted_header_age=age_of(ros_now, self.last_stamp.get(name)),
                raw_header_age=age_of(ros_now, observation['raw_stamp']),
                timeout=timeout, fresh=fresh,
                last_result=observation['last_result'],
                rejection_count=observation['rejection_count'],
                last_rejection=observation['last_rejection'],
                last_rejection_age=age_of(now, observation['last_rejected_at']))
            if name == 'altitude':
                if not fresh:
                    height_failures.append('altitude message not received' if observation['raw_received'] is None
                                           else 'altitude has no fresh usable AGL data')
                if not self.vehicle.altitude_valid:
                    height_failures.append('AGL invalid/unavailable')
            if name not in ('pose', 'velocity', 'estimator') or fresh:
                continue
            destination = (estimator_warnings
                           if name == 'estimator' and self.cfg.estimator_flags_warning_only
                           else estimate_failures)
            if observation['raw_received'] is None:
                destination.append(f'{name} message not received')
            elif accepted_age is None:
                destination.append(f'{name} has no usable accepted data')
            elif accepted_age < 0:
                destination.append(f'{name} receive clock went backwards')
            else:
                destination.append(f'{name} message timeout')

        failed_flags = []
        destination = (estimator_warnings if self.cfg.estimator_flags_warning_only
                       else estimate_failures)
        if not self.estimator_flags:
            destination.append('estimator flags unavailable')
        else:
            for name, value in self.estimator_flags.items():
                expected = name != 'accel_error_status_flag'
                if value != expected:
                    failed_flags.append(name)
                    destination.append(f'{name}={str(value).lower()}')

        v = self.vehicle
        if self.cfg.height_source == 'local_ekf' and not v.altitude_valid:
            height_failures.append('local EKF height unavailable or ground origin not captured')
        readiness_failures = list(estimate_failures)
        values = (v.x, v.y, v.z, v.vx, v.vy, v.vz, v.yaw)
        if not all(math.isfinite(value) for value in values):
            readiness_failures.append('vehicle position/velocity/yaw is not finite')
        if not inputs['state']['fresh']:
            readiness_failures.append('state message not fresh')
        preflight_blockers = []
        if v.armed:
            preflight_blockers.append('vehicle is already armed')
        if v.failsafe:
            preflight_blockers.append('vehicle system_status indicates critical/emergency/termination')
        if not v.preflight_ok:
            preflight_blockers.append(f'preflight_ok=false (system_status={self.system_status})')
        ground_blockers = []
        if not v.landed:
            ground_blockers.append('landed_state is not ON_GROUND')
        if not inputs['landed']['fresh']:
            ground_blockers.append('landed confirmation not fresh')
        return dict(
            estimate_valid=v.estimate_valid,
            estimator_flags_warning_only=self.cfg.estimator_flags_warning_only,
            estimator_warnings=estimator_warnings,
            height_failures=height_failures,
            estimate_failures=estimate_failures,
            vehicle_ready_failures=readiness_failures,
            inputs=inputs, estimator_flags=dict(self.estimator_flags), failed_flags=failed_flags,
            connected=self.connected, mode=self.mode, armed=v.armed, system_status=self.system_status,
            preflight_ok=v.preflight_ok, failsafe=v.failsafe,
            landed=v.landed, landed_state=self.landed_state,
            preflight_blockers=preflight_blockers, ground_blockers=ground_blockers)

    def format_diagnostics(self, now, ros_now, stage='WAIT_READY'):
        """Failure-only display; the structured diagnostics remain available."""
        report = self.diagnostics(now, ros_now)
        lines = []
        failures = list(dict.fromkeys(report['vehicle_ready_failures']))
        if stage not in ('DONE', 'ABORT'):
            failures.extend(report['height_failures'])
        if stage in ('WAIT_READY', 'PRESTREAM', 'ARMING'):
            # Being armed/in the air is expected after the startup stages.
            if stage == 'WAIT_READY':
                failures.extend(report['preflight_blockers'])
                failures.extend(report['ground_blockers'])
            else:
                if self.vehicle.failsafe:
                    failures.append('vehicle system_status indicates critical/emergency/termination')
                if not self.vehicle.preflight_ok:
                    failures.append(
                        f'preflight_hint=false (system_status={self.system_status}; '
                        'node approximation, not the PX4 rejection reason)')
        for reason in dict.fromkeys(failures):
            lines.append('  FAIL: ' + reason)
        if report['estimator_warnings']:
            lines.append('  WARN (estimator, no state transition): '
                         + '; '.join(dict.fromkeys(report['estimator_warnings'])))
        for name, observation in report['inputs'].items():
            if name == 'estimator' and self.cfg.estimator_flags_warning_only:
                continue
            relevant = (name in ('pose', 'velocity', 'estimator', 'state', 'altitude')
                        or stage == 'WAIT_READY')
            # Include a current rejection even when an older sample is still fresh.
            rejected = (observation['last_result'] not in ('accepted', 'not received')
                        and observation['raw_age'] is not None
                        and 0 <= observation['raw_age'] <= observation['timeout'])
            if not relevant or (observation['fresh'] and not rejected):
                continue

            def seconds(value):
                return 'none' if value is None else f'{value:.3f}s'

            lines.append(
                f'  INPUT {name}: accepted_age={seconds(observation["accepted_age"])}, '
                f'limit={observation["timeout"]:.3f}s, last_input={observation["last_result"]}')
            if observation['last_result'] not in ('accepted', 'not received'):
                lines.append(
                    f'    raw_age={seconds(observation["raw_age"])}, '
                    f'header_age={seconds(observation["raw_header_age"])}')
        return '\n'.join(lines)


class CommandDiagnostics:
    """Bounded observations only; never changes a request or mission decision."""

    ACTIONS = ('offboard', 'arm', 'land')

    def __init__(self):
        self.records = {}
        self.texts = []

    def begin(self, action, now):
        previous = self.records.get(action, {})
        self.records[action] = dict(
            action=action, attempts=previous.get('attempts', 0) + 1,
            requested_at=now, phase='SERVICE_PENDING', feedback_at=None,
            last_response=previous.get('last_response'))

    def unavailable(self, action, now):
        previous = self.records.get(action, {})
        self.records[action] = dict(
            action=action, attempts=previous.get('attempts', 0), requested_at=now,
            phase='SERVICE_UNAVAILABLE', feedback_at=None,
            last_response=previous.get('last_response'))

    def response(self, action, now, success=None, result=None, error=None):
        record = self.records[action]
        elapsed = max(0.0, now - record['requested_at'])
        if error is not None:
            outcome = 'SERVICE_EXCEPTION'
        elif action != 'arm':
            outcome = 'MODE_REQUEST_SENT' if success else 'MODE_REQUEST_NOT_SENT'
        elif success:
            outcome = 'ARM_SERVICE_SUCCESS'
        elif result == 0:
            outcome = 'ARM_UNCONFIRMED_RESULT_0'
        elif result == 1:
            outcome = 'ARM_UNSUCCESSFUL_RESULT_1'
        else:
            outcome = 'ARM_SERVICE_UNSUCCESSFUL'
        record['phase'] = outcome
        record['last_response'] = dict(
            outcome=outcome, at=now, elapsed=elapsed, success=success,
            result=result, error=None if error is None else str(error)[:200])

    def observe(self, telemetry, now):
        # Only fresh accepted state can confirm a command, not service success.
        if not (telemetry.connected and
                0 <= now-telemetry.vehicle.status_received <= telemetry.cfg.status_timeout):
            return
        feedback = dict(offboard=telemetry.vehicle.offboard,
                        arm=telemetry.vehicle.armed, land=telemetry.vehicle.auto_land)
        for action, record in self.records.items():
            if feedback[action] and record['feedback_at'] is None:
                record['feedback_at'] = now

    def add_text(self, message, now):
        try:
            severity = int(message.severity)
            text = ' '.join(str(message.text).replace('\x00', '').split())[:200]
        except (AttributeError, TypeError, ValueError):
            return
        relevant_notice = any(word in text.lower() for word in (
            'preflight', 'arming denied', 'arming rejected',
            'offboard rejected', 'offboard denied', 'command denied'))
        if not text or not 0 <= severity <= 7 or (severity > 4 and not relevant_notice):
            return
        self.texts = [item for item in self.texts if 0 <= now-item['at'] <= 15.0]
        for item in self.texts:
            if item['text'] == text and item['severity'] == severity:
                item['at'] = now
                item['count'] += 1
                return
        self.texts.append(dict(text=text, severity=severity, at=now, count=1))
        self.texts = self.texts[-5:]

    def recent_texts(self, now):
        return [dict(item, age=max(0.0, now-item['at'])) for item in self.texts
                if 0 <= now-item['at'] <= 15.0]

    def stage(self, telemetry, now):
        v = telemetry.vehicle
        if not telemetry.connected:
            return 'FCU_DISCONNECTED'
        if not 0 <= now-v.status_received <= telemetry.cfg.status_timeout:
            return 'STATE_STALE'
        action = 'arm' if v.offboard else 'offboard'
        if v.armed:
            return 'ARMED_OFFBOARD_CONFIRMED' if v.offboard else 'ARMED_WITHOUT_OFFBOARD'
        record = self.records.get(action)
        prefix = 'ARM' if action == 'arm' else 'OFFBOARD'
        if record is None:
            return prefix + '_NOT_REQUESTED'
        phase = record['phase']
        if phase in ('SERVICE_UNAVAILABLE', 'SERVICE_PENDING', 'SERVICE_EXCEPTION'):
            return prefix + '_' + phase
        if phase == 'MODE_REQUEST_SENT':
            return 'OFFBOARD_SENT_WAIT_MODE_FEEDBACK'
        if phase == 'MODE_REQUEST_NOT_SENT':
            return 'OFFBOARD_REQUEST_NOT_SENT'
        if phase == 'ARM_SERVICE_SUCCESS':
            return 'ARM_SERVICE_SUCCESS_WAIT_ARMED_FEEDBACK'
        return phase

    def lines(self, telemetry, now, entered):
        stage = self.stage(telemetry, now)
        lines = [f'  COMMAND: {stage}; stage_elapsed={max(0., now-entered):.2f}s']
        active_action = 'arm' if telemetry.vehicle.offboard else 'offboard'
        for action in (active_action,):
            record = self.records.get(action)
            if record is None:
                continue
            feedback = ('none' if record['feedback_at'] is None
                        else f'{max(0., now-record["feedback_at"]):.2f}s ago')
            lines.append(
                f'    {action}: attempts={record["attempts"]}, phase={record["phase"]}, '
                f'request_age={max(0., now-record["requested_at"]):.2f}s, feedback={feedback}')
            response = record['last_response']
            if response is not None:
                lines.append(
                    f'      last_response={response["outcome"]}, success={response["success"]}, '
                    f'raw_result={response["result"]}, rpc={response["elapsed"]:.2f}s, '
                    f'age={max(0., now-response["at"]):.2f}s')
                if response['error']:
                    lines.append('      error=' + response['error'])
        if stage == 'ARM_UNCONFIRMED_RESULT_0':
            lines.append('    result=0 with success=false does not confirm acceptance; ACK timeout/local failure possible')
        elif stage == 'ARM_UNSUCCESSFUL_RESULT_1':
            lines.append('    result=1 may be temporary rejection or local duplicate/in-progress; origin unconfirmed')
        for item in self.recent_texts(now):
            lines.append(
                f'  PX4_CONTEXT severity={item["severity"]} age={item["age"]:.1f}s '
                f'count={item["count"]}: {item["text"]}')
        if not self.recent_texts(now):
            lines.append('  PX4_CONTEXT: no recent warning/error text received; rejection reason unknown')
        return lines


def create_ros_node():
    from rclpy.node import Node
    from rcl_interfaces.msg import ParameterDescriptor
    from std_msgs.msg import String

    class MissionNode(Node):
        def __init__(self):
            super().__init__('mission_node')
            parameters = {
                name: self.declare_parameter(name, value, ParameterDescriptor(read_only=True)).value
                for name, value in asdict(MissionConfig()).items()
            }
            self.cfg = MissionConfig(**parameters)
            self.flight_active = self.cfg.flight_enabled and not self.cfg.debug_mode
            self.core = Mission(self.cfg)
            self.telemetry = MavrosTelemetry(self.core.vehicle, self.cfg)
            self.last_state = self.core.state
            self.last_log = time.monotonic()
            self.last_debug_output = -math.inf
            self.last_ack = None
            self.pending_commands = {}
            self.command_diagnostics = CommandDiagnostics()
            self.abort_context = None
            self.command_clients = {}
            self.setpoint_pub = None
            self.position_target_class = None
            # Telemetry-only configuration is separate from actuator commands.
            self.altitude_rate_client = None
            self.altitude_rate_future = None
            self.altitude_rate_connected = False
            self.altitude_rate_accepted = False
            self.altitude_rate_phase = 'DISABLED'
            self.altitude_rate_error = None
            self.altitude_rate_attempts = 0
            self.altitude_rate_requested_at = None
            self.altitude_rate_retry_at = -math.inf
            self.debug_pub = self.create_publisher(String, '/mission/status', 1)
            self.subscriptions_owned = [
                self.create_subscription(String, '/vision/line', self.on_line, 1),
                self.create_subscription(String, '/vision/landing', self.on_target, 1),
            ]
            # Debug does not import MAVROS/PX4 packages or create FCU endpoints.
            if not self.cfg.debug_mode:
                from geometry_msgs.msg import PoseStamped, TwistStamped
                from mavros_msgs.msg import State, ExtendedState, EstimatorStatus, PositionTarget, StatusText, Altitude
                from mavros_msgs.srv import SetMode, CommandBool, MessageInterval
                from rclpy.qos import qos_profile_sensor_data
                self.position_target_class = PositionTarget
                if self.cfg.auto_configure_altitude and self.cfg.height_source == 'agl':
                    self.message_interval_request_class = MessageInterval.Request
                    self.altitude_rate_client = self.create_client(
                        MessageInterval, self.cfg.message_interval_service)
                    self.altitude_rate_phase = 'WAIT_CONNECTION'
                self.subscriptions_owned.extend([
                    self.create_subscription(State, self.cfg.status_topic, self.on_status, qos_profile_sensor_data),
                    self.create_subscription(StatusText, self.cfg.statustext_topic, self.on_statustext, qos_profile_sensor_data),
                    self.create_subscription(PoseStamped, self.cfg.position_topic, self.on_pose, qos_profile_sensor_data),
                    self.create_subscription(TwistStamped, self.cfg.velocity_topic, self.on_velocity, qos_profile_sensor_data),
                    self.create_subscription(ExtendedState, self.cfg.landed_topic, self.on_landed, qos_profile_sensor_data),
                    self.create_subscription(EstimatorStatus, self.cfg.estimator_topic, self.on_estimator, qos_profile_sensor_data),
                ])
                if self.cfg.height_source == 'agl':
                    self.subscriptions_owned.append(self.create_subscription(
                        Altitude, self.cfg.altitude_topic, self.on_altitude, qos_profile_sensor_data))
                if self.flight_active:
                    self.setpoint_pub = self.create_publisher(PositionTarget, self.cfg.setpoint_topic, 1)
                    self.mode_request_class = SetMode.Request
                    self.arm_request_class = CommandBool.Request
                    mode_client = self.create_client(SetMode, self.cfg.mode_service)
                    self.command_clients = {
                        'offboard': mode_client,
                        'land': mode_client,
                        'arm': self.create_client(CommandBool, self.cfg.arm_service),
                    }
                    from std_srvs.srv import Trigger
                    self.trigger_service = self.create_service(
                        Trigger, '/mission/trigger_takeoff', self.on_trigger_takeoff
                    )
            self.timer = self.create_timer(1.0/self.cfg.control_rate, self.on_timer)
            self.get_logger().info(
                f'MAVROS adapter; target={self.cfg.target_letter}, flight_enabled={self.flight_active}, '
                f'debug_mode={self.cfg.debug_mode}, camera_yaw_deg={self.cfg.camera_yaw_deg}; '
                'core=NED, MAVROS=ENU, debug=body forward/right/down; '
                'PX4 reset counters are not available through these MAVROS topics; '
                f'diagnostics=M20261216-05; line_ki={self.cfg.line_ki:.3f}; align_ki={self.cfg.align_ki:.3f}; '
                f'line_kd={self.cfg.line_kd:.3f}; align_kd={self.cfg.align_kd:.3f}; '
                f'damping_feedback={"disabled_in_debug" if self.cfg.debug_mode else "fresh_EKF_velocity_NED"}; descent=fixed_xy; align_lost_seconds={self.cfg.align_lost_seconds:.1f}; candidate_confidence={self.cfg.candidate_confidence:.2f}; '
                f'target_confidence={self.cfg.target_confidence:.2f}; '
                f'observation={self.cfg.observation_seconds:.1f}s/{self.cfg.observation_min_frames}frames; '
                f'final_land_height={self.cfg.final_land_height:.2f}m; '
                f'pre_takeoff_seconds={self.cfg.pre_takeoff_seconds:.2f}s; '
                f'takeoff_velocity_feedforward={self.cfg.takeoff_velocity_feedforward}; '
                f'estimator_flags_warning_only={self.cfg.estimator_flags_warning_only}; '
                f'height_source={self.cfg.height_source}; '
                f'takeoff_mode={self.cfg.takeoff_mode}; '
                f'auto_altitude_rate={self.altitude_rate_client is not None}; '
                f'takeoff_duration={self.cfg.takeoff_duration:.2f}s; status_log_period={self.cfg.status_log_period:.2f}s')

        def ros_seconds(self):
            return self.get_clock().now().nanoseconds*1e-9

        def on_line(self, message):
            try:
                payload = json.loads(message.data)
            except (ValueError, TypeError):
                payload = {}
            self.core.update_line(payload, time.monotonic(), self.ros_seconds())

        def on_target(self, message):
            try:
                payload = json.loads(message.data)
            except (ValueError, TypeError):
                payload = {}
            self.core.update_target(payload, time.monotonic(), self.ros_seconds())

        def on_status(self, message):
            self.telemetry.update_state(message, time.monotonic(), self.ros_seconds())

        def on_statustext(self, message):
            self.command_diagnostics.add_text(message, time.monotonic())

        def on_pose(self, message):
            self.telemetry.update_pose(message, time.monotonic(), self.ros_seconds())

        def on_velocity(self, message):
            self.telemetry.update_velocity(message, time.monotonic(), self.ros_seconds())

        def on_landed(self, message):
            self.telemetry.update_landed(message, time.monotonic(), self.ros_seconds())

        def on_altitude(self, message):
            self.telemetry.update_altitude(message, time.monotonic(), self.ros_seconds())

        def on_estimator(self, message):
            self.telemetry.update_estimator(message, time.monotonic(), self.ros_seconds())

        def clear_altitude_rate_request(self):
            future = self.altitude_rate_future
            self.altitude_rate_future = None
            if future is not None:
                # Public Jazzy API: do not retain unanswered requests on retry.
                self.altitude_rate_client.remove_pending_request(future)
                future.cancel()

        def configure_altitude_stream(self, now):
            """Asynchronous telemetry setup only; no control/readiness mutation."""
            if self.altitude_rate_client is None:
                return
            connected = (self.telemetry.connected and
                         0 <= now-self.core.vehicle.status_received <= self.cfg.status_timeout)
            if not connected:
                self.clear_altitude_rate_request()
                self.altitude_rate_connected = False
                self.altitude_rate_accepted = False
                self.altitude_rate_retry_at = -math.inf
                self.altitude_rate_phase = 'WAIT_CONNECTION'
                self.altitude_rate_error = None
                return
            if not self.altitude_rate_connected:
                self.altitude_rate_connected = True
                self.altitude_rate_retry_at = -math.inf
            if self.altitude_rate_accepted:
                return
            if self.altitude_rate_future is not None:
                if now-self.altitude_rate_requested_at >= self.cfg.altitude_rate_response_timeout:
                    self.clear_altitude_rate_request()
                    self.altitude_rate_phase = 'RESPONSE_TIMEOUT'
                    self.altitude_rate_error = 'set_message_interval response timeout'
                    self.altitude_rate_retry_at = now+self.cfg.altitude_rate_retry_seconds
                return
            if now < self.altitude_rate_retry_at:
                return
            self.altitude_rate_retry_at = now+self.cfg.altitude_rate_retry_seconds
            if not self.altitude_rate_client.service_is_ready():
                self.altitude_rate_phase = 'SERVICE_UNAVAILABLE'
                self.altitude_rate_error = 'set_message_interval service unavailable'
                return
            request = self.message_interval_request_class()
            request.message_id = 141  # MAVLink ALTITUDE
            request.message_rate = self.cfg.altitude_rate
            self.altitude_rate_attempts += 1
            self.altitude_rate_requested_at = now
            try:
                future = self.altitude_rate_client.call_async(request)
                self.altitude_rate_future = future
                self.altitude_rate_phase = 'SERVICE_PENDING'
                self.altitude_rate_error = None
                future.add_done_callback(self.altitude_rate_done)
            except Exception as exc:
                self.altitude_rate_phase = 'SERVICE_EXCEPTION'
                self.altitude_rate_error = str(exc)[:200]

        def altitude_rate_done(self, future):
            # A late result from a previous connection/request cannot confirm this one.
            if future is not self.altitude_rate_future:
                return
            self.altitude_rate_future = None
            self.altitude_rate_retry_at = time.monotonic()+self.cfg.altitude_rate_retry_seconds
            try:
                self.altitude_rate_accepted = bool(future.result().success)
                self.altitude_rate_phase = ('REQUEST_ACCEPTED' if self.altitude_rate_accepted
                                            else 'REQUEST_UNSUCCESSFUL')
                self.altitude_rate_error = (None if self.altitude_rate_accepted
                                           else 'set_message_interval returned success=false')
            except Exception as exc:
                self.altitude_rate_phase = 'SERVICE_EXCEPTION'
                self.altitude_rate_error = str(exc)[:200]

        def publish_action(self, action, timestamp=None):
            # Never block the 20 Hz setpoint timer on a service response.
            if not self.flight_active or action in self.pending_commands:
                return
            now = time.monotonic()
            client = self.command_clients[action]
            if not client.service_is_ready():
                self.last_ack = dict(action=action, success=False, reason='service unavailable')
                self.command_diagnostics.unavailable(action, now)
                return
            if action == 'arm':
                request = self.arm_request_class()
                request.value = True
            else:
                request = self.mode_request_class()
                request.base_mode = 0
                request.custom_mode = 'OFFBOARD' if action == 'offboard' else 'AUTO.LAND'
            self.command_diagnostics.begin(action, now)
            try:
                future = client.call_async(request)
                self.pending_commands[action] = future
                future.add_done_callback(lambda result, name=action: self.command_done(name, result))
            except Exception as exc:
                self.last_ack = dict(action=action, success=False, reason=str(exc))
                self.command_diagnostics.response(action, time.monotonic(), error=exc)

        def command_done(self, action, future):
            self.pending_commands.pop(action, None)
            try:
                response = future.result()
                accepted = bool(response.success) if action == 'arm' else bool(response.mode_sent)
                self.last_ack = dict(action=action, success=accepted,
                                     result=int(getattr(response, 'result', -1)))
                self.command_diagnostics.response(
                    action, time.monotonic(), accepted, int(getattr(response, 'result', -1)))
            except Exception as exc:
                self.last_ack = dict(action=action, success=False, reason=str(exc))
                self.command_diagnostics.response(action, time.monotonic(), error=exc)

        def on_trigger_takeoff(self, _request, response):
            ok, msg = self.core.trigger_takeoff(time.monotonic())
            response.success = bool(ok)
            response.message = str(msg)
            self.get_logger().info(f'Trigger takeoff request: success={ok}, message={msg}')
            return response

        def publish_setpoint(self, setpoint):
            fields = mavros_target_fields(setpoint)
            message = self.position_target_class()
            message.header.stamp = self.get_clock().now().to_msg()
            message.header.frame_id = 'map'
            message.coordinate_frame = fields['coordinate_frame']
            message.type_mask = fields['type_mask']
            message.position.x, message.position.y, message.position.z = fields['position']
            message.velocity.x, message.velocity.y, message.velocity.z = fields['velocity']
            message.yaw, message.yaw_rate = fields['yaw'], fields['yaw_rate']
            self.setpoint_pub.publish(message)

        def on_timer(self):
            now = time.monotonic()
            ros_now_ns = self.get_clock().now().nanoseconds
            ros_now = ros_now_ns * 1e-9
            if not self.cfg.debug_mode:
                self.telemetry.refresh(now)
                self.configure_altitude_stream(now)
            previous_state, previous_entered = self.core.state, self.core.entered
            self.command_diagnostics.observe(self.telemetry, now)
            setpoint = (self.core.tick(now, ros_now, ros_now_ns=ros_now_ns) if self.flight_active
                        else self.core.preview(now, ros_now))
            if self.core.state == 'ABORT' and previous_state != 'ABORT':
                self.abort_context = dict(
                    from_state=previous_state, reason=self.core.reason, at=now,
                    failure_code=(
                        'CONTROL_TIMER_GAP' if self.core.reason.startswith('control timer gap') else
                        'TELEMETRY_OR_ESTIMATE_UNAVAILABLE'
                        if self.core.reason == 'PX4 telemetry/estimate unavailable' else
                        'FCU_FAILSAFE' if self.core.vehicle.failsafe else
                        self.command_diagnostics.stage(self.telemetry, now) + '_AT_DEADLINE'
                        if previous_state == 'ARMING' and 'not confirmed' in self.core.reason else
                        'HEIGHT_HANDOVER_FAILED' if self.core.reason.startswith('height recovery:') else
                        'MISSION_ABORT'),
                    diagnostics=self.telemetry.diagnostics(now, ros_now),
                    commands=json.loads(json.dumps(self.command_diagnostics.records)),
                    lines=(self.command_diagnostics.lines(self.telemetry, now, previous_entered)
                           if previous_state == 'ARMING' else []),
                    failures=self.telemetry.format_diagnostics(now, ros_now, previous_state))
            if self.flight_active:
                if setpoint.kind != 'none':
                    self.publish_setpoint(setpoint)
                for action in setpoint.actions:
                    self.publish_action(action)
            # Ignore late service responses as state transitions; only telemetry
            # advances the state machine. No new flight commands are sent in ABORT.
            velocity_body = ((setpoint.vx, setpoint.vy) if self.cfg.debug_mode else
                             rotate((setpoint.vx, setpoint.vy), -self.core.vehicle.yaw))
            report = dict(
                state=self.core.state, reason=self.core.reason,
                flight_enabled=self.flight_active, debug_mode=self.cfg.debug_mode,
                target_letter=self.cfg.target_letter, line_count=self.core.line_count,
                target_count=self.core.target_count,
                observation_frames=self.core.observation_frames,
                locked_landing_xy=self.core.landing_xy,
                landing_progress=(self.core.landing_progress(now, ros_now)
                                  if self.core.state == 'ALIGN' else None),
                line_fresh=self.core.fresh(self.core.line, now, ros_now),
                target_fresh=self.core.fresh(self.core.target, now, ros_now),
                velocity_body=velocity_body, setpoint=asdict(setpoint),
                last_command_ack=self.last_ack,
                command_stage=self.command_diagnostics.stage(self.telemetry, now),
                abort_context=self.abort_context,
                actual_mode=self.telemetry.mode,
                transport='mavros', connected=self.telemetry.connected,
                estimate_valid=self.core.vehicle.estimate_valid,
                height=self.core.height_report(now),
                altitude_stream=dict(phase=self.altitude_rate_phase,
                                     requested_hz=self.cfg.altitude_rate,
                                     request_accepted=self.altitude_rate_accepted,
                                     attempts=self.altitude_rate_attempts,
                                     error=self.altitude_rate_error),
                estimator_reset_detection_available=False)
            self.debug_pub.publish(String(data=json.dumps(report, allow_nan=False, separators=(',', ':'))))
            if self.cfg.debug_mode and now-self.last_debug_output >= 1.0/self.cfg.debug_output_rate:
                self.print_debug_output(setpoint, now, ros_now)
                self.last_debug_output = now
            if self.last_state != self.core.state or now-self.last_log >= self.cfg.status_log_period:
                if self.cfg.debug_mode:
                    # Dedicated visual debug output already displays its own status.
                    self.last_state, self.last_log = self.core.state, now
                    return
                lines = [
                    f'{self.core.state}: connected={self.telemetry.connected}, '
                    f'estimate_valid={self.core.vehicle.estimate_valid}, '
                    f'mode={self.telemetry.mode}, armed={self.core.vehicle.armed}, '
                    f'height_valid={self.core.height_ready(now)}',
                ]
                details = self.telemetry.format_diagnostics(now, ros_now, self.core.state)
                if details and not (self.core.state == 'ABORT' and self.last_state != 'ABORT'):
                    lines.append(details)
                if self.core.state == 'ARMING':
                    lines.extend(self.command_diagnostics.lines(self.telemetry, now, self.core.entered))
                elif self.core.state == 'ABORT':
                    context = self.abort_context
                    lines.append('  ABORT_REASON: ' + self.core.reason)
                    if context is not None:
                        lines.append('  FAILURE_CODE: ' + context['failure_code'])
                    if context is not None and self.last_state != 'ABORT':
                        lines.append(f'  AT_ABORT: from={context["from_state"]}; frozen trigger context')
                        if context['failures']:
                            lines.append(context['failures'])
                        lines.extend(context['lines'])
                    elif context is not None:
                        lines.append(f'  AT_ABORT: from={context["from_state"]}; '
                                     'latched, no automatic retry; original context in /mission/status')
                elif self.core.state in ('WAIT_READY', 'PREVIEW') or self.core.reason != 'following line':
                    lines.append('  TASK: ' + self.core.reason)
                if self.core.state not in ('ARMING', 'ABORT'):
                    for item in self.command_diagnostics.recent_texts(now):
                        if item['at'] >= self.last_log:
                            lines.append(
                                f'  PX4_CONTEXT severity={item["severity"]}: {item["text"]}')
                if self.core.height_ready(now) and self.core.state not in ('ABORT', 'DONE'):
                    lines.append(f'  HEIGHT ({self.cfg.height_source}): {self.core.vehicle.agl:.3f}m; '
                                 f'ref={self.core.height_reference:.3f}m; '
                                 f'error={self.core.height_reference-self.core.vehicle.agl:+.3f}m')
                    if self.core.state == 'ARMED_HOLD':
                        remaining = max(0.0, self.cfg.pre_takeoff_seconds-(now-self.core.entered))
                        lines.append(f'  PRE_TAKEOFF: remaining={remaining:.2f}s; position hold; no climb')
                    if self.core.state == 'TAKEOFF':
                        velocity_up = (self.core.takeoff_reference_velocity_up(now)
                                       if self.cfg.takeoff_velocity_feedforward else 0.0)
                        lines.append(f'  TAKEOFF_FF: v_up={velocity_up:+.3f}m/s; '
                                     f'duration={self.cfg.takeoff_duration:.2f}s')
                lines.extend(self.core.landing_progress_lines(now, ros_now))
                if self.core.state in ('FOLLOW', 'ALIGN'):
                    normal = ((-self.core.line.tangent_ned[1], self.core.line.tangent_ned[0])
                              if self.core.line is not None else (0.0, 0.0))
                    damping = self.core.visual_velocity_damping(
                        'line' if self.core.state == 'FOLLOW' else 'align', normal)
                    lines.append(f'  VISUAL_DAMPING_NED: ({damping[0]:+.3f}, {damping[1]:+.3f}) m/s')
                if self.core.state in ('DESCEND', 'AUTO_LAND') and self.core.landing_xy is not None:
                    lines.append(f'  LANDING_XY_NED: N={self.core.landing_xy[0]:.3f}m; '
                                 f'E={self.core.landing_xy[1]:.3f}m; fixed position, no visual chasing')
                if self.core.state == 'RECOVERY_LAND':
                    lines.append('  HEIGHT_LOSS: ' + str(self.core.height_failure))
                if self.altitude_rate_client is not None and not self.altitude_rate_accepted:
                    lines.append(f'  ALTITUDE_STREAM: {self.altitude_rate_phase}; '
                                 f'requested={self.cfg.altitude_rate:.1f}Hz')
                    if self.altitude_rate_error:
                        lines.append('    ' + self.altitude_rate_error)
                # The main line describes health; task counters are not message counts.
                self.get_logger().info('\n'.join(lines))
                self.last_state, self.last_log = self.core.state, now

        def print_debug_output(self, setpoint, now, ros_now):
            line, target = self.core.line, self.core.target
            diagnostics = self.core.line_debug_report(now, ros_now)
            if self.core.fresh(target, now, ros_now):
                conf_str = (
                    f'N/A ({target.classifier})'
                    if target.confidence is None
                    else f'{target.confidence:.3f} ({target.classifier})'
                )
                print(
                    'MODE: LANDING_ALIGN\n'
                    f'target: {self.cfg.target_letter}\n'
                    f'confidence: {conf_str}\n'
                    f'target_center_px: ({target.point_px[0]:.1f}, {target.point_px[1]:.1f})\n'
                    f'error_forward_body: {target.error_ned[0]:.3f}\n'
                    f'error_right_body: {target.error_ned[1]:.3f}\n'
                    f'v_forward_body: {setpoint.vx:.3f} m/s\n'
                    f'v_right_body: {setpoint.vy:.3f} m/s\n'
                    f'yaw_rate_body: {setpoint.yaw_rate:.3f} rad/s\n', flush=True)
            elif self.core.fresh(line, now, ros_now):
                angle = math.atan2(line.tangent_ned[1], line.tangent_ned[0])
                along, correction = self.core.line_velocity_components()
                print(
                    'MODE: LINE_FOLLOW\nline_valid: true\n'
                    f'nearest_point_px: ({line.point_px[0]:.1f}, {line.point_px[1]:.1f})\n'
                    f'tangent_angle_body: {angle:.3f} rad\n'
                    f'along_line_body_prelimit: ({along[0]:+.3f}, {along[1]:+.3f}) m/s\n'
                    f'correction_body_prelimit: ({correction[0]:+.3f}, {correction[1]:+.3f}) m/s\n'
                    f'v_forward_body: {setpoint.vx:.3f} m/s\n'
                    f'v_right_body: {setpoint.vy:.3f} m/s\n'
                    f'yaw_rate_body: {setpoint.yaw_rate:.3f} rad/s\n'
                    f'LINE_INPUT: {json.dumps(diagnostics, allow_nan=False)}\n', flush=True)
            else:
                print(f'MODE: HOLD\nreason: {self.core.reason}\n'
                      'v_forward_body: 0.000 m/s\nv_right_body: 0.000 m/s\n'
                      'yaw_rate_body: 0.000 rad/s\n'
                      f'LINE_INPUT: {json.dumps(diagnostics, allow_nan=False)}\n', flush=True)

    return MissionNode()


def main(args=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    rclpy.init(args=args)
    node = None
    failed = False
    try:
        node = create_ros_node()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        failed = True
        print(f'Mission node failed: {exc}')
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
