"""Comprehensive offline test suite for robot_vision (Stage 3).

Runs without ROS 2 or PX4 hardware, using the real OpenCV SVM weights
(letters-svm.xml.gz) and real replay images (f21.jpg - f27.jpg).
"""
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT))

from robot_vision.landing_node import LandingConfig, SvmLetterAdapter, draw, observation
from robot_vision.letter_detector import LetterDetector
from robot_vision.line_node import LineConfig, detect_line, encode_observation
from robot_vision.mission_node import (
    MavrosTelemetry,
    Mission,
    MissionConfig,
    image_to_body,
    mavros_target_fields,
    ned_to_enu,
    ned_yaw_to_enu,
)
from robot_vision.offline_debug import run_offline_debug

REPLAY_DIR = Path('/working_dir/c_1f6e130a3bcb03a3/raw_package/交接包/现有模型/replay')


def stamp_obj(t_sec):
    sec = int(t_sec)
    nanosec = int(round((t_sec - sec) * 1_000_000_000))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return SimpleNamespace(sec=sec, nanosec=nanosec)


def image_stub(width, height, t_sec):
    return SimpleNamespace(
        width=width,
        height=height,
        header=SimpleNamespace(stamp=stamp_obj(t_sec), frame_id='camera_optical_frame'),
    )


def make_svm_payload(t_sec, detections, width=640, height=480, status=None):
    if status is None:
        status = 'ok' if detections else 'no_target'
    stub = image_stub(width, height, t_sec)
    return json.loads(observation(stub, detections, status, stamp_obj(t_sec), {'inference_ms': 10.0, 'total_ms': 15.0}, 16.0))


def svm_det(letter, cx=319.5, cy=239.5, accepted=True, confidence=None):
    return {
        'class_id': {'A': 1, 'B': 2, 'C': 3, 'D': 4}.get(letter, -1),
        'class_name': letter,
        'classifier': 'SVM',
        'accepted': accepted,
        'confidence': confidence,
        'box_xyxy': [cx - 25.0, cy - 25.0, cx + 25.0, cy + 25.0],
        'center_xy': [cx, cy],
    }


def make_line_payload(t_sec, valid=True, cx=319.5, cy=239.5, tx=0.0, ty=-1.0, width=640, height=480):
    st = stamp_obj(t_sec)
    return {
        'header': {'stamp': {'sec': st.sec, 'nanosec': st.nanosec}, 'frame_id': 'camera_optical_frame'},
        'valid': valid,
        'center_x': cx if valid else None,
        'center_y': cy if valid else None,
        'tangent_x': tx if valid else None,
        'tangent_y': ty if valid else None,
        'image_width': width,
        'image_height': height,
    }


def set_ready_vehicle(mission, now, z=0.0, vx=0.0, vy=0.0, vz=0.0, yaw=0.0,
                      armed=False, offboard=False, auto_land=False, landed=True):
    v = mission.vehicle
    if mission.reference_resets is None and mission.state not in ('WAIT_READY', 'PRESTREAM', 'ARMING'):
        mission.reference_resets = v.reset_counters
    v.x, v.y, v.z = 0.0, 0.0, z
    v.vx, v.vy, v.vz = vx, vy, vz
    v.yaw = yaw
    v.estimate_valid = True
    v.armed = armed
    v.offboard = offboard
    v.auto_land = auto_land
    v.failsafe = False
    v.preflight_ok = True
    v.landed = landed
    v.position_received = now
    v.status_received = now
    v.landed_received = now
    v.altitude_local_up = -z
    v.agl = -z
    v.altitude_valid = True
    v.altitude_received = now


class TestSvmModelAndReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = SvmLetterAdapter(verify_sha256=True)

    def test_sha256_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / 'model'
            shutil.copytree(PKG_ROOT / 'models' / 'abcd_svm', dst)
            manifest = json.loads((dst / 'manifest.json').read_text(encoding='utf-8'))
            manifest['sha256'] = '0' * 64
            (dst / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaises(ValueError):
                LetterDetector(dst, verify_sha256=True)

    def test_missing_model_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                LetterDetector(tmp, verify_sha256=True)

    def test_real_replay_frames_abcd(self):
        if not REPLAY_DIR.is_dir():
            self.skipTest('Replay directory not present')
        expected = {
            'f21.jpg': ['B'],
            'f22.jpg': ['C', 'B'],
            'f23.jpg': ['C'],
            'f24.jpg': ['D', 'C'],
            'f25.jpg': ['D'],
            'f26.jpg': ['D'],
            'f27.jpg': ['A'],
        }
        for fname, exp in expected.items():
            img = cv2.imread(str(REPLAY_DIR / fname))
            self.assertIsNotNone(img, fname)
            dets, timing = self.adapter.predict(img)
            labels = [d['class_name'] for d in dets]
            self.assertEqual(labels, exp, f'{fname}: got {labels}')
            self.assertGreater(timing['total_ms'], 0.0)
            for d in dets:
                self.assertEqual(d['classifier'], 'SVM')
                self.assertIs(d['accepted'], True)
                self.assertIsNone(d['confidence'])
                self.assertEqual(len(d['box_xyxy']), 4)
                self.assertEqual(len(d['center_xy']), 2)
            # Ensure draw() handles confidence=None cleanly
            vis = draw(img, dets)
            self.assertEqual(vis.shape, img.shape)

    def test_multi_letter_frame_selection_and_non_target_ignore(self):
        if not REPLAY_DIR.is_dir():
            self.skipTest('Replay directory not present')
        f22 = cv2.imread(str(REPLAY_DIR / 'f22.jpg'))  # contains C and B
        dets, timing = self.adapter.predict(f22)
        h, w = f22.shape[:2]

        # Target B: should accept B only
        m_b = Mission(MissionConfig(target_letter='B', flight_enabled=False, debug_mode=True))
        payload = json.loads(observation(image_stub(w, h, 10.0), dets, 'ok', stamp_obj(10.0), timing, 10.0))
        m_b.update_target(payload, 10.0, 10.0)
        self.assertIsNotNone(m_b.target)
        self.assertIsNone(m_b.target.confidence)

        # Target A: f22 only has C and B -> must NOT accept
        m_a = Mission(MissionConfig(target_letter='A', flight_enabled=False, debug_mode=True))
        m_a.update_target(payload, 10.0, 10.0)
        self.assertIsNone(m_a.target)
        self.assertEqual(m_a.target_count, 0)

    def test_blank_frame_no_target(self):
        blank = np.full((480, 640, 3), 240, dtype=np.uint8)
        dets, _ = self.adapter.predict(blank)
        self.assertEqual(dets, [])


class TestLineDetectionAndCoords(unittest.TestCase):
    def test_straight_and_curved_lines(self):
        cfg = LineConfig()
        # Straight vertical black line
        gray = np.full((480, 640), 235, dtype=np.uint8)
        cv2.line(gray, (320, 20), (320, 460), 20, 18)
        det = detect_line(gray, cfg)
        self.assertTrue(det.valid, det.reason)
        self.assertAlmostEqual(det.center[0], 320.0, delta=4.0)
        self.assertLess(abs(det.tangent[0]), 0.15)
        self.assertLess(det.tangent[1], -0.9)

        # Right-shifted line -> body error_right > 0
        gray_r = np.full((480, 640), 235, dtype=np.uint8)
        cv2.line(gray_r, (420, 20), (420, 460), 20, 18)
        det_r = detect_line(gray_r, cfg)
        self.assertTrue(det_r.valid)
        m = Mission(MissionConfig(target_letter='A', flight_enabled=False, debug_mode=True, camera_yaw_deg=0.0))
        payload = json.loads(encode_observation(image_stub(640, 480, 5.0).header, 640, 480, det_r))
        m.update_line(payload, 5.0, 5.0)
        sp = m.preview(5.0, 5.0)
        self.assertEqual(sp.kind, 'velocity_xy')
        self.assertGreater(sp.vx, 0.0)  # forward
        self.assertGreater(sp.vy, 0.0)  # correct right

        # Blank image -> invalid line
        blank = np.full((480, 640), 235, dtype=np.uint8)
        det_blank = detect_line(blank, cfg)
        self.assertFalse(det_blank.valid)

    def test_camera_yaw_rotation(self):
        # 0 deg: image up (0, -1) -> body forward (1, 0); image right (1, 0) -> body right (0, 1)
        f, r = image_to_body((0.0, -1.0), 0.0)
        self.assertAlmostEqual(f, 1.0, places=6)
        self.assertAlmostEqual(r, 0.0, places=6)
        # +90 deg: image up (0, -1) -> body right (0, 1)
        f90, r90 = image_to_body((0.0, -1.0), 90.0)
        self.assertAlmostEqual(f90, 0.0, places=6)
        self.assertAlmostEqual(r90, 1.0, places=6)


class TestMissionLogicAndBugFixes(unittest.TestCase):
    def test_safe_defaults_and_target_validation(self):
        default_cfg = MissionConfig()
        self.assertFalse(default_cfg.flight_enabled)
        self.assertTrue(default_cfg.debug_mode)
        self.assertEqual(default_cfg.target_letter, '')
        with self.assertRaises(ValueError):
            default_cfg.validate()
        for bad in ('', 'E', '1', 'a', 'AB'):
            with self.assertRaises(ValueError):
                MissionConfig(target_letter=bad).validate()

    def test_debug_mode_zero_flight_actions(self):
        cfg = MissionConfig(target_letter='D', flight_enabled=False, debug_mode=True)
        m = Mission(cfg)
        m.update_target(make_svm_payload(10.0, [svm_det('D', 320.0, 200.0)]), 10.0, 10.0)
        sp = m.preview(10.0, 10.0)
        self.assertEqual(sp.actions, [])
        self.assertEqual(m.state, 'PREVIEW')
        # Forward error (above center -> y < 239.5 -> forward > 0)
        self.assertGreater(sp.vx, 0.0)

    def test_wrong_letter_interference_never_brakes(self):
        cfg = MissionConfig(target_letter='A', flight_enabled=True, debug_mode=False)
        m = Mission(cfg)
        m.enter('FOLLOW', 10.0, 'test')
        for i in range(15):
            t = 10.1 + i * 0.1
            set_ready_vehicle(m, t, z=-1.0, armed=True, offboard=True, landed=False)
            m.update_line(make_line_payload(t), t, t)
            m.update_target(make_svm_payload(t, [svm_det('B'), svm_det('C'), svm_det('D')]), t, t)
            m.tick(t, t)
        self.assertEqual(m.state, 'FOLLOW')
        self.assertEqual(m.target_count, 0)

    def test_ambiguous_duplicate_same_letter_rejected(self):
        cfg = MissionConfig(target_letter='A', flight_enabled=True, debug_mode=False)
        m = Mission(cfg)
        m.enter('ALIGN', 10.0, 'test')
        set_ready_vehicle(m, 10.1, z=-1.0, armed=True, offboard=True, landed=False)
        m.update_target(make_svm_payload(10.1, [svm_det('A', 300, 240), svm_det('A', 380, 240)]), 10.1, 10.1)
        self.assertIsNone(m.target)
        sp = m.tick(10.1, 10.1)
        self.assertEqual(sp.kind, 'position')  # hold position

    def test_bug1_observation_window_strict_ns_boundary(self):
        cfg = MissionConfig(
            target_letter='C', flight_enabled=True, debug_mode=False,
            observation_min_frames=5, observation_seconds=2.0,
        )
        m = Mission(cfg)
        m.enter('BRAKE', 11.0, 'test')
        # Settle in BRAKE for >= 0.5s to enter OBSERVE at ros_now = 12.0s exact
        for step_t in (11.4, 11.7, 12.0):
            set_ready_vehicle(m, step_t, z=-1.0, vx=0.0, vy=0.0, armed=True, offboard=True, landed=False)
            m.tick(step_t, step_t, ros_now_ns=int(round(step_t * 1_000_000_000)))
        self.assertEqual(m.state, 'OBSERVE')
        self.assertEqual(m.observation_start_ns, 12_000_000_000)

        # Frame BEFORE start (11.9s) -> must NOT count
        m.update_target(make_svm_payload(11.9, [svm_det('C')]), 12.01, 12.01)
        self.assertEqual(m.observation_frames, 0)

        # Frame AT EXACT start (12.0s == 12_000_000_000ns) -> must NOT count (strict >)!
        m.update_target(make_svm_payload(12.0, [svm_det('C')]), 12.02, 12.02)
        self.assertEqual(m.observation_frames, 0)

        # Duplicate frame (12.0s again) -> ignored
        m.update_target(make_svm_payload(12.0, [svm_det('C')]), 12.03, 12.03)
        self.assertEqual(m.observation_frames, 0)

        # 5 strictly newer frames -> should reach 5 and transition to ALIGN
        for k in range(1, 6):
            t = 12.0 + k * 0.12
            set_ready_vehicle(m, t, z=-1.0, vx=0.0, vy=0.0, armed=True, offboard=True, landed=False)
            m.update_target(make_svm_payload(t, [svm_det('C')]), t, t)
            # Duplicate of same frame must not double count
            m.update_target(make_svm_payload(t, [svm_det('C')]), t + 0.01, t + 0.01)
            # Out-of-order older frame must not count
            m.update_target(make_svm_payload(t - 0.05, [svm_det('C')]), t + 0.02, t + 0.02)
            self.assertEqual(m.observation_frames, k)
            m.tick(t, t, ros_now_ns=int(round(t * 1_000_000_000)))

        set_ready_vehicle(m, 12.7, z=-1.0, vx=0.0, vy=0.0, armed=True, offboard=True, landed=False)
        m.tick(12.7, 12.7, ros_now_ns=12_700_000_000)
        self.assertEqual(m.state, 'ALIGN')

    def test_bug2_target_jump_rejected_and_holds_zero_velocity(self):
        cfg = MissionConfig(target_letter='D', flight_enabled=True, debug_mode=False, target_jump_limit=0.35)
        m = Mission(cfg)
        m.enter('ALIGN', 10.0, 'test')
        set_ready_vehicle(m, 10.1, z=-1.0, vx=0.0, vy=0.0, armed=True, offboard=True, landed=False)
        # Accept centered target
        m.update_target(make_svm_payload(10.1, [svm_det('D', 319.5, 239.5)]), 10.1, 10.1)
        self.assertIsNotNone(m.target)
        last_valid_before_jump = m.align_last_valid_received
        m.tick(10.1, 10.1)

        # Sudden jump to top-right corner (600, 20): normalized distance > 1.0 > 0.35
        set_ready_vehicle(m, 10.2, z=-1.0, vx=0.0, vy=0.0, armed=True, offboard=True, landed=False)
        m.update_target(make_svm_payload(10.2, [svm_det('D', 600.0, 20.0)]), 10.2, 10.2)
        self.assertIsNone(m.target)
        self.assertEqual(m.align_last_valid_received, last_valid_before_jump)
        self.assertIsNone(m.stable_since)
        self.assertEqual(m.alignment_frames, 0)
        sp = m.tick(10.2, 10.2)
        self.assertEqual(sp.kind, 'position')  # holds position, does NOT chase corner!
        self.assertEqual((sp.vx, sp.vy), (0.0, 0.0))

        # Next frame returns to center -> immediately recovers
        set_ready_vehicle(m, 10.3, z=-1.0, vx=0.0, vy=0.0, armed=True, offboard=True, landed=False)
        m.update_target(make_svm_payload(10.3, [svm_det('D', 321.0, 240.0)]), 10.3, 10.3)
        self.assertIsNotNone(m.target)
        self.assertEqual(m.align_last_valid_received, 10.3)

    def test_expired_and_dropped_frames(self):
        cfg = MissionConfig(target_letter='A', flight_enabled=True, debug_mode=False, vision_timeout=0.5)
        m = Mission(cfg)
        m.enter('FOLLOW', 10.0, 'test')
        set_ready_vehicle(m, 10.5, z=-1.0, armed=True, offboard=True, landed=False)
        # Stale image (age 0.8s > 0.5s) -> rejected
        m.update_target(make_svm_payload(9.7, [svm_det('A')]), 10.5, 10.5)
        self.assertIsNone(m.target)
        # Future image (age -0.5s < -0.1s) -> rejected
        m.update_target(make_svm_payload(11.0, [svm_det('A')]), 10.5, 10.5)
        self.assertIsNone(m.target)

    def test_line_loss_holds_and_recovers(self):
        cfg = MissionConfig(target_letter='A', flight_enabled=True, debug_mode=False, line_confirm_count=3)
        m = Mission(cfg)
        m.enter('FOLLOW', 10.0, 'test')
        for i in range(3):
            t = 10.1 + i * 0.1
            set_ready_vehicle(m, t, z=-1.0, armed=True, offboard=True, landed=False)
            m.update_line(make_line_payload(t, valid=True), t, t)
        sp_ok = m.tick(10.3, 10.3)
        self.assertEqual(sp_ok.kind, 'velocity_xy')

        # Lose line -> must hold position immediately
        set_ready_vehicle(m, 10.4, z=-1.0, armed=True, offboard=True, landed=False)
        m.update_line(make_line_payload(10.4, valid=False), 10.4, 10.4)
        sp_lost = m.tick(10.4, 10.4)
        self.assertEqual(sp_lost.kind, 'position')
        self.assertEqual(m.line_count, 0)

    def test_align_target_loss_fallback_to_follow(self):
        cfg = MissionConfig(target_letter='B', flight_enabled=True, debug_mode=False, align_lost_seconds=2.0)
        m = Mission(cfg)
        m.enter('ALIGN', 10.0, 'test')
        # No target received for 2.1s -> should fall back to FOLLOW
        for i in range(1, 23):
            t = 10.0 + i * 0.1
            set_ready_vehicle(m, t, z=-1.0, armed=True, offboard=True, landed=False)
            sp = m.tick(t, t)
            if t < 12.0:
                self.assertEqual(m.state, 'ALIGN')
                self.assertEqual(sp.kind, 'position')
        self.assertEqual(m.state, 'FOLLOW')

    def test_full_end_to_end_state_machine_all_four_letters(self):
        for letter in ('A', 'B', 'C', 'D'):
            wrong = 'B' if letter != 'B' else 'A'
            cfg = MissionConfig(
                target_letter=letter,
                flight_enabled=True,
                debug_mode=False,
                prestream_seconds=1.5,
                pre_takeoff_seconds=1.0,
                takeoff_duration=2.0,
                hover_seconds=1.0,
                brake_seconds=0.5,
                observation_seconds=2.0,
                observation_min_frames=5,
                alignment_seconds=1.5,
                alignment_min_frames=3,
            )
            m = Mission(cfg)
            visited = [m.state]
            t = 10.0
            dt = 0.1
            z = 0.0
            armed = False
            offboard = False
            auto_land = False
            landed = True

            for _ in range(300):
                t = round(t + dt, 3)
                # Simulate PX4 responses
                set_ready_vehicle(
                    m, t, z=z, vx=0.0, vy=0.0, vz=0.0, yaw=0.0,
                    armed=armed, offboard=offboard, auto_land=auto_land, landed=landed,
                )
                # Always feed fresh line in HOVER/FOLLOW/WAIT_READY
                m.update_line(make_line_payload(t, valid=True), t, t)

                # Feed target messages depending on stage
                if m.state == 'WAIT_READY':
                    m.update_target(make_svm_payload(t, []), t, t)
                elif m.state == 'FOLLOW':
                    # First 3 ticks show wrong letter, then target letter
                    if t - m.entered < 0.35:
                        m.update_target(make_svm_payload(t, [svm_det(wrong)]), t, t)
                    else:
                        m.update_target(make_svm_payload(t, [svm_det(letter)]), t, t)
                elif m.state in ('BRAKE', 'OBSERVE', 'ALIGN'):
                    m.update_target(make_svm_payload(t, [svm_det(letter, 320.0, 240.0)]), t, t)

                sp = m.tick(t, t, ros_now_ns=int(round(t * 1_000_000_000)))
                if m.state != visited[-1]:
                    visited.append(m.state)

                if 'offboard' in sp.actions:
                    offboard = True
                if 'arm' in sp.actions:
                    armed = True
                    landed = False
                if 'land' in sp.actions:
                    auto_land = True
                    offboard = False
                if m.state == 'TAKEOFF':
                    z = max(-cfg.takeoff_height, z - 0.06)
                elif m.state == 'DESCEND':
                    z = min(-cfg.final_land_height, z + 0.05)
                elif m.state == 'AUTO_LAND' and auto_land:
                    z = min(0.0, z + 0.1)
                    if z >= -0.01:
                        landed = True
                        armed = False
                if m.state == 'DONE':
                    break

            expected_seq = [
                'WAIT_READY', 'PRESTREAM', 'ARMING', 'ARMED_HOLD', 'TAKEOFF',
                'HOVER', 'FOLLOW', 'BRAKE', 'OBSERVE', 'ALIGN', 'DESCEND', 'AUTO_LAND', 'DONE',
            ]
            self.assertEqual(visited, expected_seq, f'Letter {letter} state sequence mismatch: {visited}')

    def test_offline_debug_cli_pipeline(self):
        if not REPLAY_DIR.is_dir():
            self.skipTest('Replay directory not present')
        records = run_offline_debug(sorted(REPLAY_DIR.glob('*.jpg')), target_letter='D')
        self.assertEqual(len(records), 7)
        for rec in records:
            self.assertEqual(rec['actions'], [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
