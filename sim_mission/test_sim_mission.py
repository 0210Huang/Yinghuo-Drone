"""Offline unit & map-vision tests for sim_mission/mission.py (Stage 4)."""
from pathlib import Path
import sys
import unittest

import cv2

SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR))

from mission import SimMissionConfig, SimMissionCore, detect_sim_line, scan_qr_digits

MAPS_DIR = Path('/working_dir/c_1f6e130a3bcb03a3/raw_package/firefly_lab_unpacked/firefly-lab-v5.3.1/runtime/maps')


class TestSimVisionAndStateMachine(unittest.TestCase):
    def test_real_sim_maps_qr_and_line_detection(self):
        if not MAPS_DIR.is_dir():
            self.skipTest('Firefly lab maps not unpacked')
        det = cv2.QRCodeDetector()

        # 1. recognition.png should detect digit "7" and black line
        rec = cv2.imread(str(MAPS_DIR / 'recognition.png'), cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(rec)
        qrs = scan_qr_digits(rec, det)
        self.assertEqual([q['digit'] for q in qrs], ['7'])
        line = detect_sim_line(rec, qr_items=qrs)
        self.assertTrue(line['valid'], line['reason'])

        # 2. digit-challenge.png should detect both "7" and "1" (distractor + target)
        dc = cv2.imread(str(MAPS_DIR / 'digit-challenge.png'), cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(dc)
        qrs_dc = scan_qr_digits(dc, det)
        digits_dc = sorted(q['digit'] for q in qrs_dc)
        self.assertIn('7', digits_dc)
        self.assertIn('1', digits_dc)
        line_dc = detect_sim_line(dc, qr_items=qrs_dc)
        self.assertTrue(line_dc['valid'], line_dc['reason'])

    def test_sim_state_machine_ignores_wrong_digit_and_lands_on_target(self):
        cfg = SimMissionConfig(target_digit='7', takeoff_height=1.5, hover_seconds=0.5)
        core = SimMissionCore(cfg)
        origin = (0.0, 0.0, 0.0)
        x, y, z = 0.0, 0.0, 0.0
        vx, vy, vz = 0.0, 0.0, 0.0
        yaw = 0.0
        t = 10.0
        dt = 0.05
        seq = 0
        visited = [core.state]
        landed_reason = ''

        for step_idx in range(400):
            t = round(t + dt, 3)
            seq += 1
            # Build observation
            qrs = []
            if core.state == 'FOLLOW':
                if t - core.entered < 0.5:
                    # Distractor digit "3" must NOT trigger brake
                    qrs = [{'digit': '3', 'center': (320.0, 240.0), 'box': (280, 200, 360, 280)}]
                else:
                    qrs = [{'digit': '7', 'center': (320.0, 240.0), 'box': (280, 200, 360, 280)}]
            elif core.state in ('BRAKE', 'OBSERVE', 'ALIGN'):
                qrs = [{'digit': '7', 'center': (320.0, 240.0), 'box': (280, 200, 360, 280)}]

            obs = {
                'seq': seq,
                'stamp': t,
                'width': 640,
                'height': 480,
                'qrs': qrs,
                'line': {'valid': True, 'center': (320.0, 240.0), 'tangent': (0.0, -1.0)},
            }
            vel, yaw_cmd, should_land, land_reason = core.step(
                t, dt, (x, y, z), (vx, vy, vz), yaw, origin, obs
            )
            if core.state != visited[-1]:
                visited.append(core.state)
            if should_land:
                landed_reason = land_reason
                break
            vx, vy, vz = vel
            x += vx * dt
            y += vy * dt
            z += vz * dt
            yaw = yaw_cmd

        self.assertEqual(visited, ['TAKEOFF', 'HOVER', 'FOLLOW', 'BRAKE', 'OBSERVE', 'ALIGN', 'DESCEND'])
        self.assertIn('7', landed_reason)

    def test_sim_line_loss_holds_position(self):
        cfg = SimMissionConfig(target_digit='7')
        core = SimMissionCore(cfg)
        core.enter('FOLLOW', 10.0, 'test')
        obs_lost = {'seq': 1, 'stamp': 10.1, 'width': 640, 'height': 480, 'qrs': [], 'line': {'valid': False}}
        vel, _, should_land, _ = core.step(10.1, 0.05, (0, 0, -1.5), (0, 0, 0), 0.0, (0, 0, 0), obs_lost)
        self.assertEqual((vel[0], vel[1]), (0.0, 0.0))
        self.assertFalse(should_land)


if __name__ == '__main__':
    unittest.main(verbosity=2)
