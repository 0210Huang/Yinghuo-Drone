#!/usr/bin/env python3
"""Lightweight HTTP & MJPEG server for Firefly UAV Web GCS.

Uses Python standard library (ThreadingHTTPServer) for minimal CPU/RAM overhead
on Orange Pi Zero 2W.
"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from process_manager import LogBuffer, ProcessManager
from ros_bridge import RosBridge

STATIC_DIR = Path(__file__).resolve().parent / 'static'
MIME_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.png': 'image/png',
}


class GcsContext:
    def __init__(self, target_letter: str = 'B'):
        self.logger = LogBuffer(maxlen=400)
        self.proc_mgr = ProcessManager(self.logger)
        self.proc_mgr.target_letter = target_letter
        self.ros_bridge = RosBridge(self.logger.add, target_letter=target_letter)

    def start(self):
        self.logger.add('INFO', 'server', '萤火无人机网页控制台后台已启动')
        self.ros_bridge.start()

    def stop(self):
        self.ros_bridge.stop()


def make_handler(ctx: GcsContext):
    class GcsRequestHandler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):
            # Suppress noisy per-poll access logs
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload, status: int = 200):
            raw = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self._send_bytes(raw, 'application/json; charset=utf-8', status=status)

        def _read_json_body(self):
            length = int(self.headers.get('Content-Length', '0') or '0')
            if length <= 0 or length > 1_048_576:
                return {}
            data = self.rfile.read(length)
            try:
                return json.loads(data.decode('utf-8'))
            except Exception:
                return {}

        def _serve_static(self, rel_path: str):
            clean = rel_path.lstrip('/') or 'index.html'
            target = (STATIC_DIR / clean).resolve()
            if STATIC_DIR.resolve() not in target.parents and target != STATIC_DIR.resolve():
                self._send_json({'ok': False, 'message': 'Forbidden'}, status=HTTPStatus.FORBIDDEN)
                return
            if not target.is_file():
                self._send_json({'ok': False, 'message': 'Not Found'}, status=HTTPStatus.NOT_FOUND)
                return
            mime = MIME_TYPES.get(target.suffix.lower(), 'application/octet-stream')
            self._send_bytes(target.read_bytes(), mime)

        def _stream_mjpeg(self, view: str):
            boundary = b'frame'
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Connection', 'close')
            self.end_headers()

            interval = 0.1  # ~10 FPS cap to keep Orange Pi CPU low
            try:
                while True:
                    t0 = time.monotonic()
                    jpg = ctx.ros_bridge.get_jpeg_frame(view)
                    if jpg:
                        header = (
                            b'--' + boundary + b'\r\n'
                            b'Content-Type: image/jpeg\r\n'
                            b'Content-Length: ' + str(len(jpg)).encode('ascii') + b'\r\n\r\n'
                        )
                        self.wfile.write(header)
                        self.wfile.write(jpg)
                        self.wfile.write(b'\r\n')
                        self.wfile.flush()
                    elapsed = time.monotonic() - t0
                    sleep_s = interval - elapsed
                    if sleep_s > 0.005:
                        time.sleep(sleep_s)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

        def _collect_preflight(self):
            tel = ctx.ros_bridge.get_telemetry()
            proc = ctx.proc_mgr.get_status()
            logs = ctx.logger.get(since_seq=0)

            summary_mask = None
            has_local_pos_err = False
            local_pos_err_age = None
            last_summary_idx = -1
            last_local_err_idx = -1
            last_arm_deny = None

            # Parse recent mavros log lines from memory buffer first
            mav_lines = [item for item in logs if item.get('source') == 'mavros']
            # Fallback: also read tail of latest ~/.ros/log/mavros_node_*.log if buffer has no summary yet
            raw_lines = [item.get('message', '') for item in mav_lines[-120:]]
            if not any('11047904' in ln or '13835193' in ln for ln in raw_lines):
                try:
                    ros_log_dir = Path.home() / '.ros' / 'log'
                    cand = sorted(ros_log_dir.glob('mavros_node_*.log'), key=lambda p: p.stat().st_mtime, reverse=True)
                    if cand:
                        raw_lines = cand[0].read_text(encoding='utf-8', errors='ignore').splitlines()[-120:]
                except Exception:
                    pass

            for idx, msg in enumerate(raw_lines):
                if 'EVENT 11047904' in msg:
                    m = re.search(r'args\s+([-\d]+)', msg)
                    if m:
                        parts = [p for p in m.group(1).split('-') if p != '']
                        # In PX4 commander_arming_check_summary, byte index 11 (0-based) is mode_can_arm high byte (127=0x7F ok, 5=0x05 offboard blocked)
                        if len(parts) >= 12:
                            try:
                                summary_mask = int(parts[11])
                                last_summary_idx = idx
                            except ValueError:
                                pass
                if 'EVENT 13835193' in msg:
                    last_local_err_idx = idx
                if 'EVENT 133277' in msg:
                    last_arm_deny = msg

            # If local_pos error appeared at or after the latest summary, it is active
            if last_local_err_idx >= 0 and (last_summary_idx < 0 or last_local_err_idx >= last_summary_idx - 2):
                has_local_pos_err = True

            offboard_armable = None
            if summary_mask is not None:
                # bit 4/5/6 present in 127 (0x7F), absent in 5 (0x05) or 1 (0x01)
                offboard_armable = (summary_mask >= 64) and (not has_local_pos_err)

            return {
                'telemetry': tel,
                'nodes': proc['nodes'],
                'target_letter': proc['target_letter'],
                'server_time': time.strftime('%H:%M:%S'),
                'px4_check': {
                    'summary_mask': summary_mask,
                    'has_local_pos_err': has_local_pos_err,
                    'offboard_armable': offboard_armable,
                    'last_arm_deny': bool(last_arm_deny),
                },
            }

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == '/' or path == '/index.html':
                self._serve_static('index.html')
                return
            if path in ('/preflight', '/preflight.html'):
                self._serve_static('preflight.html')
                return
            if path in ('/style.css', '/app.js'):
                self._serve_static(path.lstrip('/'))
                return
            if path == '/api/preflight':
                self._send_json(self._collect_preflight())
                return
            if path == '/api/telemetry':
                tel = ctx.ros_bridge.get_telemetry()
                proc = ctx.proc_mgr.get_status()
                self._send_json({
                    'telemetry': tel,
                    'nodes': proc['nodes'],
                    'target_letter': proc['target_letter'],
                    'takeoff_mode': proc['takeoff_mode'],
                    'params_file': proc['params_file'],
                    'server_time': time.strftime('%H:%M:%S'),
                })
                return
            if path == '/api/logs':
                try:
                    since = int((qs.get('since') or ['0'])[0])
                except ValueError:
                    since = 0
                self._send_json({'items': ctx.logger.get(since_seq=since)})
                return
            if path == '/api/takeoff_mode':
                tel = ctx.ros_bridge.get_telemetry()
                if tel.get('armed') is True:
                    self._send_json({'ok': False, 'message': '飞控当前已解锁，禁止切换起飞模式！请先降落并上锁。'}, status=400)
                    return
                mode = body.get('mode', '')
                res = ctx.proc_mgr.set_takeoff_mode(mode)
                if res.get('ok') and tel.get('mission_stage') == 'STANDBY':
                    ctx.proc_mgr.stop_managed('mission_node')
                    ctx.proc_mgr.start_standby_mission()
                    res['message'] += '（已自动刷新待命任务节点）'
                self._send_json(res, status=200 if res.get('ok') else 400)
                return

            if path == '/api/params':
                self._send_json(ctx.proc_mgr.read_params())
                return
            if path == '/api/stream':
                view = (qs.get('view') or ['raw'])[0]
                self._stream_mjpeg(view)
                return
            if path == '/api/snapshot':
                view = (qs.get('view') or ['raw'])[0]
                jpg = ctx.ros_bridge.get_jpeg_frame(view)
                if not jpg:
                    self._send_json({'ok': False, 'message': '图像编码不可用'}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                self._send_bytes(jpg, 'image/jpeg')
                return

            self._send_json({'ok': False, 'message': 'Not Found'}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path
            body = self._read_json_body()

            if path == '/api/target':
                letter = body.get('letter', '')
                res = ctx.proc_mgr.set_target_letter(letter)
                if res.get('ok'):
                    ctx.ros_bridge.target_letter = res['target_letter']
                    tel = ctx.ros_bridge.get_telemetry()
                    if tel.get('mission_stage') == 'STANDBY' and tel.get('armed') is not True:
                        ctx.proc_mgr.stop_managed('mission_node')
                        ctx.proc_mgr.start_standby_mission()
                self._send_json(res, status=200 if res.get('ok') else 400)
                return

            if path == '/api/takeoff_mode':
                tel = ctx.ros_bridge.get_telemetry()
                if tel.get('armed') is True:
                    self._send_json({'ok': False, 'message': '飞控当前已解锁，禁止切换起飞模式！请先降落并上锁。'}, status=400)
                    return
                mode = body.get('mode', '')
                res = ctx.proc_mgr.set_takeoff_mode(mode)
                if res.get('ok') and tel.get('mission_stage') == 'STANDBY':
                    ctx.proc_mgr.stop_managed('mission_node')
                    ctx.proc_mgr.start_standby_mission()
                    res['message'] += '（已自动刷新待命任务节点）'
                self._send_json(res, status=200 if res.get('ok') else 400)
                return

            if path == '/api/params':
                updates = body.get('params') if isinstance(body.get('params'), dict) else body
                res = ctx.proc_mgr.update_params(updates)
                self._send_json(res, status=200 if res.get('ok') else 400)
                return

            if path == '/api/action':
                action = str(body.get('action', '')).strip()
                if action == 'connect_fcu':
                    res = ctx.proc_mgr.connect_fcu()
                elif action == 'start_camera':
                    res = ctx.proc_mgr.start_camera()
                elif action == 'start_vision':
                    res = ctx.proc_mgr.start_vision()
                elif action == 'start_ground_debug':
                    res = ctx.proc_mgr.start_ground_debug()
                elif action == 'stop_ground_debug':
                    res = ctx.proc_mgr.stop_ground_debug()
                elif action == 'start_mission':
                    confirmed = bool(body.get('confirmed', False))
                    if not confirmed:
                        res = {'ok': False, 'message': '缺少现场人工安全确认，禁止启动自动飞行任务'}
                    else:
                        tel = ctx.ros_bridge.get_telemetry()
                        stage = str(tel.get('mission_stage') or '').upper()
                        active_stages = {
                            'WAIT_READY', 'PRESTREAM', 'ARMING', 'ARMED_HOLD',
                            'TAKEOFF', 'HOVER', 'FOLLOW', 'BRAKE', 'OBSERVE',
                            'ALIGN', 'DESCEND', 'AUTO_LAND', 'RECOVERY_LAND',
                        }
                        if stage in active_stages:
                            res = {
                                'ok': False,
                                'message': f'任务已在运行中（当前阶段: {stage}），无需重复点击启动',
                            }
                        elif (
                            stage == 'STANDBY'
                            and str(tel.get('mission_target_letter') or '').upper() == ctx.proc_mgr.target_letter
                        ):
                            trig = ctx.ros_bridge.trigger_mission_start()
                            if trig.get('ok'):
                                res = trig
                            else:
                                res = ctx.proc_mgr.start_auto_mission(confirmed=True)
                        elif stage in ('DONE', 'ABORT', ''):
                            res = ctx.proc_mgr.start_auto_mission(confirmed=True)
                        else:
                            res = ctx.proc_mgr.start_auto_mission(confirmed=True)
                elif action == 'request_land':
                    res = ctx.ros_bridge.request_auto_land()
                elif action == 'restart_vision':
                    ctx.proc_mgr.stop_managed('line_node')
                    ctx.proc_mgr.stop_managed('landing_node')
                    res = ctx.proc_mgr.start_vision()
                elif action == 'stop_all_nodes':
                    if ctx.ros_bridge.get_telemetry().get('armed') is True:
                        res = {'ok': False, 'message': '飞控当前处于已解锁状态 (ARMED)，禁止直接停止节点！请先降落并上锁。'}
                    else:
                        res = ctx.proc_mgr.stop_all_managed()
                elif action == 'shutdown_gcs':
                    if ctx.ros_bridge.get_telemetry().get('armed') is True:
                        res = {'ok': False, 'message': '飞控当前处于已解锁状态 (ARMED)，禁止关闭控制台！请先降落并上锁。'}
                    else:
                        stop_res = ctx.proc_mgr.stop_all_managed()
                        res = {'ok': True, 'message': f'正在退出网页控制台（{stop_res["message"]}）'}
                        self._send_json(res, status=200)
                        import threading
                        threading.Timer(0.4, self.server.shutdown).start()
                        return
                else:
                    res = {'ok': False, 'message': f'未知操作: {action}'}
                self._send_json(res, status=200 if res.get('ok') else 400)
                return

            self._send_json({'ok': False, 'message': 'Not Found'}, status=HTTPStatus.NOT_FOUND)

    return GcsRequestHandler


def main():
    parser = argparse.ArgumentParser(description='Firefly UAV Web GCS Server')
    parser.add_argument('--host', default='0.0.0.0', help='Bind host address')
    parser.add_argument('--port', type=int, default=8080, help='Bind TCP port')
    parser.add_argument('--target', default='B', help='Default target letter (A/B/C/D)')
    args = parser.parse_args()

    ctx = GcsContext(target_letter=args.target.upper())
    ctx.start()

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((args.host, args.port), make_handler(ctx))
    server.daemon_threads = True

    def _shutdown(signum, frame):
        ctx.stop()
        import threading
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(f'[yinghuo_web_gcs] Listening on {args.host}:{args.port} (ROS_DOMAIN_ID={os.environ.get("ROS_DOMAIN_ID", "default")})', flush=True)
    try:
        server.serve_forever()
    finally:
        ctx.stop()
        server.server_close()


if __name__ == '__main__':
    main()
