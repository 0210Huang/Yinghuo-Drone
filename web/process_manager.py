"""Process & parameter manager for Orange Pi Firefly UAV Web GCS.

Detects existing external ROS 2 nodes before launching to prevent duplicate
camera (/dev/video1) or serial (/dev/ttyUSB0) conflicts. Never kills external
flight processes automatically.
"""
from collections import deque
import datetime
import os
from pathlib import Path
import signal
import subprocess
import threading
from typing import Any, Callable, Dict, List

import yaml

HUANG_HOME = Path(os.environ.get('HUANG_HOME', str(Path.home() / 'Huang')))
WS_DIR = Path(os.environ.get('YINGHUO_WS', str(HUANG_HOME / 'yinghuo_ws')))
DEFAULT_PARAMS_PATH = WS_DIR / 'src' / 'robot_vision' / 'config' / 'mission_params.yaml'
LOCAL_FALLBACK_PARAMS = Path(__file__).resolve().parents[1] / 'robot_vision' / 'config' / 'mission_params.yaml'

ENV_SETUP_PREFIX = (
    'set -e; '
    'source /opt/ros/jazzy/setup.bash; '
    '[ -f "$HOME/Huang/yinghuo_ws/install/setup.bash" ] && source "$HOME/Huang/yinghuo_ws/install/setup.bash"; '
    'export H="$HOME/Huang/deps/root"; '
    'export LD_LIBRARY_PATH="$H/opt/ros/jazzy/lib:$H/usr/lib:$H/usr/lib/aarch64-linux-gnu:$H/usr/lib/aarch64-linux-gnu/blas:$H/usr/lib/aarch64-linux-gnu/lapack:/opt/ros/jazzy/lib:/usr/lib/aarch64-linux-gnu:/usr/lib/aarch64-linux-gnu/blas:/usr/lib/aarch64-linux-gnu/lapack:${LD_LIBRARY_PATH:-}"; '
    'export PYTHONPATH="$H/opt/ros/jazzy/lib/python3.12/site-packages:$HOME/test/python_deps:${PYTHONPATH:-}"; '
    'export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-41}"; '
)

MAVROS_ENV_PREFIX = (
    'set -e; '
    'unset LD_LIBRARY_PATH PYTHONPATH; '
    'source /opt/ros/jazzy/setup.bash; '
    'export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-41}"; '
)

TUNABLE_SCHEMA = [
    {'key': 'takeoff_height', 'section': 'mission_node', 'label': '起飞高度 (m)', 'type': 'float', 'min': 0.35, 'max': 2.5, 'step': 0.05, 'restart': 'mission_node'},
    {'key': 'forward_speed', 'section': 'mission_node', 'label': '巡线前进速度 (m/s)', 'type': 'float', 'min': 0.05, 'max': 0.35, 'step': 0.01, 'restart': 'mission_node'},
    {'key': 'camera_yaw_deg', 'section': 'mission_node', 'label': '相机安装角度 (deg)', 'type': 'float', 'min': -180.0, 'max': 180.0, 'step': 1.0, 'restart': 'mission_node'},
    {'key': 'threshold', 'section': 'line_node', 'label': '黑线识别阈值 (0-255)', 'type': 'int', 'min': 20, 'max': 200, 'step': 5, 'restart': 'line_node'},
    {'key': 'line_kp', 'section': 'mission_node', 'label': '巡线纠偏系数 (line_kp)', 'type': 'float', 'min': 0.0, 'max': 1.0, 'step': 0.02, 'restart': 'mission_node'},
    {'key': 'align_kp', 'section': 'mission_node', 'label': '字母对准系数 (align_kp)', 'type': 'float', 'min': 0.0, 'max': 1.0, 'step': 0.02, 'restart': 'mission_node'},
    {'key': 'alignment_error', 'section': 'mission_node', 'label': '降落对准容差 (归一化)', 'type': 'float', 'min': 0.03, 'max': 0.25, 'step': 0.01, 'restart': 'mission_node'},
    {'key': 'observation_min_frames', 'section': 'mission_node', 'label': '字母确认帧数', 'type': 'int', 'min': 1, 'max': 10, 'step': 1, 'restart': 'mission_node'},
]


class LogBuffer:
    def __init__(self, maxlen: int = 350):
        self._buf = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._seq = 0

    def add(self, level: str, source: str, message: str):
        ts = datetime.datetime.now().strftime('%H:%M:%S')
        with self._lock:
            self._seq += 1
            self._buf.append({
                'seq': self._seq,
                'time': ts,
                'level': level,
                'source': source,
                'message': str(message).strip(),
            })

    def get(self, since_seq: int = 0) -> List[Dict[str, Any]]:
        with self._lock:
            return [item for item in self._buf if item['seq'] > since_seq]


class ProcessManager:
    """Manages ROS 2 nodes launched from Web GCS while respecting external nodes."""

    PATTERNS = {
        'mavros': 'mavros_node',
        'camera_node': 'robot_vision/camera_node|camera_node',
        'line_node': 'robot_vision/line_node|line_node',
        'landing_node': 'robot_vision/landing_node|landing_node',
        'mission_node': 'robot_vision/mission_node|mission_node',
    }

    def __init__(self, logger: LogBuffer):
        self.logger = logger
        self.lock = threading.Lock()
        self.procs: Dict[str, subprocess.Popen] = {}
        self.target_letter = 'B'
        self.params_path = DEFAULT_PARAMS_PATH if DEFAULT_PARAMS_PATH.is_file() else LOCAL_FALLBACK_PARAMS
        self.takeoff_mode = self._load_takeoff_mode()
        self._ext_cache: Dict[str, bool] = {k: False for k in self.PATTERNS}
        self._ext_cache_ts: float = 0.0

    def _scan_proc_cmdlines(self) -> Dict[int, str]:
        """Pure-Python /proc scan (zero subprocess forks on Orange Pi)."""
        result: Dict[int, str] = {}
        proc_root = Path('/proc')
        if not proc_root.is_dir():
            return result
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                raw = (entry / 'cmdline').read_bytes()
                if raw:
                    result[int(entry.name)] = raw.replace(b'\x00', b' ').decode('utf-8', errors='ignore')
            except Exception:
                continue
        return result

    def _detect_external(self, name: str, cmdlines: Dict[int, str] = None) -> bool:
        keywords = self.PATTERNS.get(name, name).split('|')
        my_pid = os.getpid()
        proc = self.procs.get(name)
        managed_pid = proc.pid if (proc is not None and proc.poll() is None) else -1
        if cmdlines is None:
            cmdlines = self._scan_proc_cmdlines()
        for pid, cmd in cmdlines.items():
            if pid == my_pid or pid == managed_pid:
                continue
            if any(kw in cmd for kw in keywords):
                return True
        return False

    def get_status(self) -> Dict[str, Any]:
        import time as _time
        now = _time.monotonic()
        if now - self._ext_cache_ts >= 3.0:
            cmdlines = self._scan_proc_cmdlines()
            new_ext = {}
            for name in self.PATTERNS:
                new_ext[name] = self._detect_external(name, cmdlines)
            self._ext_cache = new_ext
            self._ext_cache_ts = now

        status = {}
        with self.lock:
            for name in self.PATTERNS:
                proc = self.procs.get(name)
                if proc is not None and proc.poll() is None:
                    status[name] = 'managed'
                elif self._ext_cache.get(name, False):
                    status[name] = 'external'
                else:
                    status[name] = 'stopped'
        return {
            'nodes': status,
            'target_letter': self.target_letter,
            'takeoff_mode': self.takeoff_mode,
            'params_file': str(self.params_path),
        }

    def _spawn(self, name: str, cmd: str, env_prefix: str = ENV_SETUP_PREFIX) -> Dict[str, Any]:
        with self.lock:
            proc = self.procs.get(name)
            if proc is not None and proc.poll() is None:
                msg = f'{name} 已由控制台启动并运行中，无需重复启动'
                self.logger.add('INFO', name, msg)
                return {'ok': True, 'message': msg}
            if self._detect_external(name):
                msg = f'检测到外部终端已运行 {name}，为避免设备冲突已复用现有进程'
                self.logger.add('WARN', name, msg)
                return {'ok': True, 'message': msg}

            full_cmd = env_prefix + cmd
            p = subprocess.Popen(
                ['bash', '-lc', full_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                preexec_fn=os.setsid,
            )
            self.procs[name] = p
            self.logger.add('INFO', name, f'已启动 {name} (PID={p.pid})')

            def reader(proc_obj, node_name):
                log_fp = None
                if node_name == 'mission_node':
                    try:
                        log_dir = HUANG_HOME / 'logs'
                        log_dir.mkdir(parents=True, exist_ok=True)
                        log_fp = open(log_dir / 'latest_mission.log', 'w', encoding='utf-8', buffering=1)
                    except Exception:
                        log_fp = None
                try:
                    for line in proc_obj.stdout:
                        clean = line.strip()
                        if clean:
                            lvl = 'ERROR' if ('ERROR' in clean or 'Traceback' in clean or 'failed' in clean.lower()) else 'INFO'
                            self.logger.add(lvl, node_name, clean[:260])
                            if log_fp is not None:
                                try:
                                    log_fp.write(f'[{datetime.datetime.now().strftime("%H:%M:%S")}] {clean}\n')
                                    log_fp.flush()
                                    os.fsync(log_fp.fileno())
                                except Exception:
                                    pass
                except Exception:
                    pass
                finally:
                    if log_fp is not None:
                        try:
                            log_fp.close()
                        except Exception:
                            pass
                code = proc_obj.wait()
                self.logger.add('WARN' if code != 0 else 'INFO', node_name, f'{node_name} 已退出 (code={code})')

            threading.Thread(target=reader, args=(p, name), daemon=True).start()
            return {'ok': True, 'message': f'已启动 {name}'}

    def stop_managed(self, name: str) -> Dict[str, Any]:
        with self.lock:
            proc = self.procs.get(name)
            if proc is None or proc.poll() is not None:
                if self._detect_external(name):
                    msg = f'{name} 属于外部终端启动的进程，控制台不会擅自终止外部飞行程序'
                    self.logger.add('WARN', name, msg)
                    return {'ok': False, 'message': msg}
                return {'ok': True, 'message': f'{name} 当前未运行'}
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGINT)
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                self.logger.add('INFO', name, f'已停止控制台管理的 {name}')
                return {'ok': True, 'message': f'已停止 {name}'}
            except Exception as exc:
                msg = f'停止 {name} 失败: {exc}'
                self.logger.add('ERROR', name, msg)
                return {'ok': False, 'message': msg}

    def _load_takeoff_mode(self) -> str:
        try:
            if self.params_path.is_file():
                data = yaml.safe_load(self.params_path.read_text(encoding='utf-8')) or {}
                mode = str(data.get('mission_node', {}).get('ros__parameters', {}).get('takeoff_mode', 'position')).strip()
                if mode in ('position', 'hybrid'):
                    return mode
        except Exception:
            pass
        return 'position'

    def set_takeoff_mode(self, mode: str) -> Dict[str, Any]:
        mode = str(mode).strip().lower()
        if mode not in ('position', 'hybrid'):
            return {'ok': False, 'message': f'非法起飞模式: {mode}，仅支持 position / hybrid'}
        self.takeoff_mode = mode
        label = '方案A（位置闭环直起）' if mode == 'position' else '方案B（先速度脱盲再位置起飞）'
        try:
            if self.params_path.is_file():
                data = yaml.safe_load(self.params_path.read_text(encoding='utf-8')) or {}
                sec = data.setdefault('mission_node', {}).setdefault('ros__parameters', {})
                sec['takeoff_mode'] = mode
                self.params_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
        except Exception as exc:
            self.logger.add('WARN', 'params', f'保存起飞模式到 YAML 失败: {exc}')
        self.logger.add('INFO', 'gcs', f'已切换起飞模式: {label}')
        return {'ok': True, 'takeoff_mode': mode, 'message': f'起飞模式已切换为 {label}'}

    def set_target_letter(self, letter: str) -> Dict[str, Any]:
        letter = str(letter).strip().upper()
        if letter not in ('A', 'B', 'C', 'D'):
            return {'ok': False, 'message': f'非法目标字母: {letter}，仅支持 A/B/C/D'}
        self.target_letter = letter
        self.logger.add('INFO', 'gcs', f'已选择本次目标字母: {letter}')
        return {'ok': True, 'target_letter': letter, 'message': f'目标字母已设为 {letter}'}

    def connect_fcu(self) -> Dict[str, Any]:
        launch_file = WS_DIR / 'mavros_minimal.launch.py'
        if not launch_file.is_file():
            launch_file = WS_DIR / 'src' / 'robot_vision' / 'launch' / 'mavros_minimal.launch.py'
        cmd = f'ros2 launch "{launch_file}" fcu_url:=serial:///dev/ttyUSB0:460800'
        return self._spawn('mavros', cmd, env_prefix=MAVROS_ENV_PREFIX)

    def start_camera(self) -> Dict[str, Any]:
        cmd = (
            f'ros2 run robot_vision camera_node --ros-args '
            f'--params-file "{self.params_path}" -p device:=/dev/video1 -p pixel_format:=MJPG'
        )
        return self._spawn('camera_node', cmd)

    def start_vision(self) -> Dict[str, Any]:
        r1 = self._spawn(
            'line_node',
            f'ros2 run robot_vision line_node --ros-args --params-file "{self.params_path}" -p publish_debug:=true',
        )
        r2 = self._spawn(
            'landing_node',
            f'nice -n 5 ros2 run robot_vision landing_node --ros-args --params-file "{self.params_path}" -p publish_debug:=true',
        )
        r3 = self.start_standby_mission()
        return {
            'ok': r1['ok'] and r2['ok'],
            'message': f"黑线: {r1['message']}；字母: {r2['message']}；待命: {r3['message']}",
        }

    def start_standby_mission(self) -> Dict[str, Any]:
        """Pre-warm mission_node in safe STANDBY state (zero PX4 output until triggered)."""
        mission_bin = WS_DIR / 'install' / 'robot_vision' / 'lib' / 'robot_vision' / 'mission_node'
        runner = f'"{mission_bin}"' if mission_bin.is_file() else 'ros2 run robot_vision mission_node'
        cmd = (
            f'{runner} --ros-args --params-file "{self.params_path}" '
            f'-p target_letter:={self.target_letter} -p takeoff_mode:={self.takeoff_mode} '
            f'-p debug_mode:=false -p flight_enabled:=true -p standby_mode:=true'
        )
        return self._spawn('mission_node', cmd)

    def start_ground_debug(self) -> Dict[str, Any]:
        cmd = (
            f'ros2 run robot_vision mission_node --ros-args --params-file "{self.params_path}" '
            f'-p target_letter:={self.target_letter} -p debug_mode:=true -p flight_enabled:=false'
        )
        return self._spawn('mission_node', cmd)

    def stop_ground_debug(self) -> Dict[str, Any]:
        return self.stop_managed('mission_node')

    def stop_all_managed(self) -> Dict[str, Any]:
        stopped = []
        skipped_external = []
        for name in ('mission_node', 'landing_node', 'line_node', 'camera_node', 'mavros'):
            with self.lock:
                proc = self.procs.get(name)
                is_managed = proc is not None and proc.poll() is None
            if is_managed:
                r = self.stop_managed(name)
                if r.get('ok'):
                    stopped.append(name)
            elif self._detect_external(name):
                skipped_external.append(name)
        parts = []
        if stopped:
            parts.append(f'已停止: {", ".join(stopped)}')
        else:
            parts.append('无正在运行的控制台托管节点')
        if skipped_external:
            parts.append(f'未触动外部终端进程: {", ".join(skipped_external)}')
        msg = '；'.join(parts)
        self.logger.add('INFO', 'gcs', msg)
        return {'ok': True, 'stopped': stopped, 'skipped_external': skipped_external, 'message': msg}

    def start_auto_mission(self, confirmed: bool = False) -> Dict[str, Any]:
        if not confirmed:
            return {'ok': False, 'message': '缺少现场人工安全确认，禁止启动自动飞行任务'}
        # Stop any managed ground-debug mission_node first so only one mission_node runs
        with self.lock:
            proc = self.procs.get('mission_node')
            running_managed = proc is not None and proc.poll() is None
        if running_managed:
            self.stop_managed('mission_node')
        mission_bin = WS_DIR / 'install' / 'robot_vision' / 'lib' / 'robot_vision' / 'mission_node'
        runner = f'"{mission_bin}"' if mission_bin.is_file() else 'ros2 run robot_vision mission_node'
        cmd = (
            f'{runner} --ros-args --params-file "{self.params_path}" '
            f'-p target_letter:={self.target_letter} -p takeoff_mode:={self.takeoff_mode} '
            f'-p debug_mode:=false -p flight_enabled:=true'
        )
        return self._spawn('mission_node', cmd)

    def read_params(self) -> Dict[str, Any]:
        if not self.params_path.is_file():
            return {'ok': False, 'message': f'参数文件不存在: {self.params_path}', 'items': []}
        data = yaml.safe_load(self.params_path.read_text(encoding='utf-8')) or {}
        items = []
        for spec in TUNABLE_SCHEMA:
            sec = data.get(spec['section'], {}).get('ros__parameters', {})
            items.append({**spec, 'value': sec.get(spec['key'])})
        return {'ok': True, 'params_file': str(self.params_path), 'items': items}

    def update_params(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        if not self.params_path.is_file():
            return {'ok': False, 'message': f'参数文件不存在: {self.params_path}'}
        data = yaml.safe_load(self.params_path.read_text(encoding='utf-8')) or {}
        changed = []
        restart_nodes = set()
        schema_map = {s['key']: s for s in TUNABLE_SCHEMA}
        for key, raw_val in updates.items():
            if key not in schema_map:
                continue
            spec = schema_map[key]
            try:
                val = int(round(float(raw_val))) if spec['type'] == 'int' else float(raw_val)
            except (TypeError, ValueError):
                return {'ok': False, 'message': f'参数 {key} 数值无效: {raw_val}'}
            if not (spec['min'] <= val <= spec['max']):
                return {'ok': False, 'message': f'参数 {spec["label"]} 超出安全范围 [{spec["min"]}, {spec["max"]}]'}
            sec_dict = data.setdefault(spec['section'], {}).setdefault('ros__parameters', {})
            if sec_dict.get(key) != val:
                sec_dict[key] = val
                changed.append(f'{key}={val}')
                restart_nodes.add(spec['restart'])
        if not changed:
            return {'ok': True, 'message': '参数无变化', 'restart_required': []}
        backup = self.params_path.with_suffix('.yaml.bak')
        if not backup.exists():
            backup.write_text(self.params_path.read_text(encoding='utf-8'), encoding='utf-8')
        self.params_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
        msg = f'已保存参数 ({", ".join(changed)})；注意：需重启节点 [{", ".join(sorted(restart_nodes))}] 后生效'
        self.logger.add('INFO', 'params', msg)
        return {'ok': True, 'message': msg, 'restart_required': sorted(restart_nodes)}
