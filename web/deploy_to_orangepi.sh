#!/usr/bin/env bash
set -euo pipefail

LOCAL_WEB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_ROOT_DIR="$(cd "${LOCAL_WEB_DIR}/.." && pwd)"
REMOTE_USER="${1:-orangepi}"
REMOTE_HOST="${2:-192.168.43.11}"
REMOTE_DIR="/home/${REMOTE_USER}/Huang/web"
REMOTE_RV_DIR="/home/${REMOTE_USER}/Huang/yinghuo_ws/src/robot_vision"
CTL_SOCK="/tmp/ssh_orangepi_${REMOTE_HOST}.sock"

SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=${CTL_SOCK}" -o ControlPersist=60)

echo "[1/3] 同步网页控制台与视觉/任务核心文件到 ${REMOTE_USER}@${REMOTE_HOST} (只需输入一次密码)..."
ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${REMOTE_HOST}" "mkdir -p ${REMOTE_DIR}/static"
scp "${SSH_OPTS[@]}" "${LOCAL_WEB_DIR}/server.py" "${LOCAL_WEB_DIR}/ros_bridge.py" "${LOCAL_WEB_DIR}/process_manager.py" "${LOCAL_WEB_DIR}/start_web.sh" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/"
scp "${SSH_OPTS[@]}" "${LOCAL_WEB_DIR}/static/"* "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/static/"
scp "${SSH_OPTS[@]}" "${LOCAL_ROOT_DIR}/robot_vision/robot_vision/mission_node.py" "${LOCAL_ROOT_DIR}/robot_vision/robot_vision/prepare.py" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_RV_DIR}/robot_vision/"
scp "${SSH_OPTS[@]}" "${LOCAL_ROOT_DIR}/robot_vision/config/mission_params.yaml" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_RV_DIR}/config/"

echo "[2/3] 校验并重启香橙派端网页控制台 (端口 8080)..."
ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${REMOTE_HOST}" "sync; python3 -m py_compile ${REMOTE_DIR}/server.py ${REMOTE_DIR}/ros_bridge.py ${REMOTE_DIR}/process_manager.py ${REMOTE_RV_DIR}/robot_vision/mission_node.py ${REMOTE_RV_DIR}/robot_vision/prepare.py; chmod +x ${REMOTE_DIR}/start_web.sh; pkill -TERM -f '[H]uang/web/server.py' || true; sleep 1; setsid nohup ${REMOTE_DIR}/start_web.sh 8080 B > ${REMOTE_DIR}/web_gcs.log 2>&1 < /dev/null & sleep 4; echo '--- 进程状态 ---'; pgrep -af '[H]uang/web/server.py' || echo '未检测到进程'; echo '--- 启动日志 ---'; tail -n 10 ${REMOTE_DIR}/web_gcs.log"

ssh -O exit -o "ControlPath=${CTL_SOCK}" "${REMOTE_USER}@${REMOTE_HOST}" 2>/dev/null || true
echo "[3/3] 完成！请打开浏览器访问 ${REMOTE_HOST}:8080"
