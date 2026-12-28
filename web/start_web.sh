#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -f /opt/ros/jazzy/setup.bash ]; then
  set +u
  source /opt/ros/jazzy/setup.bash
  if [ -f "$HOME/Huang/yinghuo_ws/install/setup.bash" ]; then
    source "$HOME/Huang/yinghuo_ws/install/setup.bash"
  fi
  set -u
fi

export H="${HOME}/Huang/deps/root"
export LD_LIBRARY_PATH="${H}/opt/ros/jazzy/lib:${H}/usr/lib:${H}/usr/lib/aarch64-linux-gnu:${H}/usr/lib/aarch64-linux-gnu/blas:${H}/usr/lib/aarch64-linux-gnu/lapack:/opt/ros/jazzy/lib:/usr/lib/aarch64-linux-gnu:/usr/lib/aarch64-linux-gnu/blas:/usr/lib/aarch64-linux-gnu/lapack:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${H}/opt/ros/jazzy/lib/python3.12/site-packages:${HOME}/test/python_deps:${PYTHONPATH:-}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-41}"

PORT="${1:-8080}"
TARGET="${2:-B}"

cd "${SCRIPT_DIR}"
exec python3 "${SCRIPT_DIR}/server.py" --host 0.0.0.0 --port "${PORT}" --target "${TARGET}"
