#!/usr/bin/env bash
# Start the demo understanding service in its own locked environment (not the root workspace).
# uv run installs whatever uv.lock says is missing.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS="${ROOT}/models"
UV_RUN=(uv run --frozen --project "${ROOT}")

# MediaPipe Tasks model assets (lite pose + hand)
download_if_missing() {
  local dest="${MODELS}/${1##*/}"
  [[ -f "${dest}" ]] && return
  echo "[demo_understanding] downloading ${dest##*/}"
  mkdir -p "${MODELS}"
  curl -fsSL -o "${dest}.part" "$1"
  mv "${dest}.part" "${dest}"
}
BASE_URL="https://storage.googleapis.com/mediapipe-models"
download_if_missing "${BASE_URL}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
download_if_missing "${BASE_URL}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

# Expose any manually installed NVIDIA wheels in this venv to CTranslate2.
NVIDIA_LIBS="$("${UV_RUN[@]}" python -c \
  'import glob, site; print(":".join(glob.glob(site.getsitepackages()[0] + "/nvidia/*/lib")))')"
export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

exec "${UV_RUN[@]}" python "${ROOT}/serve.py"
