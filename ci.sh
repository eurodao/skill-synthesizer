#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /opt/vulcanexus/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y --no-install-recommends ffmpeg python3-venv ros-jazzy-audio-common-msgs

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
recorder=${SKILL_RECORDER_DIR:-"$work/skill-recorder"}
if [[ -z "${SKILL_RECORDER_DIR:-}" ]]; then
    version=$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
    git clone --depth 1 --branch "v$version" https://github.com/eurodao/skill-recorder.git "$recorder"
fi
python3 -m venv "$work/venv"
python="$work/venv/bin/python"
"$python" -I -m pip install pytest "$recorder" ./skill-format .

colcon --log-base "$work/log" build --base-paths "$recorder/ros2" ros2 \
    --build-base "$work/build" --install-base "$work/install"
source "$work/install/setup.bash"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export _TYPER_FORCE_DISABLE_TERMINAL=1
"$python" -m pytest -q tests skill-format/tests
"$python" -m pytest -q tests/ros_synthesis_check.py
