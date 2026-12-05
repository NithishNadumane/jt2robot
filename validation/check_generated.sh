#!/bin/bash
# Build a generated description package, expand its xacro and run check_urdf
# (run in WSL with ROS 2 Humble):
#   wsl -d Ubuntu-22.04 -- bash validation/check_generated.sh out_ros_flat/ur5_jt_description validation/reference_flat
# Writes <out>/ur5_jt_from_xacro.urdf and <out>/check_urdf_generated.log.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
PKG="$REPO/$1"
OUT="$REPO/$2"
NAME="$(basename "$PKG")"
mkdir -p "$OUT"
source /opt/ros/humble/setup.bash
WS=$(mktemp -d)
mkdir -p "$WS/src"
cp -r "$PKG" "$WS/src/"
(cd "$WS" && colcon build --packages-select "$NAME" > /dev/null)
source "$WS/install/setup.bash"
SHARE=$(ros2 pkg prefix "$NAME")/share/"$NAME"
xacro "$SHARE"/urdf/*.urdf.xacro > "$OUT/ur5_jt_from_xacro.urdf"
check_urdf "$OUT/ur5_jt_from_xacro.urdf" > "$OUT/check_urdf_generated.log" 2>&1
rm -rf "$WS"
cat "$OUT/check_urdf_generated.log"
