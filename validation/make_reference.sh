#!/bin/bash
# Step D inputs (run in WSL with ROS 2 Humble):
#   wsl -d Ubuntu-22.04 -- bash validation/make_reference.sh
# Writes into validation/reference/:
#   ur5_official.urdf          xacro ur_description ur.urdf.xacro ur_type:=ur5
#   ur5_jt_from_xacro.urdf     xacro of the generated ur5_jt_description (built in a temp workspace)
#   check_urdf_*.log           check_urdf output for both
#   ur_description_version.txt
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
OUT="$HERE/reference"
mkdir -p "$OUT"
source /opt/ros/humble/setup.bash

UR=$(ros2 pkg prefix ur_description)/share/ur_description
grep -oP '(?<=<version>)[^<]+' "$UR/package.xml" > "$OUT/ur_description_version.txt"
xacro "$UR/urdf/ur.urdf.xacro" ur_type:=ur5 name:=ur5 > "$OUT/ur5_official.urdf"
check_urdf "$OUT/ur5_official.urdf" > "$OUT/check_urdf_official.log" 2>&1

WS=$(mktemp -d)
mkdir -p "$WS/src"
cp -r "$REPO/out_ros/ur5_jt_description" "$WS/src/"
(cd "$WS" && colcon build --packages-select ur5_jt_description > /dev/null)
source "$WS/install/setup.bash"
SHARE=$(ros2 pkg prefix ur5_jt_description)/share/ur5_jt_description
xacro "$SHARE/urdf/ur5.urdf.xacro" > "$OUT/ur5_jt_from_xacro.urdf"
check_urdf "$OUT/ur5_jt_from_xacro.urdf" > "$OUT/check_urdf_generated.log" 2>&1
rm -rf "$WS"
echo "ur_description $(cat "$OUT/ur_description_version.txt")"
cat "$OUT/check_urdf_generated.log"
