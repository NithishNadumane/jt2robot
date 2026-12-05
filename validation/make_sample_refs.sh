#!/bin/bash
# Reference URDFs for the sample robots (run in WSL with ROS 2 Humble + ur_description):
#   wsl -d Ubuntu-22.04 -- bash validation/make_sample_refs.sh ur5 ur5e ur10 ur20
# For each ur_type T writes into validation/samples/T/:
#   T_official.urdf             xacro ur_description ur.urdf.xacro ur_type:=T
#   check_urdf_official.log     check_urdf of it
#   check_urdf_generated.log    check_urdf of out_samples/T/T_description/urdf/T.urdf (if built)
#   MISSING                     if ur_description has no config for T (comparison skipped)
# and validation/samples/ur_description_version.txt.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
source /opt/ros/humble/setup.bash
UR="$(ros2 pkg prefix ur_description)/share/ur_description"
mkdir -p "$HERE/samples"
grep -oP '(?<=<version>)[^<]+' "$UR/package.xml" > "$HERE/samples/ur_description_version.txt"
echo "ur_description $(cat "$HERE/samples/ur_description_version.txt")"
for T in "$@"; do
  OUT="$HERE/samples/$T"
  mkdir -p "$OUT"
  rm -f "$OUT/MISSING"
  if [ ! -d "$UR/config/$T" ]; then
    echo "$T: not in this ur_description version" | tee "$OUT/MISSING"
    continue
  fi
  xacro "$UR/urdf/ur.urdf.xacro" ur_type:="$T" name:="$T" > "$OUT/${T}_official.urdf"
  check_urdf "$OUT/${T}_official.urdf" > "$OUT/check_urdf_official.log" 2>&1 || true
  GEN="$REPO/out_samples/$T/${T}_description/urdf/$T.urdf"
  if [ -f "$GEN" ]; then
    check_urdf "$GEN" > "$OUT/check_urdf_generated.log" 2>&1 || true
  fi
  echo "$T: $(head -1 "$OUT/check_urdf_official.log") / generated: $(tail -1 "$OUT/check_urdf_generated.log" 2>/dev/null)"
done
