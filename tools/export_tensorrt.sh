#!/usr/bin/env bash
# Export a YOLOv8 .pt model to a TensorRT FP16 engine. RUN THIS ON THE JETSON.
#
#   tools/export_tensorrt.sh ~/YOLO_scripts/yolov8n.pt [imgsz]
#
# imgsz must equal the camera toolkit's runtime --imgsz (toolkit default 640):
# the engine has a fixed input size. An engine is specific to the GPU,
# JetPack/TensorRT version and precision that built it; rebuild it after a
# JetPack upgrade and never copy it from another machine.
#
# Afterwards:
#   python3 camera_toolkit.py --model ~/YOLO_scripts/yolov8n.engine --imgsz 640 --ros ...
# (an engine needs the default --device 0; it cannot run with --device cpu).
#
# YOLO_AUTOINSTALL=False stops Ultralytics from pip-installing anything: a
# generic package could replace JetPack's torch/TensorRT/OpenCV builds (see
# README "Environment preservation"). If the export reports a missing package
# such as onnx, install it only in an isolated venv with --system-site-packages
# (as the README's tracking setup does), after the operator agrees.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: $0 <model.pt> [imgsz=640]" >&2
    exit 2
fi
MODEL=$1
IMGSZ=${2:-640}
if [[ ! -f "$MODEL" ]]; then
    echo "model not found: $MODEL" >&2
    exit 2
fi
if [[ ! "$IMGSZ" =~ ^[0-9]+$ ]] || (( IMGSZ < 32 || IMGSZ > 2048 || IMGSZ % 32 != 0 )); then
    echo "imgsz must be a multiple of 32 in 32..2048 (got $IMGSZ)" >&2
    exit 2
fi
if ! command -v yolo >/dev/null 2>&1; then
    echo "'yolo' (Ultralytics CLI) is not on PATH in this environment" >&2
    exit 2
fi
if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "warning: this is not a Jetson (aarch64); the engine would not run on the robot" >&2
fi

export YOLO_AUTOINSTALL=False
yolo export model="$MODEL" format=engine half=True imgsz="$IMGSZ" device=0
echo "Engine written next to $MODEL (same name, .engine). Run the toolkit with --imgsz $IMGSZ."
