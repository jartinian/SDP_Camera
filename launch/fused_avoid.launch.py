"""Launch the fused camera + ultrasonic avoidance stack (ROS 2 Humble).

Default (drive:=false): the camera toolkit (--ros) and fused_avoid.py in
LOG-ONLY mode with --log-dir. No motor command is published and the motor
bridge is not started, so the robot cannot move.

    source /opt/ros/humble/setup.bash
    ros2 launch launch/fused_avoid.launch.py model:=$HOME/YOLO_scripts/yolov8n.pt flip:=0
    # stage 1: sonar and DBG data flow, the bridge holds the motors at zero
    ros2 launch launch/fused_avoid.launch.py bridge_sensors_only:=true
    # stage 2+: WHEELS OFF THE GROUND first; operator at the motor cutoff
    ros2 launch launch/fused_avoid.launch.py drive:=true

drive:=true also starts camera_motor_bridge_usb_test.py with
cmd_vel_topic:=/camera_fused_avoid/preview_cmd and debug_serial:=true, and
passes --publish-preview to fused_avoid.py. The LiDAR stack is not running, so
this bridge is the only motor owner: check that nothing else holds the serial
port and nothing else publishes on the preview topic.
"""

import os
import shlex

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREVIEW_TOPIC = '/camera_fused_avoid/preview_cmd'
# Nothing publishes here: a bridge listening on it only ever sends CMD v 0 w 0.
NO_MOTION_TOPIC = '/camera_fused_avoid/no_motion_cmd'

ARGUMENTS = (
    ('drive', 'false', 'true: start the motor bridge and publish preview Twist (THE ROBOT MOVES)'),
    ('bridge_sensors_only', 'false',
     'with drive:=false: start the bridge on a dead command topic so sonar/DBG data flow '
     'while the motors are held at zero'),
    ('model', os.path.expanduser('~/YOLO_scripts/yolov8n.pt'), 'YOLO model (.pt or TensorRT .engine)'),
    ('imgsz', '640', 'inference size; must equal the size a TensorRT engine was exported with'),
    ('classes', '0 56 60', 'COCO class IDs treated as obstacles (camera filter and node parameter)'),
    ('track', 'false', 'true: ByteTrack track_id (needs lap: use camera_python from .venv-tracking)'),
    ('flip', '0', 'nvvidconv flip-method chosen in pre-flight check 1 (0..7)'),
    ('camera_args', '', 'extra camera_toolkit.py arguments, for example "--stream"'),
    ('python', 'python3', 'interpreter for fused_avoid.py and the bridge'),
    ('camera_python', '', 'interpreter for the camera toolkit (default: the python argument)'),
    ('params_file', os.path.join(REPO, 'config', 'fused_avoid.yaml'), 'fused_avoid parameters'),
    ('log_dir', os.path.join(REPO, 'runs', 'fused_avoid'), 'fused_avoid --log-dir'),
    ('port', '/dev/ttyACM0', 'ESP32 USB serial port used by the bridge'),
    ('max_linear_speed', '0.08', 'bridge linear cap; raise only after calibration, with the operator'),
    ('max_angular_speed', '0.4', 'bridge angular cap; raise only after calibration, with the operator'),
)


def _flag(value):
    text = value.strip().lower()
    if text in ('true', '1', 'yes', 'on'):
        return True
    if text in ('false', '0', 'no', 'off', ''):
        return False
    raise ValueError(f'Expected true or false, got {value!r}')


def _classes(text):
    items = text.replace(',', ' ').split()
    if not items or not all(item.isdigit() for item in items):
        raise ValueError(f'classes must be non-negative integers, got {text!r}')
    return items


def _positive_float(name, text):
    value = float(text)
    if not 0 < value < 10:
        raise ValueError(f'{name} must be a positive number, got {text!r}')
    return repr(value)  # always a ROS double, e.g. "1.0", never an int


def build_commands(cfg):
    """Command lines for each process, from launch argument strings."""
    drive = _flag(cfg['drive'])
    sensors_only = _flag(cfg['bridge_sensors_only']) and not drive
    classes = _classes(cfg['classes'])
    flip = int(cfg['flip'])
    if not 0 <= flip <= 7:
        raise ValueError('flip must be 0..7')
    max_linear = _positive_float('max_linear_speed', cfg['max_linear_speed'])
    max_angular = _positive_float('max_angular_speed', cfg['max_angular_speed'])
    python = cfg['python']
    camera_python = cfg['camera_python'] or python
    camera = [camera_python, os.path.join(REPO, 'camera_toolkit.py'), '--ros',
              '--model', cfg['model'], '--imgsz', cfg['imgsz'], '--classes', *classes,
              '--flip', str(flip)]
    if _flag(cfg['track']):
        camera.append('--track')
    camera += shlex.split(cfg['camera_args'])
    node = [python, os.path.join(REPO, 'fused_avoid.py'), '--log-dir', cfg['log_dir']]
    if drive:
        node.append('--publish-preview')
    node += ['--ros-args', '--params-file', cfg['params_file'],
             '-p', 'obstacle_classes:=[' + ','.join(classes) + ']']
    commands = {'camera_toolkit': camera, 'fused_avoid': node}
    if drive or sensors_only:
        commands['motor_bridge'] = [
            python, os.path.join(REPO, 'camera_motor_bridge_usb_test.py'), '--ros-args',
            '-p', 'port:=' + cfg['port'],
            '-p', 'cmd_vel_topic:=' + (PREVIEW_TOPIC if drive else NO_MOTION_TOPIC),
            '-p', 'debug_serial:=true',
            '-p', 'max_linear_speed:=' + max_linear,
            '-p', 'max_angular_speed:=' + max_angular]
    return commands


def _launch_setup(context, *args, **kwargs):
    cfg = {name: LaunchConfiguration(name).perform(context) for name, _, _ in ARGUMENTS}
    commands = build_commands(cfg)
    if _flag(cfg['drive']):
        mode = f'DRIVE: motor bridge on {PREVIEW_TOPIC} + --publish-preview. Operator at the cutoff.'
    elif 'motor_bridge' in commands:
        mode = 'SENSORS ONLY: motor bridge on a dead command topic, motors held at zero.'
    else:
        mode = 'LOG ONLY: no motor bridge, no motor commands.'
    actions = [LogInfo(msg='fused_avoid launch | ' + mode)]
    for name, cmd in commands.items():
        actions.append(ExecuteProcess(cmd=cmd, cwd=REPO, output='screen', name=name))
    return actions


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default, description=text)
         for name, default, text in ARGUMENTS]
        + [OpaqueFunction(function=_launch_setup)])
