#!/usr/bin/env python3
"""Fused camera + ultrasonic continuous obstacle avoidance (supervised demo).

Default is LOG ONLY: decisions are printed and published as JSON on
/camera_fused_avoid/state, and no Twist is published. With --publish-preview
the same decisions are published as Twist on /camera_fused_avoid/preview_cmd
only (never /cmd_vel). The motor bridge drives the robot only when it is
started with cmd_vel_topic:=/camera_fused_avoid/preview_cmd (see
launch/fused_avoid.launch.py, drive:=true).

Inputs
  /camera_observer/detections  ugv.camera.observation.v1 JSON (camera_toolkit.py --ros)
  /esp/ultrasonic_raw          bridge string T|FRONT|LEFT|RIGHT|BACK|VALID_*
  /esp/motor_status            firmware DBG lines (bridge debug_serial:=true), optional
  /odom                        optional, disabled (use_odom); firmware v4 sends none

Behaviour: cruise, slow down when something is ahead, curve around it while
still moving (rotate in place only when the front is too close to arc), keep a
side gap while passing, return to the original heading only when measured
heading data is available (otherwise continue on the new heading), repeat.

Safety model (details: docs/FUSED_AVOIDANCE.md)
  * Stale, missing or malformed input gives zero velocity. Missing camera
    detections never mean clear. Ultrasonic VALID:0 on a fresh topic is
    UNKNOWN (no echo), neither clear nor a fault.
  * FRONT below stop_cm (valid or sticky), stale topics and stalls are hard
    stops that bypass the slew limit.
  * Never reverses. Never turns toward a side closer than side_min_cm. Never
    spins in place unless both sides are above rotate_side_min_cm or unknown.
  * Decisions are made in physical terms (turn LEFT / RIGHT). The output is
    angular.z = turn_sign * (left-positive turn rate), where turn_sign is the
    sign of angular.z that physically turns this robot LEFT (default -1).
  * The image is assumed to be mirror-correct (image-left = physical-left);
    the pre-flight checks set the toolkit's --flip so that this holds.
  * No heading or odometry is ever estimated from commanded velocities.

This is an uncalibrated, supervised demonstration, NOT a certified safety
system. Speeds are nominal firmware command units, not measured m/s. Keep an
operator at the motor cutoff at all times.

Run with --self-test for the logic tests (standard library only, no ROS).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from types import SimpleNamespace

CAMERA_SCHEMA = 'ugv.camera.observation.v1'
LOG_SCHEMA = 'ugv.fused_avoid.log.v1'
STATE_SCHEMA = 'ugv.fused_avoid.state.v1'
CAMERA_TOPIC = '/camera_observer/detections'
ULTRASONIC_TOPIC = '/esp/ultrasonic_raw'
MOTOR_STATUS_TOPIC = '/esp/motor_status'
ODOM_TOPIC = '/odom'
PREVIEW_TOPIC = '/camera_fused_avoid/preview_cmd'
STATE_TOPIC = '/camera_fused_avoid/state'

SONARS = ('FRONT', 'LEFT', 'RIGHT')
SIDES = ('LEFT', 'RIGHT')
ULTRA_KEYS = ('T', 'FRONT', 'LEFT', 'RIGHT', 'BACK',
              'VALID_FRONT', 'VALID_LEFT', 'VALID_RIGHT', 'VALID_BACK')
DBG_REQUIRED = ('T', 'MODE', 'DOING', 'PWM', 'ENC', 'LIDAR_ONLY', 'SONAR_VETO')
U32 = 1 << 32
NO_ECHO_CM = 400.0
# Default bridge caps (camera_motor_bridge_usb_test.py). Our defaults stay
# inside them; the sanity ceilings below only allow raising them after
# calibration, with the operator's agreement (docs/FUSED_AVOIDANCE.md).
BRIDGE_MAX_LINEAR = 0.08
BRIDGE_MAX_ANGULAR = 0.4
MAX_V_CEILING = 0.30
MAX_W_CEILING = 1.0

STATES = ('STARTUP', 'SONAR_SELFTEST', 'CRUISE', 'CAUTION', 'AVOID_ARC',
          'ROTATE_IN_PLACE', 'PASS', 'RETURN_HEADING', 'WAIT_BLOCKED', 'HALTED')
MOVING_STATES = ('CRUISE', 'CAUTION', 'AVOID_ARC', 'PASS', 'RETURN_HEADING')


# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------

@dataclass
class FusedParams:
    """Every threshold of the controller. All are ROS parameters
    (config/fused_avoid.yaml documents the source of each default).
    Distances are cm from the sensor face; speeds are nominal command units."""

    # Front distances (cm). stop_cm sits above the firmware forward veto
    # 40 + 3 + 50*v cm (47 cm at the 0.08 bridge cap).
    stop_cm: float = 50.0
    slow_cm: float = 100.0
    clear_cm: float = 120.0
    arc_min_front_cm: float = 70.0
    rotate_front_min_cm: float = 20.0
    sticky_close_s: float = 2.0
    # Side distances (cm), above the firmware 18 cm turn / 25 cm spin vetoes.
    side_min_cm: float = 25.0
    side_clear_cm: float = 45.0
    rotate_side_min_cm: float = 30.0
    side_stop_cm: float = 12.0
    ignore_left_sonar: bool = False
    # Speeds (nominal command units, not calibrated).
    cruise_speed: float = 0.04
    avoid_speed: float = 0.025
    unknown_front_speed: float = 0.025
    min_moving_speed: float = 0.02
    max_v: float = 0.05
    max_w: float = 0.25
    arc_w: float = 0.20
    rotate_w: float = 0.20
    return_max_w: float = 0.15
    hold_max_w: float = 0.10
    pass_gain: float = 0.01
    heading_gain: float = 0.5
    v_accel: float = 0.05
    v_decel: float = 0.10
    w_rate: float = 1.0
    turn_sign: int = -1
    # Freshness and latching.
    camera_timeout_s: float = 0.5
    us_timeout_s: float = 0.5
    motor_status_timeout_s: float = 0.6
    motor_status_grace_s: float = 3.0
    latch_on_stale: bool = True
    require_motor_status: bool = False
    require_sonar_selftest: bool = True
    motor_malformed_halt_count: int = 3
    motor_malformed_window_s: float = 10.0
    # Stall detection (needs DBG lines).
    stall_s: float = 1.0
    stall_min_counts: int = 3
    stall_count: int = 3
    stall_window_s: float = 60.0
    # Confirmation and timing.
    startup_camera_frames: int = 5
    side_confirm_n: int = 2
    clear_samples_n: int = 3
    clear_min_s: float = 0.4
    camera_clear_frames_m: int = 3
    pass_k: int = 3
    pass_time_s: float = 5.0
    arc_max_s: float = 15.0
    rotate_budget_s: float = 6.0
    wait_dwell_s: float = 0.5
    unblock_rotate_s: float = 1.5
    return_timeout_s: float = 10.0
    us_t_backstep_ms: int = 1000
    # Camera interpretation (image fractions).
    obstacle_classes: list = field(default_factory=lambda: [0, 56, 60])
    caution_on_cam_ahead: bool = False
    cam_min_conf: float = 0.35
    cam_min_area: float = 0.01
    cam_ground_bottom: float = 0.40
    corridor_left: float = 0.30
    corridor_right: float = 0.70
    corridor_pad: float = 0.06
    arc_exit_pad: float = 0.08
    min_gap: float = 0.22
    gap_margin: float = 0.05
    cam_near_bottom: float = 0.80
    cam_near_area: float = 0.10
    cam_close_area: float = 0.25
    bottom_edge_frac: float = 0.98
    # Measured heading (optional; never from commanded velocity).
    use_encoder_heading: bool = False
    counts_per_wheel_rev: float = 0.0
    wheel_diameter_m: float = 0.1524
    track_width_m: float = 0.0
    enc_left_sign: int = 1
    enc_right_sign: int = 1
    enc_swap: bool = False
    enc_max_jump: int = 50
    heading_tol_rad: float = 0.10
    use_odom: bool = False
    odom_timeout_s: float = 0.5
    use_tof: bool = False
    # Optional ground-plane distance from the box bottom (disabled; it can
    # only make the robot slow down or stop earlier, never declare clear).
    use_ground_distance: bool = False
    cam_height_m: float = 0.0
    cam_tilt_down_deg: float = 0.0
    cam_vfov_deg: float = 0.0

    def to_dict(self):
        data = asdict(self)
        data['obstacle_classes'] = list(self.obstacle_classes)
        return data

    @classmethod
    def from_mapping(cls, values):
        """Build validated parameters from a {name: value} mapping (ROS or JSON)."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError('Unknown parameter(s): ' + ', '.join(unknown))
        defaults = cls()
        kwargs = {name: _coerce(name, getattr(defaults, name), value)
                  for name, value in values.items()}
        params = cls(**kwargs)
        params.validate()
        return params

    def validate(self):
        problems = []

        def need(condition, message):
            if not condition:
                problems.append(message)

        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, float) and not math.isfinite(value):
                problems.append(f'{f.name} must be finite')
        if problems:
            raise ValueError('Invalid parameters: ' + '; '.join(problems))
        need(0 < self.rotate_front_min_cm < self.stop_cm < self.arc_min_front_cm
             <= self.slow_cm < self.clear_cm <= NO_ECHO_CM,
             'need 0 < rotate_front_min_cm < stop_cm < arc_min_front_cm <= slow_cm < clear_cm <= 400')
        need(0 < self.side_stop_cm < self.side_min_cm, 'need 0 < side_stop_cm < side_min_cm')
        need(0 < self.side_min_cm <= self.rotate_side_min_cm < self.side_clear_cm,
             'need 0 < side_min_cm <= rotate_side_min_cm < side_clear_cm')
        need(self.sticky_close_s >= 0, 'sticky_close_s must be >= 0')
        need(0 < self.min_moving_speed <= self.unknown_front_speed <= self.cruise_speed,
             'need 0 < min_moving_speed <= unknown_front_speed <= cruise_speed')
        need(self.min_moving_speed <= self.avoid_speed <= self.cruise_speed <= self.max_v
             <= MAX_V_CEILING,
             f'need min_moving_speed <= avoid_speed <= cruise_speed <= max_v <= {MAX_V_CEILING}')
        need(0 < self.max_w <= MAX_W_CEILING, f'need 0 < max_w <= {MAX_W_CEILING}')
        for name in ('arc_w', 'rotate_w', 'return_max_w', 'hold_max_w'):
            need(0 < getattr(self, name) <= self.max_w, f'need 0 < {name} <= max_w')
        for name in ('pass_gain', 'heading_gain', 'v_accel', 'v_decel', 'w_rate',
                     'camera_timeout_s', 'us_timeout_s', 'motor_status_timeout_s',
                     'motor_status_grace_s', 'motor_malformed_window_s', 'stall_s',
                     'stall_window_s', 'clear_min_s', 'pass_time_s', 'arc_max_s',
                     'rotate_budget_s', 'wait_dwell_s', 'unblock_rotate_s',
                     'return_timeout_s', 'heading_tol_rad', 'odom_timeout_s'):
            need(getattr(self, name) > 0, f'{name} must be > 0')
        for name in ('motor_malformed_halt_count', 'stall_min_counts', 'stall_count',
                     'startup_camera_frames', 'side_confirm_n', 'clear_samples_n',
                     'camera_clear_frames_m', 'pass_k', 'us_t_backstep_ms', 'enc_max_jump'):
            need(getattr(self, name) >= 1, f'{name} must be >= 1')
        need(self.turn_sign in (-1, 1), 'turn_sign must be -1 or +1')
        need(len(self.obstacle_classes) > 0
             and all(type(c) is int and c >= 0 for c in self.obstacle_classes),
             'obstacle_classes must be a non-empty list of non-negative ints')
        for name in ('cam_min_conf', 'cam_min_area', 'cam_ground_bottom', 'corridor_left',
                     'corridor_right', 'corridor_pad', 'arc_exit_pad', 'min_gap', 'gap_margin',
                     'cam_near_bottom', 'cam_near_area', 'cam_close_area', 'bottom_edge_frac'):
            need(0 <= getattr(self, name) <= 1, f'{name} must be in [0, 1]')
        need(self.corridor_left < self.corridor_right, 'need corridor_left < corridor_right')
        need(self.cam_ground_bottom <= self.cam_near_bottom <= self.bottom_edge_frac,
             'need cam_ground_bottom <= cam_near_bottom <= bottom_edge_frac')
        need(self.cam_near_area <= self.cam_close_area, 'need cam_near_area <= cam_close_area')
        need(self.enc_left_sign in (-1, 1) and self.enc_right_sign in (-1, 1),
             'enc_left_sign and enc_right_sign must be -1 or +1')
        need(self.wheel_diameter_m > 0, 'wheel_diameter_m must be > 0')
        need(self.counts_per_wheel_rev >= 0 and self.track_width_m >= 0,
             'counts_per_wheel_rev and track_width_m must be >= 0 (0 = unset)')
        if self.use_encoder_heading:
            need(self.counts_per_wheel_rev > 0 and self.track_width_m > 0,
                 'use_encoder_heading needs measured counts_per_wheel_rev and track_width_m')
        need(not (self.use_encoder_heading and self.use_odom),
             'choose one heading source: use_encoder_heading or use_odom')
        need(not self.use_tof, 'use_tof: the ToF hook is not supported; firmware v4 sends no ToF '
                               'data and its units are unverified')
        need(self.cam_height_m >= 0 and 0 <= self.cam_vfov_deg < 180
             and -90 < self.cam_tilt_down_deg < 90,
             'need cam_height_m >= 0, 0 <= cam_vfov_deg < 180, -90 < cam_tilt_down_deg < 90')
        if problems:
            raise ValueError('Invalid parameters: ' + '; '.join(problems))


def _coerce(name, default, value):
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f'{name} must be a bool')
        return value
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f'{name} must be an int')
        return value
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'{name} must be a number')
        return float(value)
    if isinstance(default, list):
        if isinstance(value, (str, bytes)):
            raise ValueError(f'{name} must be a list of ints')
        try:
            items = list(value)
        except TypeError:
            raise ValueError(f'{name} must be a list of ints') from None
        if any(isinstance(v, bool) or not isinstance(v, int) for v in items):
            raise ValueError(f'{name} must be a list of ints')
        return [int(v) for v in items]
    raise ValueError(f'{name}: unsupported parameter type')


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def finite(value):
    """Float conversion that rejects booleans and non-finite values (as v9)."""
    if isinstance(value, bool):
        raise ValueError('Boolean numeric field')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Nonfinite numeric field')
    return value


def clamp(value, low, high):
    return max(low, min(high, value))


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def other_side(side):
    return 'RIGHT' if side == 'LEFT' else 'LEFT'


def u32_ahead(new, old):
    """Signed wrap-aware difference new - old for 32-bit millisecond counters."""
    diff = (new - old) % U32
    return diff - U32 if diff >= U32 // 2 else diff


def _uint32(text):
    if not (isinstance(text, str) and text.isascii() and text.isdigit()):
        raise ValueError('T must be a decimal integer')
    value = int(text)
    if value >= U32:
        raise ValueError('T out of 32-bit range')
    return value


# ----------------------------------------------------------------------------
# Input parsers (strict)
# ----------------------------------------------------------------------------

def parse_ultrasonic(text):
    """Parse the bridge's /esp/ultrasonic_raw string.

    T:<mcu_ms>|FRONT:<cm>|LEFT:<cm>|RIGHT:<cm>|BACK:<cm>|VALID_FRONT:<0|1>|...
    All nine fields must be present exactly once. A sensor that is not VALID
    is published as 400.0, so a 400 alone means nothing.
    """
    if not isinstance(text, str) or not text or len(text) > 512:
        raise ValueError('Empty or oversized ultrasonic message')
    pairs = []
    for part in text.split('|'):
        key, sep, value = part.partition(':')
        if not sep:
            raise ValueError('Ultrasonic field without a colon')
        pairs.append((key, value))
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate ultrasonic field')
    if set(keys) != set(ULTRA_KEYS):
        raise ValueError('Missing or extra ultrasonic field')
    values = dict(pairs)
    out = {'t': _uint32(values['T'])}
    for name in ('FRONT', 'LEFT', 'RIGHT', 'BACK'):
        flag = values['VALID_' + name]
        if flag not in ('0', '1'):
            raise ValueError('VALID flag must be 0 or 1')
        cm = finite(values[name])
        if not 2.0 <= cm <= NO_ECHO_CM:
            raise ValueError('Ultrasonic distance outside 2..400 cm')
        valid = flag == '1'
        if not valid and cm != NO_ECHO_CM:
            raise ValueError('VALID:0 must be published as 400.0')
        out[name] = (valid, cm)
    return out


def _int_pair(text):
    parts = text.split('/')
    if len(parts) != 2:
        raise ValueError('Expected <left>/<right>')
    return int(parts[0]), int(parts[1])


def parse_motor_status(text):
    """Parse one firmware DBG line forwarded on /esp/motor_status."""
    if not isinstance(text, str) or not text.startswith('DBG|') or len(text) > 1024:
        raise ValueError('Not a DBG line')
    values = {}
    for part in text.split('|')[1:]:
        key, sep, value = part.partition(':')
        if not sep or not key:
            raise ValueError('DBG field without a key')
        if key in values:
            raise ValueError('Duplicate DBG field')
        values[key] = value
    missing = [key for key in DBG_REQUIRED if key not in values]
    if missing:
        raise ValueError('Missing DBG field(s): ' + ','.join(missing))
    pwm = _int_pair(values['PWM'])
    enc = _int_pair(values['ENC'])
    if any(abs(p) > 255 for p in pwm):
        raise ValueError('PWM out of range')
    for key in ('LIDAR_ONLY', 'SONAR_VETO'):
        if values[key] not in ('0', '1'):
            raise ValueError(key + ' must be 0 or 1')
    if not values['MODE']:
        raise ValueError('Empty MODE')
    return {'t': _uint32(values['T']), 'mode': values['MODE'], 'doing': values['DOING'],
            'why': values.get('WHY', ''), 'pwm': pwm, 'enc': enc,
            'lidar_only': values['LIDAR_ONLY'] == '1',
            'sonar_veto': values['SONAR_VETO'] == '1'}


@dataclass(frozen=True)
class Box:
    """One obstacle detection, normalized to image fractions (x right, y down)."""
    class_id: int
    left: float
    top: float
    right: float
    bottom: float
    confidence: float
    area: float
    track_id: object = None

    @property
    def x(self):
        return (self.left + self.right) / 2.0


def parse_camera_boxes(obs, params):
    """Validate every detection strictly; return obstacle boxes of the wanted classes."""
    width = finite(obs['image']['width'])
    height = finite(obs['image']['height'])
    detections = obs['detections']
    if width <= 0 or height <= 0 or not isinstance(detections, list):
        raise ValueError('Invalid image or detections')
    wanted = set(params.obstacle_classes)
    boxes = []
    for d in detections:
        if not isinstance(d, dict) or type(d.get('class_id')) is not int or d['class_id'] < 0:
            raise ValueError('Invalid detection class')
        confidence = finite(d['confidence'])
        reported = finite(d['area_fraction'])
        coords = d['xyxy_px']
        if not isinstance(coords, list) or len(coords) != 4:
            raise ValueError('Invalid box')
        x1, y1, x2, y2 = (finite(v) for v in coords)
        track = d.get('track_id')
        if track is not None and type(track) is not int:
            raise ValueError('Invalid track_id')
        if not (0 <= confidence <= 1 and 0 < reported <= 1
                and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError('Invalid detection geometry')
        if d['class_id'] not in wanted or confidence < params.cam_min_conf:
            continue
        area = max((x2 - x1) * (y2 - y1) / (width * height), reported)
        boxes.append(Box(d['class_id'], x1 / width, y1 / height, x2 / width, y2 / height,
                         confidence, area, track))
    return boxes


def widest_gap(boxes, start, end, margin):
    """Largest uncovered interval in [start, end] after unioning padded boxes.

    Same algorithm as camera_avoid_preview.widest_gap(). It only means no
    selected detection covers those image columns; it is not evidence that
    undetected objects or walls are absent.
    """
    intervals = sorted((max(start, b.left - margin), min(end, b.right + margin))
                       for b in boxes if b.right + margin > start and b.left - margin < end)
    cursor = start
    best = (start, start)
    for left, right in intervals:
        if left - cursor > best[1] - best[0]:
            best = (cursor, left)
        cursor = max(cursor, right)
    if end - cursor > best[1] - best[0]:
        best = (cursor, end)
    return best


def box_continuity(old, new):
    """v9's loose geometric continuity. Not identity recognition."""
    overlap_x = max(0.0, min(old.right, new.right) - max(old.left, new.left))
    overlap_y = max(0.0, min(old.bottom, new.bottom) - max(old.top, new.top))
    smaller = min((old.right - old.left) * (old.bottom - old.top),
                  (new.right - new.left) * (new.bottom - new.top))
    return overlap_x * overlap_y / smaller >= 0.10 and abs(old.x - new.x) <= 0.20


def same_obstacle(old, new):
    """ByteTrack ID continuity when both boxes carry one, else v9 box continuity."""
    if old.track_id is not None and new.track_id is not None:
        return old.track_id == new.track_id and old.class_id == new.class_id
    return box_continuity(old, new)


def ground_distance_active(p):
    """Enabled only when asked for AND height, vertical FOV and a DOWNWARD tilt
    are all set (the historical mount was tilted slightly upward)."""
    return (p.use_ground_distance and p.cam_height_m > 0 and p.cam_vfov_deg > 0
            and p.cam_tilt_down_deg > 0)


def ground_distance_cm(bottom, p):
    """Flat-floor pinhole estimate of the floor distance (cm) to a box bottom.

    bottom is the box bottom as an image fraction (0 top, 1 bottom). Returns
    None when disabled or when the ray does not meet the floor. Uncalibrated:
    lens distortion, pitch/roll and objects not touching the floor make it
    wrong, so it is only ever used to slow down or stop earlier.
    """
    if not ground_distance_active(p):
        return None
    half = math.radians(p.cam_vfov_deg) / 2.0
    below_axis = math.atan((bottom - 0.5) * 2.0 * math.tan(half))
    depression = math.radians(p.cam_tilt_down_deg) + below_axis
    if depression <= math.radians(0.5):
        return None
    return 100.0 * p.cam_height_m / math.tan(depression)


def camera_view(boxes, p):
    """Derived camera facts for one frame (all in image fractions)."""
    lo = p.corridor_left - p.corridor_pad
    hi = p.corridor_right + p.corridor_pad
    exit_lo, exit_hi = lo - p.arc_exit_pad, hi + p.arc_exit_pad

    def overlaps(b, a, z):
        return b.left <= z and b.right >= a

    def touching(b):
        return b.bottom >= p.bottom_edge_frac

    # A box touching the bottom edge always counts, however small it looks.
    sized = [b for b in boxes if b.area >= p.cam_min_area or touching(b)]
    ground = [b for b in sized if b.bottom >= p.cam_ground_bottom]
    ahead = [b for b in ground if overlaps(b, lo, hi)]
    near = [b for b in ahead if b.bottom >= p.cam_near_bottom
            or b.area >= p.cam_near_area or touching(b)]
    closeish = [b for b in sized if b.area >= p.cam_close_area or touching(b)]
    close = [b for b in closeish if overlaps(b, lo, hi)]
    side_close = {'LEFT': False, 'RIGHT': False}
    for b in closeish:
        if not overlaps(b, lo, hi):
            side_close['LEFT' if b.x < 0.5 else 'RIGHT'] = True
    exit_block = [b for b in ground if overlaps(b, exit_lo, exit_hi)]
    gl = widest_gap(ground, 0.0, 0.5, p.corridor_pad)
    gr = widest_gap(ground, 0.5, 1.0, p.corridor_pad)
    center = None
    if ahead:
        center = (min(b.left for b in ahead) + max(b.right for b in ahead)) / 2.0
    distances = [d for d in (ground_distance_cm(b.bottom, p) for b in ahead) if d is not None]
    return SimpleNamespace(boxes=tuple(boxes), ahead=tuple(ahead), near=tuple(near),
                           close=tuple(close), exit_block=tuple(exit_block),
                           side_close=side_close,
                           gaps={'LEFT': gl[1] - gl[0], 'RIGHT': gr[1] - gr[0]},
                           center=center, ground_cm=min(distances) if distances else None)


# ----------------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------------

class _Sonar:
    __slots__ = ('valid', 'cm', 'ever_valid', 'close_cm', 'close_time')

    def __init__(self):
        self.valid = False
        self.cm = NO_ECHO_CM
        self.ever_valid = False
        self.close_cm = None
        self.close_time = None


class _Dwell:
    """Tracks how long, and over how many new samples, a condition has held."""

    def __init__(self):
        self.since = None
        self.base = 0

    def update(self, condition, now, counter):
        if not condition:
            self.since = None
            return 0, 0.0
        if self.since is None:
            self.since, self.base = now, counter - 1
        return counter - self.base, now - self.since

    def reset(self):
        self.since = None


class FusedController:
    """Pure decision logic. Standard library only; every method takes `now`
    (seconds on the same monotonic clock as the camera stamps), so a recorded
    log replays to identical decisions.

    step(now) returns (linear_x, angular_z, state, reason).
    """

    def __init__(self, params=None, commands_motors=False):
        self.p = params if params is not None else FusedParams()
        self.p.validate()
        # Budgets and stall detection only apply when the commands actually
        # drive motors (as v9: log-only mode never expires a fake turn).
        self.commands_motors = bool(commands_motors)
        self.state = 'STARTUP'
        self.state_since = None
        self.reason = 'WAIT_INPUTS'
        self.halt_reason = None
        self.halt_detail = ''
        self.events = []
        self.warned = set()
        self.start_time = None
        self.last_step = None
        self.v_out = 0.0
        self.w_left_out = 0.0
        self.command = (0.0, 0.0, 'STARTUP', 'WAIT_INPUTS')
        # Camera.
        self.cam_session = None
        self.cam_seq = -1
        self.cam_stamp = None
        self.cam_boxes = ()
        self.cam_view = camera_view((), self.p)
        self.cam_frames = 0
        self.cam_duplicates = 0
        self.cam_exit_clear_frames = 0
        self.cam_quiet_frames = 0
        self.startup_frame_base = 0
        # Ultrasonic.
        self.sonar = {name: _Sonar() for name in SONARS}
        self.us_rx = None
        self.us_msgs = 0
        self.us_samples = 0
        self.us_last_t = None
        self.us_high_t = None
        # Motor status (DBG).
        self.mot = None
        self.mot_rx = None
        self.mot_count = 0
        self.mot_high_t = None
        self.mot_malformed = []
        self.mot_malformed_total = 0
        self.stall_window = None
        self.stall_times = []
        self.stall_total = 0
        self.stall_pending = False
        self.veto_pending = None
        # Heading (measured only).
        self.heading = 0.0
        self.heading_epoch = 0
        self.heading_ready = False
        self.heading_rx = None
        self.heading_samples = 0
        self.saved_heading = None
        self.cruise_heading = None
        # Maneuver.
        self.maneuver = None
        self.maneuver_count = 0
        self.side = None
        self.pending_side = None
        self.side_confirm = 0
        self.last_eval_token = None
        self.obstacle_seen = False
        self.target_boxes = ()
        self.front_block_latch = False
        self.front_block_by = None
        self.unblock_rot = 0.0
        self.rotate_used = 0.0
        self.arc_started = None
        self.pass_started = None
        self.return_started = None
        self.wait_entry = (0, 0)
        self.last_selftest_prompt = None
        self.front_clear = _Dwell()
        self.rotate_exit = _Dwell()
        self.pass_clear = _Dwell()
        self.heading_settle = _Dwell()

    # -- events --------------------------------------------------------------

    def event(self, now, name, **detail):
        record = {'t': now, 'event': name}
        record.update(detail)
        self.events.append(record)

    def warn_once(self, now, name, **detail):
        if name not in self.warned:
            self.warned.add(name)
            self.event(now, name, **detail)

    def drain_events(self):
        events, self.events = self.events, []
        return events

    def _halt(self, now, reason, detail=''):
        if self.halt_reason is None:
            self.halt_reason = reason
            self.halt_detail = detail
            self.event(now, 'HALT', reason=reason, detail=detail)
            if self.maneuver is not None:
                self._end_maneuver(now, 'HALTED')
        self.state = 'HALTED'

    # -- inputs ---------------------------------------------------------------

    def receive_camera(self, data, now):
        """Validate exactly like v9's receive(): schema, inference, stamp
        freshness, sequence ordering and session. Malformed data or a session
        change latches a halt; duplicate/out-of-order frames are ignored."""
        if self.halt_reason:
            return
        p = self.p
        try:
            obs = json.loads(data)
            if not isinstance(obs, dict) or obs.get('schema') != CAMERA_SCHEMA:
                raise ValueError('Invalid schema')
            if obs.get('inference_enabled') is not True:
                raise ValueError('Inference disabled')
            stamp_ns = obs['capture_received_monotonic_ns']
            seq = obs['sequence']
            session = obs['session_id']
            if (type(stamp_ns) is not int or type(seq) is not int or seq < 0
                    or not isinstance(session, str) or not session):
                raise ValueError('Invalid frame metadata')
            stamp = stamp_ns / 1e9
            if not 0 <= now - stamp < p.camera_timeout_s:
                # A frame that is already stale never refreshes freshness.
                if p.latch_on_stale:
                    self._halt(now, 'CAMERA_STALE_FRAME', f'age={now - stamp:.3f}s')
                else:
                    self.event(now, 'CAMERA_STALE_FRAME_IGNORED', age_s=round(now - stamp, 3))
                return
            if self.cam_session is not None and session != self.cam_session:
                self._halt(now, 'CAMERA_SESSION_CHANGED')
                return
            if seq <= self.cam_seq:
                self.cam_duplicates += 1
                return
            if self.cam_stamp is not None and stamp <= self.cam_stamp:
                raise ValueError('Nonincreasing capture timestamp')
            boxes = parse_camera_boxes(obs, p)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            self._halt(now, 'INVALID_CAMERA_DATA', str(exc))
            return
        self.cam_session, self.cam_seq, self.cam_stamp = session, seq, stamp
        self.cam_boxes = tuple(boxes)
        view = camera_view(boxes, p)
        self.cam_view = view
        self.cam_frames += 1
        self.cam_exit_clear_frames = 0 if view.exit_block else self.cam_exit_clear_frames + 1
        camera_trigger = bool(view.near or view.close or (p.caution_on_cam_ahead and view.ahead))
        self.cam_quiet_frames = 0 if camera_trigger else self.cam_quiet_frames + 1
        if self.maneuver is not None:
            if self.target_boxes:
                matched = tuple(b for b in boxes
                                if any(same_obstacle(old, b) for old in self.target_boxes))
                if matched:
                    self.target_boxes = matched
            elif view.ahead:
                self.target_boxes = tuple(view.ahead)

    def receive_ultrasonic(self, data, now):
        """Strictly parse the bridge string; FRONT/LEFT/RIGHT only (BACK disabled)."""
        if self.halt_reason:
            return
        p = self.p
        try:
            msg = parse_ultrasonic(data)
        except (ValueError, TypeError) as exc:
            self._halt(now, 'INVALID_ULTRASONIC_DATA', str(exc))
            return
        t = msg['t']
        # The bridge's T comes from the most recently received sensor line, so
        # it can step back by up to ~180 ms (cross-sensor ping order). Only a
        # larger backstep (wrap-aware) means the microcontroller restarted.
        if self.us_high_t is not None:
            ahead = u32_ahead(t, self.us_high_t)
            if ahead > 0:
                self.us_high_t = t
            elif -ahead > p.us_t_backstep_ms:
                self._halt(now, 'ULTRASONIC_MCU_RESET', f'T {self.us_high_t} -> {t}')
                return
        else:
            self.us_high_t = t
        if t != self.us_last_t:
            self.us_samples += 1
        self.us_last_t = t
        self.us_rx = now
        self.us_msgs += 1
        for name in SONARS:
            valid, cm = msg[name]
            s = self.sonar[name]
            if name == 'LEFT' and p.ignore_left_sonar:
                s.valid, s.cm, s.ever_valid = False, NO_ECHO_CM, True
                continue
            s.valid = valid
            if valid:
                s.cm = cm
                s.ever_valid = True
                if cm < p.slow_cm:
                    s.close_cm, s.close_time = cm, now
                elif cm > p.clear_cm:
                    s.close_cm, s.close_time = None, None
            else:
                s.cm = NO_ECHO_CM

    def receive_motor_status(self, data, now):
        """Firmware DBG line: stall detection, veto, profile flags, encoder heading."""
        if self.halt_reason:
            return
        p = self.p
        try:
            m = parse_motor_status(data)
        except (ValueError, TypeError) as exc:
            # Malformed DBG lines are counted and warned about; they halt only
            # when motor status is required or they repeat.
            self.mot_malformed_total += 1
            self.mot_malformed = [t for t in self.mot_malformed
                                  if now - t <= p.motor_malformed_window_s] + [now]
            self.event(now, 'MOTOR_STATUS_MALFORMED', count=self.mot_malformed_total,
                       error=str(exc))
            if p.require_motor_status:
                self._halt(now, 'INVALID_MOTOR_STATUS', str(exc))
            elif len(self.mot_malformed) >= p.motor_malformed_halt_count:
                self._halt(now, 'REPEATED_INVALID_MOTOR_STATUS',
                           f'{len(self.mot_malformed)} in {p.motor_malformed_window_s:g}s')
            return
        if self.mot_high_t is not None:
            ahead = u32_ahead(m['t'], self.mot_high_t)
            if ahead > 0:
                self.mot_high_t = m['t']
            elif -ahead > p.us_t_backstep_ms:
                self._halt(now, 'MOTOR_STATUS_MCU_RESET', f'T {self.mot_high_t} -> {m["t"]}')
                return
        else:
            self.mot_high_t = m['t']
        if m['mode'] not in ('IDLE', 'MANUAL'):
            # Firmware AUTO or RAW_PWM means another controller owns the motors.
            self._halt(now, 'UNEXPECTED_FIRMWARE_MODE', m['mode'][:32])
            return
        if m['lidar_only'] or not m['sonar_veto']:
            self.warn_once(now, 'FIRMWARE_SONAR_VETO_OFF',
                           message='Firmware sonar veto is OFF (LIDAR_ONLY profile): this '
                                   'node and the operator are the only collision guards')
        previous, previous_rx = self.mot, self.mot_rx
        self.mot, self.mot_rx = m, now
        self.mot_count += 1
        continuous = False
        if previous is not None:
            dl = m['enc'][0] - previous['enc'][0]
            dr = m['enc'][1] - previous['enc'][1]
            gap = now - previous_rx
            if abs(dl) > p.enc_max_jump or abs(dr) > p.enc_max_jump or gap > p.motor_status_timeout_s:
                self.stall_window = None
                if p.use_encoder_heading:
                    self.heading_epoch += 1
                    self.event(now, 'HEADING_RESET', reason='ENCODER_JUMP' if gap <= p.motor_status_timeout_s
                               else 'MOTOR_STATUS_GAP', dl=dl, dr=dr)
            else:
                continuous = True
                if p.use_encoder_heading:
                    left, right = (dr, dl) if p.enc_swap else (dl, dr)
                    left *= p.enc_left_sign
                    right *= p.enc_right_sign
                    metres_per_count = math.pi * p.wheel_diameter_m / p.counts_per_wheel_rev
                    # Left-positive (physical) turn: the right wheel travels further.
                    self.heading = wrap_angle(self.heading + (right - left) * metres_per_count
                                              / p.track_width_m)
                    self.heading_samples += 1
        if p.use_encoder_heading:
            self.heading_ready = True
            self.heading_rx = now
        self._check_stall(m, now, continuous)
        if (m['doing'] == 'BLOCKED BY VETO' and self.commands_motors
                and (self.v_out != 0.0 or self.w_left_out != 0.0)):
            self.veto_pending = m['why'] or 'veto'
            self.event(now, 'FIRMWARE_VETO', why=m['why'])

    def _check_stall(self, m, now, continuous):
        p = self.p
        commanding = self.commands_motors and (self.v_out != 0.0 or self.w_left_out != 0.0)
        powered = m['pwm'][0] != 0 or m['pwm'][1] != 0
        if not (commanding and powered and continuous):
            self.stall_window = None if not (commanding and powered) else (m['t'], m['enc'])
            return
        if self.stall_window is None:
            self.stall_window = (m['t'], m['enc'])
            return
        t0, enc0 = self.stall_window
        moved = abs(m['enc'][0] - enc0[0]) + abs(m['enc'][1] - enc0[1])
        if moved >= p.stall_min_counts:
            self.stall_window = (m['t'], m['enc'])
            return
        if u32_ahead(m['t'], t0) >= p.stall_s * 1000.0:
            self.stall_window = None
            self.stall_total += 1
            self.stall_times = [t for t in self.stall_times if now - t <= p.stall_window_s] + [now]
            self.event(now, 'STALL', count_in_window=len(self.stall_times), pwm=list(m['pwm']),
                       enc=list(m['enc']))
            if len(self.stall_times) >= p.stall_count:
                self._halt(now, 'REPEATED_STALL',
                           f'{len(self.stall_times)} stalls in {p.stall_window_s:g}s')
            else:
                self.stall_pending = True

    def receive_odom(self, yaw, now):
        """Optional /odom yaw hook (use_odom). Disabled by default: firmware v4
        sends no ODOM and its ODOM math uses placeholder geometry."""
        if self.halt_reason or not self.p.use_odom:
            return
        try:
            yaw = finite(yaw)
        except (ValueError, TypeError) as exc:
            self._halt(now, 'INVALID_ODOM', str(exc))
            return
        if self.heading_rx is not None and now - self.heading_rx > self.p.odom_timeout_s:
            self.heading_epoch += 1
            self.event(now, 'HEADING_RESET', reason='ODOM_GAP')
        self.heading = wrap_angle(yaw)
        self.heading_ready = True
        self.heading_rx = now
        self.heading_samples += 1

    # -- derived status ---------------------------------------------------------

    def _heading(self, now):
        p = self.p
        if p.use_encoder_heading:
            timeout = p.motor_status_timeout_s
        elif p.use_odom:
            timeout = p.odom_timeout_s
        else:
            return None
        if not self.heading_ready or self.heading_rx is None:
            return None
        if not 0 <= now - self.heading_rx < timeout:
            return None
        return (self.heading, self.heading_epoch)

    def sonar_status(self, name, now):
        """('VALID', cm), ('STICKY', last close cm) or ('UNKNOWN', None)."""
        s = self.sonar[name]
        if s.valid:
            return 'VALID', s.cm
        if s.close_cm is not None and now - s.close_time <= self.p.sticky_close_s:
            return 'STICKY', s.close_cm
        return 'UNKNOWN', None

    def _situation(self, now):
        p = self.p
        cam = self.cam_view
        sonar = {name: self.sonar_status(name, now) for name in SONARS}
        front_kind, front_cm = sonar['FRONT']
        candidates = [front_cm] if front_cm is not None else []
        if cam.ground_cm is not None:
            candidates.append(cam.ground_cm)
        front_eff = min(candidates) if candidates else None
        hard_front = front_eff is not None and front_eff < p.stop_cm
        fresh_close = ((front_kind == 'VALID' and front_cm < p.stop_cm)
                       or (cam.ground_cm is not None and cam.ground_cm < p.stop_cm))
        # front_block_latch: after a front stop, forward motion needs a valid
        # FRONT reading >= arc_min_front_cm or real commanded rotation. After a
        # stall or veto the sonar already read clear, so only rotation releases
        # it (safety addition a).
        if hard_front:
            self.release_since = None
            if not self.front_block_latch:
                self.event(now, 'FRONT_BLOCK_LATCHED', cm=front_eff, by='FRONT')
                self.front_block_by = 'FRONT'
            if fresh_close or not self.front_block_latch:
                self.unblock_rot = 0.0
            self.front_block_latch = True
        elif self.front_block_latch:
            far_now = (self.front_block_by == 'FRONT' and front_kind == 'VALID'
                       and front_eff is not None and front_eff >= p.arc_min_front_cm)
            if not far_now:
                self.release_since = None
            elif getattr(self, 'release_since', None) is None:
                self.release_since = now
            positive = far_now and now - self.release_since >= p.clear_min_s
            if positive or self.unblock_rot >= p.unblock_rotate_s:
                self.front_block_latch = False
                self.front_block_by = None
                self.event(now, 'FRONT_BLOCK_RELEASED',
                           by='FRONT_READING' if positive else 'ROTATION')
        selftest_ok = all(self.sonar[name].ever_valid for name in SONARS)
        front_unknown = front_kind == 'UNKNOWN'
        block = None
        if hard_front:
            block = 'FRONT_STOP'
        elif self.front_block_latch:
            block = 'FRONT_BLOCK_LATCH'
        elif any(sonar[n][0] in ('VALID', 'STICKY') and sonar[n][1] < p.side_stop_cm
                 for n in ('LEFT', 'RIGHT')):
            block = 'SIDE_TOO_CLOSE'
        elif cam.close:
            block = 'CAMERA_CLOSE'
        elif front_unknown and not selftest_ok:
            block = 'UNKNOWN_FRONT_NO_SELFTEST'
        elif front_unknown and cam.near:
            block = 'UNKNOWN_FRONT_CAMERA_NEAR'
        caps = [p.cruise_speed, p.max_v]
        if front_unknown:
            caps.append(p.unknown_front_speed)
        if front_eff is not None and front_eff < p.slow_cm:
            caps.append(p.avoid_speed)
        if cam.ahead:
            caps.append(p.avoid_speed)
        front_close = front_eff is not None and front_eff < p.slow_cm
        trigger = bool(front_close or cam.near or cam.close
                       or (p.caution_on_cam_ahead and cam.ahead))
        trigger_source = 'SONAR' if front_close else 'CAMERA'
        clear_now = (front_kind == 'VALID' and front_cm > p.clear_cm) or front_unknown
        if cam.ground_cm is not None and cam.ground_cm <= p.clear_cm:
            clear_now = False
        n, elapsed = self.front_clear.update(clear_now, now, self.us_samples)
        rank, eligible = {}, {}
        for side in SIDES:
            kind, cm = sonar[side]
            if kind == 'UNKNOWN':
                r = 2
            elif cm < p.side_min_cm:
                r = 0
            elif cm > p.side_clear_cm:
                r = 3
            else:
                r = 1
            rank[side] = r
            eligible[side] = r > 0 and not cam.side_close[side]
        spin_sides_ok = all(sonar[s][0] == 'UNKNOWN' or sonar[s][1] > p.rotate_side_min_cm
                            for s in SIDES)
        return SimpleNamespace(
            sonar=sonar, front_kind=front_kind, front_cm=front_cm, front_eff=front_eff,
            hard_front=hard_front, selftest_ok=selftest_ok, fwd_allowed=block is None,
            fwd_block=block, v_cap=min(caps), trigger=trigger, trigger_source=trigger_source,
            front_clear_ok=n >= p.clear_samples_n and elapsed >= p.clear_min_s,
            arc_front_ok=front_eff is None or front_eff >= p.arc_min_front_cm,
            rank=rank, eligible=eligible, spin_sides_ok=spin_sides_ok,
            spin_front_ok=front_eff is None or front_eff >= p.rotate_front_min_cm,
            cam=cam)

    # -- state bookkeeping ---------------------------------------------------------

    def _enter(self, now, state):
        if state != self.state:
            self.event(now, 'STATE', frm=self.state, to=state)
        self.state = state
        self.state_since = now
        if state == 'STARTUP':
            self.startup_frame_base = self.cam_frames
            self.stall_pending = False
            self.veto_pending = None
            self.stall_window = None
        elif state == 'CAUTION':
            self.pending_side = None
            self.side_confirm = 0
            self.last_eval_token = None
        elif state == 'AVOID_ARC':
            self.arc_started = now
        elif state == 'ROTATE_IN_PLACE':
            self.rotate_exit.reset()
            if self.maneuver is not None:
                self.maneuver['rotated'] = True
        elif state == 'PASS':
            self.pass_started = now
            self.pass_clear.reset()
        elif state == 'RETURN_HEADING':
            self.return_started = now
            self.heading_settle.reset()
        elif state == 'WAIT_BLOCKED':
            self.wait_entry = (self.us_msgs, self.cam_frames)
        elif state == 'CRUISE':
            self.cruise_heading = None

    def _ensure_maneuver(self, now, source):
        if self.maneuver is not None:
            return
        self.maneuver_count += 1
        self.maneuver = {'id': self.maneuver_count, 'start': now, 'source': source,
                         'rotated': False, 'switched': False}
        self.side = None
        self.obstacle_seen = False
        self.target_boxes = tuple(self.cam_view.ahead)
        heading = self._heading(now)
        if self.saved_heading is None and heading is not None:
            self.saved_heading = heading
        self.event(now, 'MANEUVER_START', id=self.maneuver_count, source=source)

    def _end_maneuver(self, now, outcome, **detail):
        m = self.maneuver
        if m is None:
            return
        kind = 'ROTATE_ARC' if m['rotated'] else 'ARC'
        self.event(now, 'MANEUVER_END', id=m['id'], outcome=outcome, type=kind,
                   source=m['source'], side=self.side, switched=m['switched'],
                   duration_s=round(now - m['start'], 3), **detail)
        self.maneuver = None
        self.side = None
        self.rotate_used = 0.0
        self.target_boxes = ()
        self.obstacle_seen = False

    def _choose_side(self, sit, previous=None):
        """Physical side to turn toward, or None if no side is eligible.
        Order: sonar rank (open > unknown > narrow; blocked never), camera gap
        >= min_gap, wider gap by gap_margin, away from the obstacle (v9), the
        previous side, then LEFT."""
        p = self.p
        eligible = [s for s in SIDES if sit.eligible[s]]
        if not eligible:
            return None
        if len(eligible) == 1:
            return eligible[0]
        if sit.rank['LEFT'] != sit.rank['RIGHT']:
            return 'LEFT' if sit.rank['LEFT'] > sit.rank['RIGHT'] else 'RIGHT'
        gl, gr = sit.cam.gaps['LEFT'], sit.cam.gaps['RIGHT']
        if (gl >= p.min_gap) != (gr >= p.min_gap):
            return 'LEFT' if gl >= p.min_gap else 'RIGHT'
        if gr - gl > p.gap_margin:
            return 'RIGHT'
        if gl - gr > p.gap_margin:
            return 'LEFT'
        if sit.cam.center is not None:
            return 'RIGHT' if sit.cam.center < 0.45 else 'LEFT'
        if previous in eligible:
            return previous
        return 'LEFT'

    def _keep_side(self, now, sit):
        """Hysteresis: keep the chosen side unless it becomes blocked."""
        if self.side is None:
            self.side = self._choose_side(sit)
            return self.side
        if sit.eligible[self.side]:
            return self.side
        other = other_side(self.side)
        if sit.eligible[other]:
            self.event(now, 'SIDE_SWITCH', frm=self.side, to=other)
            self.side = other
            if self.maneuver is not None:
                self.maneuver['switched'] = True
            return other
        return None

    def _can_rotate(self, sit, side):
        if side is None or not sit.eligible[side]:
            return False
        if self.commands_motors and self.rotate_used >= self.p.rotate_budget_s:
            return False
        return sit.spin_sides_ok and sit.spin_front_ok

    def _note_obstacle_side(self, sit):
        if self.side is None:
            return
        kind, cm = sit.sonar[other_side(self.side)]
        if kind in ('VALID', 'STICKY') and cm < self.p.side_clear_cm:
            self.obstacle_seen = True

    def _target_in_corridor(self, sit):
        return any(same_obstacle(old, b) for b in sit.cam.ahead for old in self.target_boxes)

    def _heading_hold(self, now, sit):
        heading = self._heading(now)
        if heading is None:
            self.cruise_heading = None
            return 0.0
        if self.cruise_heading is None or self.cruise_heading[1] != heading[1]:
            self.cruise_heading = heading
            return 0.0
        err = wrap_angle(self.cruise_heading[0] - heading[0])
        w = clamp(self.p.heading_gain * err, -self.p.hold_max_w, self.p.hold_max_w)
        if w != 0.0 and not sit.eligible['LEFT' if w > 0 else 'RIGHT']:
            return 0.0
        return w

    # -- decision -------------------------------------------------------------------

    def step(self, now):
        """One control decision: (linear_x, angular_z, state, reason)."""
        p = self.p
        if self.start_time is None:
            self.start_time = now
        dt = 0.0 if self.last_step is None else clamp(now - self.last_step, 0.0, 0.5)
        if self.commands_motors and self.w_left_out != 0.0:
            # Charge only time actually spent commanding rotation (as v9).
            if self.state == 'ROTATE_IN_PLACE' and self.v_out == 0.0:
                self.rotate_used += dt
            if self.front_block_latch:
                self.unblock_rot += dt
        self.last_step = now
        v_target, w_target, reason, hard, sit = self._decide(now)
        if hard or sit is None:
            v, w_left = 0.0, 0.0
        else:
            v, w_left = self._shape(v_target, w_target, dt, sit)
        if not (math.isfinite(v) and math.isfinite(w_left)):
            self._halt(now, 'NONFINITE_OUTPUT')
            v, w_left, reason = 0.0, 0.0, 'NONFINITE_OUTPUT_RESTART_TO_RETRY'
        self.v_out, self.w_left_out = v, w_left
        self.reason = reason
        angular = 0.0 if w_left == 0.0 else float(p.turn_sign) * w_left
        self.command = (v, angular, self.state, reason)
        return self.command

    def _shape(self, v_target, w_target, dt, sit):
        """Slew-limit ordinary changes, then apply every safety cap last."""
        p = self.p
        v_prev, w_prev = self.v_out, self.w_left_out
        if v_target > v_prev:
            v = min(v_target, max(v_prev + p.v_accel * dt, p.min_moving_speed))
        else:
            v = max(v_target, v_prev - p.v_decel * dt)
        if w_prev * w_target < 0:
            w_prev = 0.0  # never sweep through the opposite side on a reversal
        limit = p.w_rate * dt
        w = w_prev + clamp(w_target - w_prev, -limit, limit)
        # Safety caps: they bind immediately, whatever the slew says.
        v = min(v, sit.v_cap if sit.fwd_allowed else 0.0, p.max_v)
        if v < p.min_moving_speed:
            v = 0.0
        w = clamp(w, -p.max_w, p.max_w)
        if w > 0 and not sit.eligible['LEFT']:
            w = 0.0
        if w < 0 and not sit.eligible['RIGHT']:
            w = 0.0
        if v == 0.0 and w != 0.0 and not (sit.spin_sides_ok and sit.spin_front_ok):
            w = 0.0
        if abs(w) < 1e-9:
            w = 0.0
        return v, w

    def _decide(self, now):
        p = self.p
        if self.halt_reason:
            self.state = 'HALTED'
            return 0.0, 0.0, self.halt_reason + '_RESTART_TO_RETRY', True, None
        if p.use_ground_distance and not ground_distance_active(p):
            self.warn_once(now, 'GROUND_DISTANCE_DISABLED',
                           message='use_ground_distance needs cam_height_m, cam_vfov_deg and a '
                                   'downward cam_tilt_down_deg; it stays disabled')
        if (self.mot_rx is None and self.start_time is not None
                and now - self.start_time >= p.motor_status_grace_s):
            self.warn_once(now, 'NO_MOTOR_STATUS',
                           message='No DBG lines on /esp/motor_status: stall detection and '
                                   'encoder heading are unavailable (bridge debug_serial:=true?)')
        missing = []
        if self.cam_stamp is None:
            missing.append('CAMERA')
        if self.us_rx is None:
            missing.append('ULTRASONIC')
        if p.require_motor_status and self.mot_rx is None:
            missing.append('MOTOR_STATUS')
        if missing:
            if self.state != 'STARTUP':
                self._enter(now, 'STARTUP')
            return 0.0, 0.0, 'WAIT_' + '_'.join(missing), True, None
        stale = None
        if not 0 <= now - self.us_rx < p.us_timeout_s:
            stale = 'ULTRASONIC_STALE'
        elif not 0 <= now - self.cam_stamp < p.camera_timeout_s:
            stale = 'CAMERA_STALE'
        elif p.require_motor_status and not 0 <= now - self.mot_rx < p.motor_status_timeout_s:
            stale = 'MOTOR_STATUS_STALE'
        if stale:
            if p.latch_on_stale:
                self._halt(now, stale)
                return 0.0, 0.0, stale + '_RESTART_TO_RETRY', True, None
            if self.state != 'STARTUP':
                self.event(now, 'STALE_STOP', reason=stale)
                self._end_maneuver(now, 'ABORTED_STALE')
                self._enter(now, 'STARTUP')
            return 0.0, 0.0, stale + '_STOP', True, None

        sit = self._situation(now)
        if self.state == 'STARTUP':
            if self.cam_frames - self.startup_frame_base < p.startup_camera_frames:
                return 0.0, 0.0, 'CHECK_FRESH_INPUTS', True, None
            self._enter(now, 'SONAR_SELFTEST')
        if self.state == 'SONAR_SELFTEST':
            missing = [name for name in SONARS if not self.sonar[name].ever_valid]
            if p.require_sonar_selftest and missing:
                if self.last_selftest_prompt is None or now - self.last_selftest_prompt >= 5.0:
                    self.last_selftest_prompt = now
                    self.event(now, 'SONAR_SELFTEST_PROMPT', missing=missing,
                               message='Hold a hand about 30 cm in front of each sensor: '
                                       + ', '.join(missing))
                return 0.0, 0.0, 'SONAR_SELFTEST_HOLD_HAND_30CM_' + '_'.join(missing), True, None
            self.event(now, 'SONAR_SELFTEST_PASSED' if not missing else 'SONAR_SELFTEST_SKIPPED')
            self._enter(now, 'CRUISE')

        if self.stall_pending or self.veto_pending:
            reason = 'STALL_STOP_REPLAN' if self.stall_pending else 'FIRMWARE_VETO_STOP_REPLAN'
            self.stall_pending = False
            self.veto_pending = None
            self.event(now, 'FRONT_BLOCK_LATCHED', cm=None, by=reason)
            self.front_block_latch = True
            self.front_block_by = 'STALL' if reason.startswith('STALL') else 'VETO'
            self.unblock_rot = 0.0
            self._ensure_maneuver(now, 'STALL' if reason.startswith('STALL') else 'VETO')
            self._enter(now, 'WAIT_BLOCKED')
            return 0.0, 0.0, reason, True, None
        if sit.hard_front and self.state in MOVING_STATES:
            self._ensure_maneuver(now, 'SONAR')
            self._enter(now, 'WAIT_BLOCKED')
            return 0.0, 0.0, 'FRONT_STOP', True, None

        for _ in range(8):
            handler = getattr(self, '_st_' + self.state.lower())
            out = handler(now, sit)
            if out is not None:
                v, w, reason, hard = out
                return v, w, reason, hard, sit
        return 0.0, 0.0, 'TRANSITION_LOOP_STOP', True, None

    # -- state handlers: return (v, w_left, reason, hard) or None after _enter() --

    def _st_cruise(self, now, sit):
        p = self.p
        if sit.trigger:
            self._ensure_maneuver(now, sit.trigger_source)
            self._enter(now, 'CAUTION')
            return None
        if not sit.fwd_allowed:
            return 0.0, 0.0, 'CRUISE_HOLD_' + sit.fwd_block, False
        w = self._heading_hold(now, sit)
        push = 0.0
        for name, sign in (('RIGHT', 1.0), ('LEFT', -1.0)):
            kind, cm = sit.sonar[name]
            if kind in ('VALID', 'STICKY') and cm < p.side_clear_cm:
                push += sign * (p.max_w if cm < p.side_min_cm
                                else min(p.max_w, p.pass_gain * (p.side_clear_cm - cm)))
        if push:
            away = 'RIGHT' if push > 0 else 'LEFT'
            return (min(sit.v_cap, p.avoid_speed), clamp(push, -p.max_w, p.max_w),
                    'CRUISE_STEER_AWAY_FROM_' + away, False)
        if sit.front_kind == 'UNKNOWN':
            reason = 'CRUISE_UNKNOWN_FRONT'
        elif sit.cam.ahead:
            reason = 'CRUISE_SLOW_CAMERA_OBSTACLE_AHEAD'
        else:
            reason = 'CRUISE'
        return sit.v_cap, w, reason, False

    def _st_caution(self, now, sit):
        p = self.p
        if (not sit.trigger and sit.front_clear_ok
                and self.cam_quiet_frames >= p.camera_clear_frames_m):
            self.saved_heading = None
            self._end_maneuver(now, 'CLEARED')
            self._enter(now, 'CRUISE')
            return None
        if self.side is not None and sit.eligible[self.side]:
            confirmed = self.side  # hysteresis within an ongoing maneuver
        else:
            choice = self._choose_side(sit, self.side)
            if choice is None:
                self.event(now, 'NO_ELIGIBLE_SIDE')
                self._enter(now, 'WAIT_BLOCKED')
                return None
            token = (self.us_msgs, self.cam_frames)
            if token != self.last_eval_token:
                self.last_eval_token = token
                if choice == self.pending_side:
                    self.side_confirm += 1
                else:
                    self.pending_side, self.side_confirm = choice, 1
            confirmed = self.pending_side if self.side_confirm >= p.side_confirm_n else None
        if confirmed is None:
            v = min(sit.v_cap, p.avoid_speed) if sit.fwd_allowed else 0.0
            return v, 0.0, 'CAUTION_SLOW_CHOOSING_SIDE', False
        if confirmed != self.side:
            self.side = confirmed
            self.event(now, 'SIDE_CHOSEN', side=confirmed, rank=dict(sit.rank),
                       gaps={k: round(v, 3) for k, v in sit.cam.gaps.items()})
        if sit.fwd_allowed and sit.arc_front_ok:
            self._enter(now, 'AVOID_ARC')
        elif self._can_rotate(sit, self.side):
            self._enter(now, 'ROTATE_IN_PLACE')
        else:
            self._enter(now, 'WAIT_BLOCKED')
        return None

    def _st_avoid_arc(self, now, sit):
        p = self.p
        side = self._keep_side(now, sit)
        if side is None:
            self.event(now, 'SIDES_BLOCKED')
            self._enter(now, 'WAIT_BLOCKED')
            return None
        if now - self.arc_started > p.arc_max_s:
            self.event(now, 'ARC_TIMEOUT_REPLAN')
            self._enter(now, 'WAIT_BLOCKED')
            return None
        if not sit.fwd_allowed or not sit.arc_front_ok:
            self._enter(now, 'ROTATE_IN_PLACE' if self._can_rotate(sit, side) else 'WAIT_BLOCKED')
            return None
        self._note_obstacle_side(sit)
        # The diagonal blind spot: FRONT clear alone is never enough while the
        # camera still shows an obstacle near the corridor.
        if sit.front_clear_ok and self.cam_exit_clear_frames >= p.camera_clear_frames_m:
            self._enter(now, 'PASS')
            return None
        w = p.arc_w if side == 'LEFT' else -p.arc_w
        return min(sit.v_cap, p.avoid_speed), w, 'AVOID_ARC_' + side, False

    def _st_rotate_in_place(self, now, sit):
        p = self.p
        side = self._keep_side(now, sit)
        if not self._can_rotate(sit, side):
            exhausted = self.commands_motors and self.rotate_used >= p.rotate_budget_s
            self.event(now, 'ROTATE_BUDGET_EXHAUSTED' if exhausted else 'ROTATE_NOT_ALLOWED',
                       used_s=round(self.rotate_used, 3))
            self._enter(now, 'WAIT_BLOCKED')
            return None
        n, _ = self.rotate_exit.update(sit.fwd_allowed and sit.arc_front_ok, now, self.us_samples)
        if n >= p.clear_samples_n:
            self._enter(now, 'AVOID_ARC')
            return None
        w = p.rotate_w if side == 'LEFT' else -p.rotate_w
        return 0.0, w, 'ROTATE_' + side, False

    def _st_pass(self, now, sit):
        p = self.p
        if sit.trigger:
            if (self.side is not None and self.target_boxes and self._target_in_corridor(sit)
                    and sit.eligible[self.side] and sit.fwd_allowed and sit.arc_front_ok):
                self.event(now, 'TARGET_REAPPEARED_SAME_SIDE', side=self.side)
                self._enter(now, 'AVOID_ARC')
            else:
                self._enter(now, 'CAUTION')
            return None
        side = self.side if self.side is not None else self._keep_side(now, sit)
        if side is None:
            self._enter(now, 'WAIT_BLOCKED')
            return None
        obstacle = other_side(side)
        if not sit.eligible[side] and not sit.eligible[obstacle]:
            self.event(now, 'SIDES_BLOCKED')
            self._enter(now, 'WAIT_BLOCKED')
            return None
        self._note_obstacle_side(sit)
        kind, cm = sit.sonar[obstacle]
        magnitude = 0.0
        if kind in ('VALID', 'STICKY'):
            if cm < p.side_min_cm:
                magnitude = p.max_w
            elif cm < p.side_clear_cm:
                magnitude = min(p.max_w, p.pass_gain * (p.side_clear_cm - cm))
        if not sit.eligible[side]:
            magnitude = 0.0
        w = magnitude if side == 'LEFT' else -magnitude
        side_clear = kind == 'UNKNOWN' or cm > p.side_clear_cm
        n, _ = self.pass_clear.update(side_clear, now, self.us_samples)
        done = None
        if self.obstacle_seen and n >= p.pass_k:
            done = 'SIDE_CLEAR'
        elif (not self.obstacle_seen and self.cam_exit_clear_frames >= p.camera_clear_frames_m
              and now - self.pass_started >= p.pass_time_s):
            done = 'CAMERA_CLEAR_TIME_LIMIT'
        if done:
            self._end_maneuver(now, 'PASSED', path=done)
            heading = self._heading(now)
            if (self.saved_heading is not None and heading is not None
                    and heading[1] == self.saved_heading[1]):
                self._enter(now, 'RETURN_HEADING')
            else:
                self.saved_heading = None
                self.event(now, 'NO_HEADING_CONTINUE_NEW_HEADING')
                self._enter(now, 'CRUISE')
            return None
        v = min(sit.v_cap, p.avoid_speed) if sit.fwd_allowed else 0.0
        reason = ('PASS_STEER_AWAY_FROM_' + obstacle) if magnitude > 0 else 'PASS_KEEP_SIDE_GAP'
        return v, w, reason, False

    def _st_return_heading(self, now, sit):
        p = self.p
        if sit.trigger:
            self._ensure_maneuver(now, sit.trigger_source)  # the saved heading is kept
            self._enter(now, 'CAUTION')
            return None
        heading = self._heading(now)
        if heading is None or self.saved_heading is None or heading[1] != self.saved_heading[1]:
            self.event(now, 'HEADING_LOST_CONTINUE_NEW_HEADING')
            self.saved_heading = None
            self._enter(now, 'CRUISE')
            return None
        if now - self.return_started > p.return_timeout_s:
            self.event(now, 'RETURN_TIMEOUT_CONTINUE_NEW_HEADING')
            self.saved_heading = None
            self._enter(now, 'CRUISE')
            return None
        err = wrap_angle(self.saved_heading[0] - heading[0])
        n, _ = self.heading_settle.update(abs(err) < p.heading_tol_rad, now, self.heading_samples)
        if n >= p.clear_samples_n:
            target = self.saved_heading
            self.event(now, 'RETURNED_TO_HEADING', error_rad=round(err, 4))
            self.saved_heading = None
            self._enter(now, 'CRUISE')
            self.cruise_heading = target
            return None
        w = clamp(p.heading_gain * err, -p.return_max_w, p.return_max_w)
        if w != 0.0 and not sit.eligible['LEFT' if w > 0 else 'RIGHT']:
            w = 0.0
        v = min(sit.v_cap, p.avoid_speed) if sit.fwd_allowed else 0.0
        return v, w, 'RETURN_HEADING', False

    def _st_wait_blocked(self, now, sit):
        p = self.p
        if (now - self.state_since < p.wait_dwell_s or self.us_msgs == self.wait_entry[0]
                or self.cam_frames == self.wait_entry[1]):
            return 0.0, 0.0, 'WAIT_BLOCKED_DWELL', True
        if sit.front_clear_ok and sit.fwd_allowed and not sit.trigger:
            if self.maneuver is not None and self.side is not None:
                self._enter(now, 'PASS')
            else:
                self.saved_heading = None
                self._end_maneuver(now, 'CLEARED_AFTER_WAIT')
                self._enter(now, 'CRUISE')
            return None
        side = self._keep_side(now, sit)
        if side is not None:
            if sit.fwd_allowed and sit.arc_front_ok:
                self._enter(now, 'AVOID_ARC')
                return None
            if self._can_rotate(sit, side):
                self._enter(now, 'ROTATE_IN_PLACE')
                return None
        if side is None:
            detail = 'NO_ELIGIBLE_SIDE'
        elif self.commands_motors and self.rotate_used >= p.rotate_budget_s:
            detail = 'ROTATE_BUDGET_EXHAUSTED'
        elif not sit.fwd_allowed:
            detail = sit.fwd_block
        else:
            detail = 'FRONT_TOO_CLOSE_TO_ARC'
        return 0.0, 0.0, 'WAIT_BLOCKED_' + detail, True

    def _st_halted(self, now, sit):
        return 0.0, 0.0, (self.halt_reason or 'HALTED') + '_RESTART_TO_RETRY', True

    # -- reporting -------------------------------------------------------------

    def status_dict(self, now):
        """JSON-serializable summary for /camera_fused_avoid/state."""
        def sonar_entry(name):
            kind, cm = self.sonar_status(name, now)
            return {'status': kind.lower(), 'cm': cm}

        view = self.cam_view
        heading = self._heading(now)
        heading_info = None
        if heading is not None:
            error = None
            if self.saved_heading is not None and self.saved_heading[1] == heading[1]:
                error = round(wrap_angle(self.saved_heading[0] - heading[0]), 4)
            heading_info = {'value_rad': round(heading[0], 4), 'error_rad': error}
        motor = None
        if self.mot is not None:
            motor = {'age_s': round(now - self.mot_rx, 3), 'mode': self.mot['mode'],
                     'doing': self.mot['doing'], 'pwm': list(self.mot['pwm']),
                     'enc': list(self.mot['enc']), 'lidar_only': self.mot['lidar_only'],
                     'sonar_veto': self.mot['sonar_veto'], 'malformed': self.mot_malformed_total}
        return {
            'schema': STATE_SCHEMA, 'state': self.state, 'reason': self.reason,
            'v': self.command[0], 'w': self.command[1], 'turn_sign': self.p.turn_sign,
            'commands_motors': self.commands_motors,
            'front': sonar_entry('FRONT'), 'left': sonar_entry('LEFT'),
            'right': sonar_entry('RIGHT'),
            'ultrasonic_age_s': None if self.us_rx is None else round(now - self.us_rx, 3),
            'camera': {'age_s': None if self.cam_stamp is None else round(now - self.cam_stamp, 3),
                       'sequence': self.cam_seq, 'boxes': len(self.cam_boxes),
                       'ahead': len(view.ahead), 'near': len(view.near), 'close': len(view.close),
                       'exit_clear_frames': self.cam_exit_clear_frames,
                       'gap_left': round(view.gaps['LEFT'], 3),
                       'gap_right': round(view.gaps['RIGHT'], 3),
                       'ground_cm': view.ground_cm, 'duplicates': self.cam_duplicates},
            'motor': motor, 'heading': heading_info, 'side': self.side,
            'maneuver': None if self.maneuver is None else self.maneuver['id'],
            'front_block_latch': self.front_block_by if self.front_block_latch else None,
            'rotate_used_s': round(self.rotate_used, 3),
            'selftest': {name: self.sonar[name].ever_valid for name in SONARS},
            'stalls': self.stall_total, 'halt_reason': self.halt_reason,
        }


# ----------------------------------------------------------------------------
# Logging and replay
# ----------------------------------------------------------------------------

class FusedLogger:
    """JSONL log of every input (with its receive time) and every decision.

    Records: {"k":"hdr",...} once, then "cam"/"us"/"mot" {"t","d"} raw inputs,
    "odom" {"t","yaw"}, "step" {"t","v","w","s","r"} decisions and "ev" events.
    """

    FLUSH_S = 0.5

    def __init__(self, directory, params, commands_motors, argv=None):
        os.makedirs(directory, exist_ok=True)
        stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        for index in range(1000):
            suffix = '' if index == 0 else f'_{index}'
            path = os.path.join(directory, f'fused_avoid_{stamp}_{os.getpid()}{suffix}.jsonl')
            try:
                self._file = open(path, 'x', encoding='utf-8')
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError('Could not create a unique log file')
        self.path = path
        self._last_flush = time.monotonic()
        self.write({'k': 'hdr', 'schema': LOG_SCHEMA, 'created_unix': time.time(),
                    'commands_motors': bool(commands_motors), 'params': params.to_dict(),
                    'argv': list(argv or [])})
        self.flush()

    def write(self, record):
        self._file.write(json.dumps(record, separators=(',', ':')) + '\n')
        now = time.monotonic()
        if now - self._last_flush >= self.FLUSH_S:
            self.flush()

    def input(self, kind, now, data):
        self.write({'k': kind, 't': now, 'd': data})

    def odom(self, now, yaw):
        self.write({'k': 'odom', 't': now, 'yaw': yaw})

    def step(self, now, out):
        v, w, state, reason = out
        self.write({'k': 'step', 't': now, 'v': v, 'w': w, 's': state, 'r': reason})

    def events(self, events):
        for event in events:
            record = {'k': 'ev'}
            record.update(event)
            self.write(record)

    def flush(self):
        self._file.flush()
        self._last_flush = time.monotonic()

    def close(self):
        if not self._file.closed:
            self._file.flush()
            self._file.close()


class FusedRuntime:
    """Controller plus optional logger. Shared by the ROS node, the tests and
    the replay tool, so the logged path is exactly the driven path."""

    def __init__(self, params, commands_motors=False, log_dir=None, argv=None):
        self.controller = FusedController(params, commands_motors)
        self.logger = FusedLogger(log_dir, params, commands_motors, argv) if log_dir else None

    def camera(self, data, now):
        if self.logger:
            self.logger.input('cam', now, data)
        self.controller.receive_camera(data, now)

    def ultrasonic(self, data, now):
        if self.logger:
            self.logger.input('us', now, data)
        self.controller.receive_ultrasonic(data, now)

    def motor_status(self, data, now):
        if self.logger:
            self.logger.input('mot', now, data)
        self.controller.receive_motor_status(data, now)

    def odom(self, yaw, now):
        if self.logger:
            self.logger.odom(now, yaw)
        self.controller.receive_odom(yaw, now)

    def tick(self, now):
        out = self.controller.step(now)
        events = self.controller.drain_events()
        if self.logger:
            self.logger.step(now, out)
            self.logger.events(events)
        return out, events

    def close(self):
        if self.logger:
            self.logger.close()


def read_log(path):
    """Read a --log-dir JSONL file; a truncated final line (crash) is ignored."""
    records = []
    with open(path, encoding='utf-8') as handle:
        lines = handle.read().split('\n')
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if number >= len(lines) - 1:
                break  # last line cut off by a crash or power loss
            raise
    if not records or records[0].get('k') != 'hdr' or records[0].get('schema') != LOG_SCHEMA:
        raise ValueError(f'{path}: not a {LOG_SCHEMA} log')
    return records


def replay_records(records, overrides=None):
    """Re-run FusedController on recorded inputs; compare every decision.

    `overrides` ({param: value}) re-runs with changed parameters ("what if"),
    in which case mismatches are expected and reported, not an error.
    """
    header = records[0]
    if header.get('k') != 'hdr':
        raise ValueError('Log does not start with a header record')
    values = dict(header['params'])
    values.update(overrides or {})
    controller = FusedController(FusedParams.from_mapping(values), header['commands_motors'])
    mismatches, steps, events = [], 0, []
    for index, record in enumerate(records[1:], 1):
        kind = record.get('k')
        if kind == 'cam':
            controller.receive_camera(record['d'], record['t'])
        elif kind == 'us':
            controller.receive_ultrasonic(record['d'], record['t'])
        elif kind == 'mot':
            controller.receive_motor_status(record['d'], record['t'])
        elif kind == 'odom':
            controller.receive_odom(record['yaw'], record['t'])
        elif kind == 'step':
            steps += 1
            v, w, state, reason = controller.step(record['t'])
            events.extend(controller.drain_events())
            expected = (record['v'], record['w'], record['s'], record['r'])
            if (abs(v - expected[0]) > 1e-12 or abs(w - expected[1]) > 1e-12
                    or state != expected[2] or reason != expected[3]):
                mismatches.append({'index': index, 't': record['t'],
                                   'logged': list(expected), 'replayed': [v, w, state, reason]})
        elif kind == 'ev':
            continue
        else:
            raise ValueError(f'Unknown log record kind {kind!r} at line {index + 1}')
    return {'steps': steps, 'mismatches': mismatches, 'events': events}


# ----------------------------------------------------------------------------
# Simulation helpers (tests, replay fixtures)
# ----------------------------------------------------------------------------

def sim_ultrasonic(t_ms, front=None, left=None, right=None):
    """Bridge-format ultrasonic string; None means VALID:0 (published as 400.0)."""
    def part(value):
        return (NO_ECHO_CM, 0) if value is None else (float(value), 1)
    (f, vf), (l, vl), (r, vr) = part(front), part(left), part(right)
    return (f'T:{int(t_ms) % U32}|FRONT:{f:.1f}|LEFT:{l:.1f}|RIGHT:{r:.1f}|BACK:400.0|'
            f'VALID_FRONT:{vf}|VALID_LEFT:{vl}|VALID_RIGHT:{vr}|VALID_BACK:0')


def sim_box(x=0.5, width=0.18, bottom=0.9, height=0.4, class_id=0, confidence=0.9,
            track_id=None, image=(1000, 1000)):
    """Detection dict in the toolkit format; geometry in image fractions."""
    w_px, h_px = image
    left, right = max(0.0, x - width / 2), min(1.0, x + width / 2)
    top = max(0.0, bottom - height)
    return {'class_id': class_id, 'label': 'obstacle', 'confidence': confidence,
            'xyxy_px': [left * w_px, top * h_px, right * w_px, bottom * h_px],
            'center_normalized': [(left + right) / 2, (top + bottom) / 2],
            'area_fraction': (right - left) * (bottom - top), 'track_id': track_id}


def sim_observation(sequence, stamp_s, boxes=(), session='sim', inference=True,
                    width=1000, height=1000):
    return json.dumps({
        'schema': CAMERA_SCHEMA, 'session_id': session, 'sequence': sequence,
        'capture_received_unix_ns': 0, 'capture_received_monotonic_ns': int(stamp_s * 1e9),
        'timestamp_basis': 'host_after_capture_read_not_sensor_exposure',
        'image': {'width': width, 'height': height, 'coordinate_system': 'image_x_right_y_down'},
        'inference_enabled': inference,
        'state': ('detections' if boxes else 'no_detections') if inference else 'camera_only',
        'detections': list(boxes)})


def sim_dbg(t_ms, pwm=(0, 0), enc=(0, 0), mode='MANUAL', doing='FORWARD', why='host command',
            lidar_only=True):
    lo = 1 if lidar_only else 0
    return (f'DBG|T:{int(t_ms) % U32}|MODE:{mode}|DOING:{doing}|WHY:{why}|F:noecho|L:noecho|'
            f'R:noecho|V:0.00|W:0.00|PWM:{pwm[0]}/{pwm[1]}|AUTOEN:0|ENC:{enc[0]}/{enc[1]}|'
            f'TX_QUEUE:1|LIDAR_ONLY:{lo}|SONAR_VETO:{1 - lo}')


# ----------------------------------------------------------------------------
# ROS 2 node
# ----------------------------------------------------------------------------

def split_ros_args(argv):
    """Separate our own CLI options from a `--ros-args ... [--]` section."""
    own, ros, in_ros = [], [], False
    for token in argv:
        if token == '--ros-args':
            in_ros = True
            ros.append(token)
        elif in_ros and token == '--':
            in_ros = False
            ros.append(token)
        elif in_ros:
            ros.append(token)
        else:
            own.append(token)
    return own, ros


QUIET_EVENTS = ('STATE',)
WARN_EVENTS = ('HALT', 'STALL', 'FIRMWARE_VETO', 'NO_MOTOR_STATUS', 'FIRMWARE_SONAR_VETO_OFF',
               'MOTOR_STATUS_MALFORMED', 'STALE_STOP', 'ROTATE_BUDGET_EXHAUSTED',
               'HEADING_RESET', 'ARC_TIMEOUT_REPLAN', 'CAMERA_STALE_FRAME_IGNORED',
               'SONAR_SELFTEST_PROMPT')


def run_node(args, ros_args):
    import signal

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from rcl_interfaces.msg import ParameterDescriptor
    from std_msgs.msg import String
    from geometry_msgs.msg import Twist

    init_kwargs = {}
    try:
        from rclpy.signals import SignalHandlerOptions
        init_kwargs['signal_handler_options'] = SignalHandlerOptions.NO
    except ImportError:
        pass
    rclpy.init(args=[sys.argv[0]] + list(ros_args), **init_kwargs)

    class FusedAvoidNode(Node):
        def __init__(self):
            super().__init__('fused_avoid')
            defaults = FusedParams()
            values = {}
            for f in fields(FusedParams):
                self.declare_parameter(f.name, getattr(defaults, f.name),
                                       ParameterDescriptor(dynamic_typing=True))
                values[f.name] = self.get_parameter(f.name).value
            params = FusedParams.from_mapping(values)
            self.runtime = FusedRuntime(params, commands_motors=args.publish_preview,
                                        log_dir=args.log_dir, argv=sys.argv)
            self.cmd_pub = (self.create_publisher(Twist, PREVIEW_TOPIC, 10)
                            if args.publish_preview else None)
            self.state_pub = self.create_publisher(String, STATE_TOPIC, 10)
            reliable = QoSProfile(depth=10)
            self.create_subscription(String, CAMERA_TOPIC, self.on_camera, qos_profile_sensor_data)
            self.create_subscription(String, ULTRASONIC_TOPIC, self.on_ultrasonic, reliable)
            self.create_subscription(String, MOTOR_STATUS_TOPIC, self.on_motor_status, reliable)
            if params.use_odom:
                from nav_msgs.msg import Odometry
                self.create_subscription(Odometry, ODOM_TOPIC, self.on_odom, reliable)
            self.last_line = None
            self.last_log = 0.0
            self.create_timer(0.05, self.tick)  # bridge command watchdog is 0.25 s
            mode = (f'PUBLISHING {PREVIEW_TOPIC}' if self.cmd_pub
                    else 'LOG ONLY: no movement commands published')
            self.get_logger().info(f'FUSED AVOID | {mode} | turn_sign={params.turn_sign} | '
                                   f'classes={params.obstacle_classes}')
            if self.runtime.logger:
                self.get_logger().info(f'Logging to {self.runtime.logger.path}')

        def on_camera(self, msg):
            self.runtime.camera(msg.data, time.monotonic())
            self.tick()

        def on_ultrasonic(self, msg):
            self.runtime.ultrasonic(msg.data, time.monotonic())
            self.tick()

        def on_motor_status(self, msg):
            self.runtime.motor_status(msg.data, time.monotonic())
            self.tick()

        def on_odom(self, msg):
            q = msg.pose.pose.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            self.runtime.odom(yaw, time.monotonic())
            self.tick()

        def tick(self):
            now = time.monotonic()
            (v, w, state, reason), events = self.runtime.tick(now)
            if self.cmd_pub is not None:
                cmd = Twist()
                cmd.linear.x, cmd.angular.z = float(v), float(w)
                self.cmd_pub.publish(cmd)
            status = self.runtime.controller.status_dict(now)
            self.state_pub.publish(String(data=json.dumps(status, separators=(',', ':'))))
            for event in events:
                name = event['event']
                if name in QUIET_EVENTS:
                    continue
                text = f'{name} ' + json.dumps({k: v for k, v in event.items()
                                                 if k not in ('t', 'event')})
                if name in WARN_EVENTS:
                    self.get_logger().warning(text)
                else:
                    self.get_logger().info(text)
            if (state, reason) != self.last_line or now - self.last_log >= 1.0:
                f, l, r = status['front'], status['left'], status['right']
                cam = status['camera']
                self.get_logger().info(
                    f'{state} | {reason} | v={v:.3f} w={w:.3f} | '
                    f'F={f["status"]}:{f["cm"]} L={l["status"]}:{l["cm"]} '
                    f'R={r["status"]}:{r["cm"]} | cam boxes={cam["boxes"]} ahead={cam["ahead"]} '
                    f'near={cam["near"]} close={cam["close"]}')
                self.last_line, self.last_log = (state, reason), now

        def shutdown(self):
            if self.cmd_pub is not None:
                for _ in range(3):
                    try:
                        self.cmd_pub.publish(Twist())
                    except Exception:  # noqa: BLE001 - best effort during shutdown
                        break
            self.runtime.close()

    def request_stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    node = None
    code = 0
    try:
        node = FusedAvoidNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except ValueError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        code = 2
    finally:
        if node is not None:
            node.shutdown()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    own, ros_args = split_ros_args(argv)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--publish-preview', action='store_true',
                        help=f'Publish Twist on {PREVIEW_TOPIC} (never /cmd_vel).')
    parser.add_argument('--log-dir', help='Write a JSONL log of every input and decision here.')
    parser.add_argument('--self-test', action='store_true', help='Run logic tests without ROS.')
    parser.add_argument('--print-defaults', action='store_true',
                        help='Print the default parameters as JSON and exit.')
    parser.add_argument('--synthetic-log', metavar='DIR',
                        help='Write a scripted SIMULATED run log to DIR (for trying the '
                             'replay/summary tools without a robot) and exit.')
    args = parser.parse_args(own)
    if args.self_test:
        return run_tests()
    if args.print_defaults:
        print(json.dumps(FusedParams().to_dict(), indent=2))
        return 0
    if args.synthetic_log:
        print(synthetic_run(args.synthetic_log))
        return 0
    return run_node(args, ros_args)


# ----------------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------------

def build_test_cases(property_sequences=300):
    """unittest.TestCase classes shared by --self-test and tests/test_fused_avoid.py."""
    import random
    import unittest

    KEEP = object()

    class Rig:
        """Feeds the controller synchronized sonar + camera messages every dt."""

        def __init__(self, commands_motors=False, **overrides):
            self.p = FusedParams.from_mapping(overrides)
            self.c = FusedController(self.p, commands_motors=commands_motors)
            self.now = 100.0
            self.t_ms = 5000
            self.seq = 0
            self.front, self.left, self.right = 300.0, 300.0, 300.0
            self.boxes = []
            self.outs = []
            self.events = []

        def feed(self, front=KEEP, left=KEEP, right=KEEP, boxes=KEEP, dt=0.1,
                 camera=True, ultrasonic=True, dbg=None):
            if front is not KEEP:
                self.front = front
            if left is not KEEP:
                self.left = left
            if right is not KEEP:
                self.right = right
            if boxes is not KEEP:
                self.boxes = list(boxes)
            self.now += dt
            self.t_ms += int(round(dt * 1000))
            if ultrasonic:
                self.c.receive_ultrasonic(
                    sim_ultrasonic(self.t_ms, self.front, self.left, self.right), self.now)
            if camera:
                self.seq += 1
                self.c.receive_camera(sim_observation(self.seq, self.now - 0.001, self.boxes),
                                      self.now)
            if dbg is not None:
                self.c.receive_motor_status(dbg(self) if callable(dbg) else dbg, self.now)
            out = self.c.step(self.now)
            self.outs.append(out)
            self.events.extend(self.c.drain_events())
            return out

        def run(self, n, **kwargs):
            out = None
            for _ in range(n):
                out = self.feed(**kwargs)
            return out

        def start(self, n=8, **kwargs):
            out = self.run(n, **kwargs)
            assert self.c.state == 'CRUISE', (self.c.state, out)
            return out

        def names(self):
            return [e['event'] for e in self.events]

        def phys_left(self, out):
            """+1 if the output turns the robot physically left, -1 right, 0 none."""
            w = out[1] * self.p.turn_sign
            return (w > 0) - (w < 0)

    far_person = dict(x=0.4, width=0.06, bottom=0.6, height=0.2)
    near_person = dict(x=0.4, width=0.18, bottom=0.9, height=0.4)

    class Required(unittest.TestCase):
        """Numbered as in docs/prompts/fused_avoidance_prompt.md, Phase 2."""

        def test_01_no_data_stops(self):
            c = FusedController()
            self.assertEqual(c.step(1.0)[:2], (0.0, 0.0))
            c.receive_ultrasonic(sim_ultrasonic(100, 300, 300, 300), 1.1)
            self.assertEqual(c.step(1.1)[:2], (0.0, 0.0))
            self.assertEqual(c.state, 'STARTUP')

        def test_02_back_disabled_cruise_after_startup_and_selftest(self):
            rig = Rig()
            self.assertIn('BACK:400.0', sim_ultrasonic(1, 300, 300, 300))
            self.assertIn('VALID_BACK:0', sim_ultrasonic(1, 300, 300, 300))
            for _ in range(4):
                self.assertEqual(rig.feed()[:2], (0.0, 0.0))
            out = rig.feed()
            self.assertEqual(rig.c.state, 'CRUISE')
            self.assertGreater(out[0], 0.0)
            self.assertEqual(out[1], 0.0)
            self.assertIn('SONAR_SELFTEST_PASSED', rig.names())

        def test_03_no_motion_until_each_sensor_valid_once(self):
            for missing in SONARS:
                rig = Rig()
                values = {'front': 300.0, 'left': 300.0, 'right': 300.0}
                values[missing.lower()] = None
                for _ in range(30):
                    out = rig.feed(**values)
                    self.assertEqual(out[:2], (0.0, 0.0))
                self.assertEqual(rig.c.state, 'SONAR_SELFTEST')
                self.assertIn(missing, out[3])
                self.assertIn('SONAR_SELFTEST_PROMPT', rig.names())
                values[missing.lower()] = 30.0 if missing == 'FRONT' else 60.0
                rig.feed(**values)
                self.assertNotEqual(rig.c.state, 'SONAR_SELFTEST')

        def test_04a_unknown_front_clear_camera_slow_forward(self):
            rig = Rig()
            rig.start()
            out = rig.run(20, front=None, boxes=[])
            self.assertEqual(out[0], rig.p.unknown_front_speed)
            self.assertEqual(rig.c.state, 'CRUISE')
            self.assertEqual(out[3], 'CRUISE_UNKNOWN_FRONT')

        def test_04b_unknown_front_near_camera_no_forward(self):
            rig = Rig()
            rig.start()
            rig.feed(front=None)
            for _ in range(60):
                out = rig.feed(boxes=[sim_box(**near_person)])
                self.assertEqual(out[0], 0.0)

        def test_05_unknown_front_stale_camera_stops(self):
            for latch in (True, False):
                rig = Rig(latch_on_stale=latch)
                rig.start()
                rig.run(5, front=None)
                out = rig.run(6, camera=False)
                self.assertEqual(out[:2], (0.0, 0.0))
                self.assertIn('CAMERA_STALE', out[3])

        def test_06_ultrasonic_silent_stops(self):
            rig = Rig()
            rig.start()
            out = rig.run(6, ultrasonic=False)
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(rig.c.halt_reason, 'ULTRASONIC_STALE')
            rig = Rig(latch_on_stale=False)
            rig.start()
            out = rig.run(6, ultrasonic=False)
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(rig.c.state, 'STARTUP')
            rig.run(8)
            self.assertEqual(rig.c.state, 'CRUISE')

        def test_07_camera_stale_stops(self):
            rig = Rig()
            rig.start()
            out = rig.run(6, camera=False)
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(rig.c.halt_reason, 'CAMERA_STALE')
            self.assertEqual(rig.feed()[:2], (0.0, 0.0))  # latched
            rig = Rig(latch_on_stale=False)
            rig.start()
            out = rig.run(6, camera=False)
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(rig.c.state, 'STARTUP')
            rig.run(8)
            self.assertEqual(rig.c.state, 'CRUISE')

        def test_08_malformed_missing_or_session_change_latches(self):
            good = json.loads(sim_observation(1, 0.0, []))
            bad_camera = ['null', 'broken', '{}', '[]']
            for key in ('detections', 'image', 'sequence', 'session_id',
                        'capture_received_monotonic_ns'):
                broken = dict(good)
                del broken[key]
                bad_camera.append(broken)
            nan_box = sim_box()
            nan_box['xyxy_px'][0] = float('nan')
            bad_camera.append(dict(good, detections=[nan_box]))
            bad_camera.append(dict(good, inference_enabled=False))
            bad_camera.append(dict(good, detections=[dict(sim_box(), track_id='7')]))
            for raw in bad_camera:
                with self.subTest(raw=str(raw)[:60]):
                    rig = Rig()
                    rig.start()
                    if isinstance(raw, dict):
                        raw = dict(raw)
                        if 'sequence' in raw:
                            raw['sequence'] = rig.seq + 1
                        if 'capture_received_monotonic_ns' in raw:
                            raw['capture_received_monotonic_ns'] = int((rig.now + 0.099) * 1e9)
                        raw = json.dumps(raw)
                    rig.c.receive_camera(raw, rig.now + 0.1)
                    self.assertEqual(rig.c.step(rig.now + 0.1)[:2], (0.0, 0.0))
                    self.assertEqual(rig.c.halt_reason, 'INVALID_CAMERA_DATA')
                    self.assertEqual(rig.feed()[:2], (0.0, 0.0))
            for raw in ('T:1|FRONT:300.0|LEFT:300.0|RIGHT:300.0|BACK:400.0|VALID_FRONT:1|'
                        'VALID_LEFT:1|VALID_RIGHT:1', 'garbage', ''):
                rig = Rig()
                rig.start()
                rig.c.receive_ultrasonic(raw, rig.now + 0.05)
                self.assertEqual(rig.c.step(rig.now + 0.05)[:2], (0.0, 0.0))
                self.assertEqual(rig.c.halt_reason, 'INVALID_ULTRASONIC_DATA')
            rig = Rig()
            rig.start()
            rig.c.receive_camera(sim_observation(rig.seq + 1, rig.now + 0.05, [], session='new'),
                                 rig.now + 0.06)
            self.assertEqual(rig.c.step(rig.now + 0.06)[:2], (0.0, 0.0))
            self.assertEqual(rig.c.halt_reason, 'CAMERA_SESSION_CHANGED')

        def test_09_duplicate_and_out_of_order_frames_ignored(self):
            rig = Rig()
            rig.start()
            last = sim_observation(rig.seq, rig.now - 0.001, [])
            frames = rig.c.cam_frames
            rig.c.receive_camera(last, rig.now + 0.01)
            rig.c.receive_camera(sim_observation(rig.seq - 3, rig.now - 0.002, []), rig.now + 0.02)
            self.assertIsNone(rig.c.halt_reason)
            self.assertEqual(rig.c.cam_duplicates, 2)
            self.assertEqual(rig.c.cam_frames, frames)
            self.assertGreater(rig.feed()[0], 0.0)

        def test_10_front_stop_bypasses_slew(self):
            rig = Rig()
            rig.start()
            out = rig.run(10)
            self.assertEqual(out[0], rig.p.cruise_speed)
            out = rig.feed(front=45.0)
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(out[3], 'FRONT_STOP')
            self.assertEqual(rig.c.state, 'WAIT_BLOCKED')

        def test_11_slow_band_slows_and_picks_side(self):
            rig = Rig()
            rig.start()
            rig.run(10)
            out = rig.feed(front=80.0)
            self.assertEqual(rig.c.state, 'CAUTION')
            self.assertLessEqual(out[0], rig.p.avoid_speed)
            out = rig.run(3)
            self.assertEqual(rig.c.state, 'AVOID_ARC')
            self.assertIn(rig.c.side, SIDES)
            self.assertEqual(out[0], rig.p.avoid_speed)
            self.assertNotEqual(out[1], 0.0)

        def test_12_sticky_close(self):
            rig = Rig()
            rig.start()
            rig.run(10)
            rig.feed(front=60.0)
            for _ in range(10):
                out = rig.feed(front=None)
                self.assertEqual(rig.c.sonar_status('FRONT', rig.now), ('STICKY', 60.0))
                self.assertLessEqual(out[0], rig.p.avoid_speed)
                self.assertNotEqual(rig.c.state, 'CRUISE')
            rig = Rig()
            rig.start()
            rig.run(10)
            self.assertEqual(rig.feed(front=45.0)[:2], (0.0, 0.0))
            for _ in range(30):  # sticky for 2 s, then the front-block latch holds
                out = rig.feed(front=None)
                self.assertEqual(out[0], 0.0)

        def test_13a_far_person_caps_speed_then_near_triggers(self):
            rig = Rig()
            rig.start()
            rig.run(10)
            out = rig.run(10, boxes=[sim_box(**far_person)])
            self.assertEqual(rig.c.state, 'CRUISE')
            self.assertEqual(out[0], rig.p.avoid_speed)
            self.assertEqual(out[3], 'CRUISE_SLOW_CAMERA_OBSTACLE_AHEAD')
            rig.feed(boxes=[sim_box(**near_person)])
            self.assertEqual(rig.c.state, 'CAUTION')
            out = rig.run(3)
            self.assertEqual(rig.c.state, 'AVOID_ARC')
            self.assertEqual(rig.c.side, 'RIGHT')  # obstacle on image-left
            self.assertGreater(out[0], 0.0)
            self.assertEqual(rig.phys_left(out), -1)

        def test_13b_far_person_triggers_caution_when_enabled(self):
            rig = Rig(caution_on_cam_ahead=True)
            rig.start()
            rig.run(10)
            rig.feed(boxes=[sim_box(**far_person)])
            self.assertEqual(rig.c.state, 'CAUTION')
            out = rig.run(3)
            self.assertEqual(rig.c.state, 'AVOID_ARC')
            self.assertEqual(rig.phys_left(out), -1)

        def test_14_box_touching_bottom_edge_is_near(self):
            p = FusedParams()
            box = Box(0, 0.45, 0.9, 0.52, 1.0, 0.9, 0.007)
            view = camera_view([box], p)
            self.assertEqual(view.near, (box,))
            self.assertEqual(view.close, (box,))
            rig = Rig()
            rig.start()
            rig.run(10)
            out = rig.run(5, boxes=[sim_box(x=0.48, width=0.07, bottom=1.0, height=0.1)])
            self.assertEqual(out[0], 0.0)

        def test_15_camera_gap_left_but_left_sonar_close_never_turns_left(self):
            rig = Rig()
            rig.start()
            rig.run(10)
            turned_right = False
            for _ in range(40):
                out = rig.feed(front=80.0, left=20.0, boxes=[sim_box(x=0.62)])
                self.assertNotEqual(rig.phys_left(out), 1)
                turned_right = turned_right or rig.phys_left(out) == -1
            self.assertTrue(turned_right)
            self.assertEqual(rig.c.side, 'RIGHT')

        def test_16_diagonal_blind_spot_keeps_avoiding(self):
            rig = Rig()
            rig.start()
            rig.run(10)
            rig.run(4, boxes=[sim_box(**near_person)])
            self.assertEqual(rig.c.state, 'AVOID_ARC')
            edge = sim_box(x=0.17, width=0.12, bottom=0.85, height=0.4)
            for _ in range(40):
                out = rig.feed(front=300.0, boxes=[edge])
                self.assertEqual(rig.c.state, 'AVOID_ARC')
                self.assertNotEqual(out[1], 0.0)
            out = rig.run(6, boxes=[sim_box(x=0.06, width=0.1, bottom=0.85, height=0.4)])
            self.assertEqual(rig.c.state, 'PASS')

        def test_17_boxed_in(self):
            rig = Rig(commands_motors=True)
            rig.start()
            rig.run(5)
            rotated = False
            for _ in range(140):
                out = rig.feed(front=40.0, left=35.0, right=35.0)
                self.assertEqual(out[0], 0.0)
                rotated = rotated or out[1] != 0.0
            self.assertTrue(rotated)
            self.assertEqual(rig.c.state, 'WAIT_BLOCKED')
            self.assertGreaterEqual(rig.c.rotate_used, rig.p.rotate_budget_s)
            self.assertIn('ROTATE_BUDGET_EXHAUSTED', rig.names())
            for _ in range(30):
                self.assertEqual(rig.feed()[:2], (0.0, 0.0))
            rig = Rig(commands_motors=True)
            rig.start()
            rig.run(5)
            for _ in range(80):
                self.assertEqual(rig.feed(front=40.0, left=28.0, right=28.0)[:2], (0.0, 0.0))
            self.assertEqual(rig.c.state, 'WAIT_BLOCKED')

        def test_18_turn_sign_and_v9_parity(self):
            for sign in (-1, 1):
                rig = Rig(turn_sign=sign)
                rig.start()
                rig.run(10)
                out = rig.run(4, boxes=[sim_box(**near_person)])  # obstacle on image-left
                self.assertEqual(rig.c.side, 'RIGHT')
                self.assertEqual(out[1] > 0, sign == -1)  # turn_sign=-1 -> w>0 as v9
                self.assertEqual(rig.phys_left(out), -1)
                rig = Rig(turn_sign=sign)
                rig.start()
                rig.run(10)
                out = rig.run(4, front=80.0, right=20.0)
                self.assertEqual(rig.c.side, 'LEFT')
                self.assertEqual(out[1] > 0, sign == 1)

        def test_19_stall_replans_then_latches(self):
            rig = Rig(commands_motors=True)
            dbg = lambda r: sim_dbg(r.t_ms, pwm=(66, 66), enc=(10, 10))
            rig.start(dbg=dbg)
            out = None
            for _ in range(200):
                out = rig.feed(dbg=dbg)
                if rig.c.halt_reason:
                    break
            stalls = [e for e in rig.events if e['event'] == 'STALL']
            self.assertEqual(len(stalls), 3)
            self.assertEqual(rig.c.halt_reason, 'REPEATED_STALL')
            self.assertEqual(out[:2], (0.0, 0.0))
            replans = [o for o in rig.outs if o[3] == 'STALL_STOP_REPLAN']
            self.assertEqual(len(replans), 2)
            self.assertTrue(all(o[:2] == (0.0, 0.0) for o in replans))

        def test_20_veto_replans(self):
            rig = Rig(commands_motors=True)
            rig.start()
            rig.run(5)
            out = rig.feed(dbg=sim_dbg(rig.t_ms, pwm=(0, 0), doing='BLOCKED BY VETO',
                                       why='front too close'))
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(out[3], 'FIRMWARE_VETO_STOP_REPLAN')
            self.assertEqual(rig.c.state, 'WAIT_BLOCKED')
            self.assertIn('FIRMWARE_VETO', rig.names())

        def test_21_no_motor_status_still_works_and_warns_once(self):
            rig = Rig(commands_motors=True)
            rig.start()
            out = rig.run(80)
            self.assertEqual(out[0], rig.p.cruise_speed)
            self.assertEqual(rig.names().count('NO_MOTOR_STATUS'), 1)

        def _into_pass(self, rig, **feed):
            rig.start()
            rig.run(10)
            rig.run(4, boxes=[sim_box(**near_person)])
            self.assertEqual(rig.c.state, 'AVOID_ARC')
            self.assertEqual(rig.c.side, 'RIGHT')
            rig.run(6, boxes=[], **feed)
            self.assertEqual(rig.c.state, 'PASS')

        def test_22_pass_steers_away_from_close_side(self):
            rig = Rig()
            self._into_pass(rig)
            for _ in range(5):
                out = rig.feed(left=20.0)
                self.assertEqual(rig.c.state, 'PASS')
            self.assertEqual(rig.phys_left(out), -1)  # obstacle on the LEFT: steer right
            self.assertEqual(abs(out[1]), rig.p.max_w)
            self.assertGreater(out[0], 0.0)
            out = rig.run(3, left=35.0)
            self.assertEqual(rig.phys_left(out), -1)
            self.assertLess(abs(out[1]), rig.p.max_w)

        def test_23_pass_without_side_contact_ends_by_camera_and_time(self):
            rig = Rig()
            self._into_pass(rig)
            started = rig.c.pass_started
            while rig.c.state == 'PASS':
                rig.feed()
                self.assertLess(rig.now - started, rig.p.pass_time_s + 0.5)
            self.assertGreaterEqual(rig.now - started, rig.p.pass_time_s)
            ends = [e for e in rig.events if e['event'] == 'MANEUVER_END']
            self.assertEqual(ends[-1]['outcome'], 'PASSED')
            self.assertEqual(ends[-1]['path'], 'CAMERA_CLEAR_TIME_LIMIT')

        def test_24_no_heading_continues_on_new_heading(self):
            rig = Rig()
            self._into_pass(rig)
            rig.run(60)
            self.assertEqual(rig.c.state, 'CRUISE')
            self.assertIn('NO_HEADING_CONTINUE_NEW_HEADING', rig.names())
            self.assertGreater(rig.outs[-1][0], 0.0)
            self.assertEqual(rig.outs[-1][1], 0.0)

        def _heading_rig(self):
            rig = Rig(commands_motors=True, use_encoder_heading=True, counts_per_wheel_rev=36.0,
                      track_width_m=0.4)
            plant = Plant(rig.p)
            return rig, plant

        def test_25_encoder_heading_return_converges(self):
            rig, plant = self._heading_rig()
            drive(rig, plant, 12)
            self.assertEqual(rig.c.state, 'CRUISE')
            drive(rig, plant, 8, front=80.0, right=40.0)  # arc LEFT, obstacle on the right
            self.assertEqual(rig.c.side, 'LEFT')
            self.assertGreater(plant.theta, 0.15)
            drive(rig, plant, 10, front=300.0, right=40.0)
            self.assertEqual(rig.c.state, 'PASS')
            drive(rig, plant, 5, right=300.0)
            self.assertEqual(rig.c.state, 'RETURN_HEADING')
            for _ in range(80):
                drive(rig, plant, 1)
                if rig.c.state == 'CRUISE':
                    break
            self.assertEqual(rig.c.state, 'CRUISE')
            self.assertIn('RETURNED_TO_HEADING', rig.names())
            self.assertLess(abs(plant.theta), 0.2)

        def test_25b_encoder_heading_stale_or_jump_falls_back(self):
            for fault in ('stale', 'jump'):
                rig, plant = self._heading_rig()
                drive(rig, plant, 12)
                drive(rig, plant, 8, front=80.0, right=40.0)
                drive(rig, plant, 10, front=300.0, right=40.0)
                drive(rig, plant, 5, right=300.0)
                self.assertEqual(rig.c.state, 'RETURN_HEADING')
                if fault == 'stale':
                    for _ in range(8):
                        out = rig.feed()  # no DBG for 0.8 s
                else:
                    plant.enc[0] += 500
                    out = drive(rig, plant, 1)
                self.assertEqual(rig.c.state, 'CRUISE')
                self.assertIn('HEADING_LOST_CONTINUE_NEW_HEADING', rig.names())
                self.assertIsNone(rig.c.halt_reason)
                self.assertGreater(out[0], 0.0)

        def test_26_threshold_hover_does_not_chatter(self):
            rig = Rig()
            rig.start()
            rig.run(10)
            sides = []
            for i in range(80):
                rig.feed(front=95.0 if i % 2 else 105.0)
                if rig.c.side:
                    sides.append(rig.c.side)
            transitions = [e for e in rig.events if e['event'] == 'STATE'
                           and {e['frm'], e['to']} == {'CRUISE', 'CAUTION'}]
            self.assertEqual(len(transitions), 1)
            self.assertNotEqual(rig.c.state, 'CRUISE')
            self.assertEqual(len(set(sides)), 1)

        def test_27_long_clear_run_keeps_cruising(self):
            rig = Rig()
            rig.start()
            out = rig.run(1000)
            self.assertEqual(out[:3], (rig.p.cruise_speed, 0.0, 'CRUISE'))

    class Extra(unittest.TestCase):
        def test_ultrasonic_parser(self):
            good = sim_ultrasonic(1234, 50, None, 300)
            parsed = parse_ultrasonic(good)
            self.assertEqual(parsed['t'], 1234)
            self.assertEqual(parsed['FRONT'], (True, 50.0))
            self.assertEqual(parsed['LEFT'], (False, 400.0))
            bad = [good.replace('|VALID_BACK:0', ''), good + '|EXTRA:1',
                   good + '|FRONT:20.0', good.replace('VALID_FRONT:1', 'VALID_FRONT:2'),
                   good.replace('FRONT:50.0', 'FRONT:nan'), good.replace('FRONT:50.0', 'FRONT:inf'),
                   good.replace('FRONT:50.0', 'FRONT:450.0'), good.replace('FRONT:50.0', 'FRONT:1.0'),
                   good.replace('LEFT:400.0', 'LEFT:80.0'), good.replace('T:1234', 'T:-5'),
                   good.replace('T:1234', 'T:12.5'), good.replace('T:1234', f'T:{U32}'),
                   good.replace('FRONT:50.0', 'FRONT:abc'), 'T', '', 'x' * 600]
            for text in bad:
                with self.subTest(text=text[:50]), self.assertRaises(ValueError):
                    parse_ultrasonic(text)

        def test_ultrasonic_small_backsteps_never_halt(self):
            c = FusedController()
            t, now = 10000, 1.0
            for _ in range(50):
                for delta in (100, -60, 120, -120, 180, -180, 100):
                    t += delta
                    now += 0.05
                    c.receive_ultrasonic(sim_ultrasonic(t, 300, 300, 300), now)
            self.assertIsNone(c.halt_reason)
            c.receive_ultrasonic(sim_ultrasonic(t - 1500, 300, 300, 300), now + 0.05)
            self.assertEqual(c.halt_reason, 'ULTRASONIC_MCU_RESET')

        def test_ultrasonic_t_wrap_is_accepted(self):
            c = FusedController()
            c.receive_ultrasonic(sim_ultrasonic(U32 - 100, 300, 300, 300), 1.0)
            c.receive_ultrasonic(sim_ultrasonic(50, 300, 300, 300), 1.1)
            c.receive_ultrasonic(sim_ultrasonic(150, 300, 300, 300), 1.2)
            self.assertIsNone(c.halt_reason)
            self.assertEqual(c.us_samples, 3)

        def test_motor_status_parse_and_profile_warning(self):
            m = parse_motor_status(sim_dbg(500, pwm=(-61, 64), enc=(-3, 12), why='spin: side too close'))
            self.assertEqual((m['pwm'], m['enc'], m['why']), ((-61, 64), (-3, 12),
                                                                'spin: side too close'))
            self.assertTrue(m['lidar_only'])
            rig = Rig()
            rig.start()
            for _ in range(3):
                rig.feed(dbg=lambda r: sim_dbg(r.t_ms))
            self.assertEqual(rig.names().count('FIRMWARE_SONAR_VETO_OFF'), 1)

        def test_malformed_motor_status_counted_not_halted(self):
            bad = 'DBG|T:5|MODE:MANUAL'
            rig = Rig()
            rig.start()
            rig.feed(dbg=bad)
            self.assertIsNone(rig.c.halt_reason)
            self.assertEqual(rig.c.mot_malformed_total, 1)
            self.assertIn('MOTOR_STATUS_MALFORMED', rig.names())
            self.assertGreater(rig.feed()[0], 0.0)
            rig.feed(dbg=bad)
            self.assertIsNone(rig.c.halt_reason)
            rig.feed(dbg=bad)
            self.assertEqual(rig.c.halt_reason, 'REPEATED_INVALID_MOTOR_STATUS')
            self.assertEqual(rig.feed()[:2], (0.0, 0.0))
            rig = Rig()
            rig.start()
            for _ in range(3):
                rig.feed(dbg=bad)
                rig.run(60)  # 6 s apart: never 3 within 10 s
            self.assertIsNone(rig.c.halt_reason)
            rig = Rig(require_motor_status=True)
            rig.start(dbg=lambda r: sim_dbg(r.t_ms))
            rig.feed(dbg=bad)
            self.assertEqual(rig.c.halt_reason, 'INVALID_MOTOR_STATUS')

        def test_unexpected_firmware_mode_and_mcu_reset_halt(self):
            for line, reason in ((sim_dbg(9000, mode='AUTO'), 'UNEXPECTED_FIRMWARE_MODE'),
                                 (sim_dbg(9000, mode='RAW_PWM'), 'UNEXPECTED_FIRMWARE_MODE')):
                rig = Rig()
                rig.start()
                rig.feed(dbg=line)
                self.assertEqual(rig.c.halt_reason, reason)
            rig = Rig()
            rig.start()
            rig.feed(dbg=sim_dbg(90000))
            rig.feed(dbg=sim_dbg(100))
            self.assertEqual(rig.c.halt_reason, 'MOTOR_STATUS_MCU_RESET')

        def test_require_motor_status_gates_motion(self):
            rig = Rig(require_motor_status=True)
            out = rig.run(10)
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertIn('MOTOR_STATUS', out[3])
            rig.start(dbg=lambda r: sim_dbg(r.t_ms))
            out = rig.run(7)
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(rig.c.halt_reason, 'MOTOR_STATUS_STALE')

        def test_slew_and_caps(self):
            rig = Rig()
            rig.start()
            moving = [o[0] for o in rig.outs if o[0] > 0]
            self.assertEqual(moving[0], rig.p.min_moving_speed)
            for _ in range(10):
                before = rig.c.v_out
                after = rig.feed()[0]
                self.assertLessEqual(after - before, rig.p.v_accel * 0.1 + 1e-12)
            self.assertEqual(rig.c.v_out, rig.p.cruise_speed)
            self.assertLessEqual(rig.feed(front=None)[0], rig.p.unknown_front_speed)

        def test_front_block_latch_needs_rotation_or_reading(self):
            rig = Rig(commands_motors=True)
            rig.start()
            rig.run(10)
            rig.feed(front=45.0)
            moved_forward_at = None
            rotation = 0.0
            for _ in range(80):
                out = rig.feed(front=None)
                if out[0] > 0 and moved_forward_at is None:
                    moved_forward_at = rotation
                if out[1] != 0.0 and out[0] == 0.0:
                    rotation += 0.1
            self.assertIsNotNone(moved_forward_at)
            self.assertGreaterEqual(moved_forward_at, rig.p.unblock_rotate_s)
            rig = Rig()
            rig.start()
            rig.run(10)
            rig.feed(front=45.0)
            for _ in range(10):
                rig.feed(front=None)
            out = rig.run(10, front=200.0)
            self.assertGreater(out[0], 0.0)

        def test_stall_latch_released_only_by_rotation(self):
            rig = Rig(commands_motors=True)
            rig.start()
            rig.run(5)
            enc = [0, 0]

            def dbg(r):
                return sim_dbg(r.t_ms, pwm=(66, 66), enc=tuple(enc))
            for _ in range(15):
                out = rig.feed(dbg=dbg)
                if out[3] == 'STALL_STOP_REPLAN':
                    break
            self.assertEqual(out[3], 'STALL_STOP_REPLAN')
            rotation, first_forward = 0.0, None

            def moving_dbg(r):
                enc[0] += 4
                enc[1] -= 4
                return sim_dbg(r.t_ms, pwm=(-64, 64), enc=tuple(enc))
            for _ in range(60):
                out = rig.feed(front=300.0, dbg=moving_dbg)  # FRONT clear all the time
                if out[0] > 0 and first_forward is None:
                    first_forward = rotation
                if out[0] == 0.0 and out[1] != 0.0:
                    rotation += 0.1
            self.assertIsNotNone(first_forward)
            self.assertGreaterEqual(first_forward, rig.p.unblock_rotate_s)
            released = [e for e in rig.events if e['event'] == 'FRONT_BLOCK_RELEASED']
            self.assertEqual(released[-1]['by'], 'ROTATION')

        def test_log_only_has_no_stall_detection_or_budget(self):
            rig = Rig(commands_motors=False)
            dbg = lambda r: sim_dbg(r.t_ms, pwm=(66, 66), enc=(10, 10))
            rig.start(dbg=dbg)
            rig.run(50, dbg=dbg)
            self.assertEqual(rig.c.stall_total, 0)
            for _ in range(150):
                out = rig.feed(front=40.0, left=35.0, right=35.0, dbg=dbg)
            self.assertEqual(rig.c.state, 'ROTATE_IN_PLACE')
            self.assertNotEqual(out[1], 0.0)

        def test_track_id_continuity(self):
            a = Box(0, 0.30, 0.4, 0.40, 0.9, 0.9, 0.05, track_id=7)
            far = Box(0, 0.70, 0.4, 0.80, 0.9, 0.9, 0.05, track_id=7)
            other = Box(0, 0.31, 0.4, 0.41, 0.9, 0.9, 0.05, track_id=8)
            untracked = Box(0, 0.31, 0.4, 0.41, 0.9, 0.9, 0.05)
            self.assertTrue(same_obstacle(a, far))
            self.assertFalse(same_obstacle(a, other))
            self.assertTrue(same_obstacle(a, untracked))
            self.assertFalse(same_obstacle(a, Box(56, 0.70, 0.4, 0.80, 0.9, 0.9, 0.05, track_id=7)))

        def test_target_reappearing_in_pass_keeps_side(self):
            rig = Rig()
            target = dict(near_person, track_id=11)
            rig.start()
            rig.run(10)
            rig.run(4, boxes=[sim_box(**target)])
            self.assertEqual(rig.c.side, 'RIGHT')
            rig.run(6, boxes=[])
            self.assertEqual(rig.c.state, 'PASS')
            rig.feed(boxes=[sim_box(**dict(target, x=0.62))])  # same track, now image-right
            self.assertEqual(rig.c.state, 'AVOID_ARC')
            self.assertEqual(rig.c.side, 'RIGHT')
            self.assertIn('TARGET_REAPPEARED_SAME_SIDE', rig.names())

        def test_parameter_validation(self):
            FusedParams.from_mapping({})
            bad = [{'stop_cm': 120.0}, {'nonsense': 1}, {'stop_cm': 'x'}, {'turn_sign': 0},
                   {'turn_sign': True}, {'max_w': 2.0}, {'cruise_speed': 0.5},
                   {'min_moving_speed': 0.03}, {'use_tof': True},
                   {'use_encoder_heading': True},
                   {'use_encoder_heading': True, 'use_odom': True, 'counts_per_wheel_rev': 36.0,
                    'track_width_m': 0.4},
                   {'obstacle_classes': []}, {'obstacle_classes': [0, 'x']},
                   {'stall_s': float('nan')}, {'side_min_cm': 40.0}, {'latch_on_stale': 1}]
            for values in bad:
                with self.subTest(values=values), self.assertRaises(ValueError):
                    FusedParams.from_mapping(values)
            p = FusedParams.from_mapping({'stop_cm': 55, 'obstacle_classes': (0, 56)})
            self.assertEqual((p.stop_cm, p.obstacle_classes), (55.0, [0, 56]))

        def test_ground_distance_geometry(self):
            p = FusedParams.from_mapping({'use_ground_distance': True, 'cam_height_m': 0.15,
                                          'cam_tilt_down_deg': 10.0, 'cam_vfov_deg': 60.0})
            self.assertAlmostEqual(ground_distance_cm(0.5, p), 15.0 / math.tan(math.radians(10)))
            self.assertAlmostEqual(ground_distance_cm(1.0, p), 15.0 / math.tan(math.radians(40)))
            self.assertIsNone(ground_distance_cm(0.2, p))  # above the horizon
            near, far = ground_distance_cm(0.9, p), ground_distance_cm(0.6, p)
            self.assertLess(near, far)
            for changes in ({'use_ground_distance': False}, {'cam_height_m': 0.0},
                            {'cam_vfov_deg': 0.0}, {'cam_tilt_down_deg': 0.0},
                            {'cam_tilt_down_deg': -5.0}):
                q = FusedParams.from_mapping(dict(p.to_dict(), **changes))
                self.assertIsNone(ground_distance_cm(0.9, q))

        def test_ground_distance_only_slows_or_stops_earlier(self):
            settings = {'use_ground_distance': True, 'cam_height_m': 0.15,
                        'cam_tilt_down_deg': 10.0, 'cam_vfov_deg': 60.0}
            far_box = dict(x=0.5, width=0.06, bottom=0.55, height=0.2)  # about 70 cm
            rig = Rig(**settings)
            rig.start()
            rig.run(10)
            rig.feed(boxes=[sim_box(**far_box)])
            self.assertLess(rig.c.cam_view.ground_cm, rig.p.slow_cm)
            self.assertEqual(rig.c.state, 'CAUTION')  # sonar alone says 300 cm
            plain = Rig()
            plain.start()
            plain.run(10)
            plain.feed(boxes=[sim_box(**far_box)])
            self.assertEqual(plain.c.state, 'CRUISE')
            rig = Rig(**settings)
            rig.start()
            rig.run(10)
            out = rig.run(10, front=None, boxes=[sim_box(x=0.5, width=0.06, bottom=0.45,
                                                         height=0.2)])
            self.assertLessEqual(out[0], rig.p.unknown_front_speed)  # never declares clear
            self.assertEqual(rig.c.sonar_status('FRONT', rig.now)[0], 'UNKNOWN')
            rig = Rig(use_ground_distance=True)
            rig.start()
            self.assertIn('GROUND_DISTANCE_DISABLED', rig.names())

        def test_widest_gap_matches_preview(self):
            boxes = [Box(0, 0.30, 0.5, 0.40, 0.9, 0.9, 0.05)]
            self.assertEqual(widest_gap(boxes, 0.0, 0.5, 0.06), (0.0, 0.24))
            self.assertEqual(widest_gap([], 0.5, 1.0, 0.06), (0.5, 1.0))

        def test_split_ros_args(self):
            own, ros = split_ros_args(['--log-dir', 'x', '--ros-args', '-p', 'a:=1', '--',
                                       '--publish-preview'])
            self.assertEqual(own, ['--log-dir', 'x', '--publish-preview'])
            self.assertEqual(ros, ['--ros-args', '-p', 'a:=1', '--'])

    class Property(unittest.TestCase):
        sequences = property_sequences

        def test_random_invariants(self):
            rng = random.Random(1234)
            steps = 0
            for _ in range(self.sequences):
                steps += run_random_sequence(self, rng)
            self.assertGreater(steps, self.sequences * 30)

    return [Required, Extra, Property]


class Plant:
    """Tiny differential-drive model producing DBG encoder counts from the
    commanded Twist (TEST/SIMULATION ONLY: the node never derives heading
    from commands; real heading comes from real encoders). `gain` maps
    nominal command units to simulated m/s and rad/s."""

    def __init__(self, params, gain=4.0, track_width_m=0.4, counts_per_rev=36.0):
        self.p = params
        self.gain = gain
        self.track = params.track_width_m or track_width_m
        self.counts = params.counts_per_wheel_rev or counts_per_rev
        self.theta = 0.0
        self.enc = [0.0, 0.0]
        self.frozen = False

    def advance(self, v, angular_z, dt):
        omega = angular_z * self.p.turn_sign * self.gain   # physical left-positive
        speed = v * self.gain
        half = self.track / 2.0
        per_count = math.pi * self.p.wheel_diameter_m / self.counts
        if not self.frozen:
            self.enc[0] += (speed - omega * half) * dt / per_count
            self.enc[1] += (speed + omega * half) * dt / per_count
            self.theta += omega * dt

    def dbg(self, t_ms, moving):
        pwm = (65, 65) if moving else (0, 0)
        return sim_dbg(t_ms, pwm=pwm, enc=(int(round(self.enc[0])), int(round(self.enc[1]))))


def drive(rig, plant, n, **feed):
    """Advance a test Rig n steps with a Plant closing the encoder loop."""
    out = None
    for _ in range(n):
        last = rig.c.command
        moving = last[0] != 0.0 or last[1] != 0.0
        out = rig.feed(dbg=plant.dbg(rig.t_ms + 100, moving), **feed)
        plant.advance(out[0], out[1], 0.1)
    return out


def synthetic_run(log_dir, dt=0.1):
    """Write a scripted, SIMULATED run through the real FusedRuntime logger.

    Cruise, a camera obstacle (arc and pass), a sonar obstacle, a wheel stall
    and a hard front stop. It exercises the replay and summary tools without
    a robot; it is not robot data. Returns the log path."""
    params = FusedParams()
    runtime = FusedRuntime(params, commands_motors=True, log_dir=log_dir,
                           argv=['fused_avoid.py', '--synthetic-log', str(log_dir)])
    plant = Plant(params)
    now, t_ms, seq, step = 1000.0, 20000, 0, 0
    person = [sim_box(x=0.4, width=0.18, bottom=0.9, height=0.4, track_id=3)]
    script = [(10, 300.0, 300.0, 300.0, [], False), (30, 300.0, 300.0, 300.0, [], False),
              (6, 300.0, 300.0, 300.0, person, False), (80, 300.0, 300.0, 300.0, [], False),
              (10, 80.0, 300.0, 40.0, [], False), (10, 300.0, 300.0, 40.0, [], False),
              (60, 300.0, 300.0, 300.0, [], False), (20, 300.0, 300.0, 300.0, [], True),
              (60, 300.0, 300.0, 300.0, [], False), (20, 45.0, 300.0, 300.0, [], False),
              (60, 300.0, 300.0, 300.0, [], False)]
    for count, front, left, right, boxes, frozen in script:
        plant.frozen = frozen
        for _ in range(count):
            now += dt
            t_ms += int(round(dt * 1000))
            step += 1
            runtime.ultrasonic(sim_ultrasonic(t_ms, front, left, right), now)
            seq += 1
            runtime.camera(sim_observation(seq, now - 0.002, boxes, session='synthetic'), now)
            if step % 2 == 0:
                v, w = runtime.controller.command[:2]
                runtime.motor_status(plant.dbg(t_ms, v != 0.0 or w != 0.0), now)
            v, w = runtime.tick(now)[0][:2]
            plant.advance(v, w, dt)
    path = runtime.logger.path
    runtime.close()
    return path


def run_random_sequence(test, rng):
    """One randomized input sequence; asserts the safety invariants after every
    step against an independent model of the inputs. Returns the step count."""
    overrides = {'turn_sign': rng.choice((-1, 1)),
                 'latch_on_stale': rng.random() < 0.3,
                 'caution_on_cam_ahead': rng.random() < 0.3}
    if rng.random() < 0.3:
        overrides.update(use_encoder_heading=True, counts_per_wheel_rev=36.0, track_width_m=0.4,
                         enc_swap=rng.random() < 0.5)
    p = FusedParams.from_mapping(overrides)
    c = FusedController(p, commands_motors=rng.random() < 0.5)
    now, t_ms, seq, enc = 50.0, 1000, 0, [0, 0]
    last_us = last_cam = None
    model = {name: {'valid': False, 'cm': None, 'close': None, 'close_t': None} for name in SONARS}
    regime = rng.choice(('open', 'cluttered', 'tight', 'nohit'))

    def reading():
        r = rng.random()
        if regime == 'nohit' and r < 0.7:
            return None
        if regime == 'tight':
            return None if r < 0.2 else rng.uniform(2.0, 80.0)
        if regime == 'cluttered':
            return None if r < 0.3 else rng.uniform(2.0, 400.0)
        return None if r < 0.2 else rng.uniform(100.0, 400.0)

    def status(name, at):
        m = model[name]
        if m['valid']:
            return 'VALID', m['cm']
        if m['close'] is not None and at - m['close_t'] <= p.sticky_close_s:
            return 'STICKY', m['close']
        return 'UNKNOWN', None

    count = rng.randint(30, 90)
    for _ in range(count):
        gap = rng.random()
        now += rng.uniform(0.6, 1.0) if gap < 0.03 else rng.uniform(0.02, 0.15)
        if rng.random() < 0.85:
            backstep = rng.random() < 0.1
            t_ms = (t_ms - rng.randint(20, 180)) if backstep else t_ms + rng.randint(40, 140)
            values = {name: reading() for name in SONARS}
            c.receive_ultrasonic(sim_ultrasonic(t_ms, values['FRONT'], values['LEFT'],
                                                values['RIGHT']), now)
            if c.halt_reason is None or c.halt_reason.endswith('STALE'):
                last_us = now
            for name, value in values.items():
                m = model[name]
                m['valid'] = value is not None
                if value is not None:
                    m['cm'] = float(f'{value:.1f}')
                    if m['cm'] < p.slow_cm:
                        m['close'], m['close_t'] = m['cm'], now
                    elif m['cm'] > p.clear_cm:
                        m['close'] = m['close_t'] = None
        if rng.random() < 0.75:
            if rng.random() < 0.1 and seq > 0:
                c.receive_camera(sim_observation(seq, now - 0.001, []), now)  # duplicate
            else:
                seq += 1
                boxes = []
                for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):
                    boxes.append(sim_box(x=rng.uniform(0.05, 0.95), width=rng.uniform(0.03, 0.4),
                                         bottom=rng.uniform(0.3, 1.0), height=rng.uniform(0.05, 0.3),
                                         class_id=rng.choice((0, 56, 60, 2)),
                                         confidence=rng.uniform(0.2, 1.0),
                                         track_id=rng.choice((None, 1, 2))))
                c.receive_camera(sim_observation(seq, now - 0.001, boxes), now)
                last_cam = now
        if rng.random() < 0.5:
            enc = [enc[0] + rng.choice((0, 0, 1, 5, -3)), enc[1] + rng.choice((0, 0, 1, 5, 8))]
            c.receive_motor_status(sim_dbg(t_ms, pwm=(rng.choice((0, 64)), rng.choice((0, 64))),
                                           enc=enc), now)
        v, w, state, reason = c.step(now)
        c.drain_events()
        ctx = f'state={state} reason={reason} v={v} w={w} overrides={overrides}'
        test.assertTrue(math.isfinite(v) and math.isfinite(w), ctx)
        test.assertGreaterEqual(v, 0.0, ctx)
        test.assertTrue(v == 0.0 or v >= p.min_moving_speed, ctx)
        test.assertLessEqual(v, p.max_v, ctx)
        test.assertLessEqual(abs(w), p.max_w, ctx)
        stale = (last_us is None or last_cam is None or not 0 <= now - last_us < p.us_timeout_s
                 or not 0 <= now - last_cam < p.camera_timeout_s)
        if stale:
            test.assertEqual((v, w), (0.0, 0.0), ctx)
        front = status('FRONT', now)
        if front[0] in ('VALID', 'STICKY') and front[1] < p.stop_cm:
            test.assertEqual(v, 0.0, ctx)
        if front[0] == 'UNKNOWN':
            test.assertLessEqual(v, p.unknown_front_speed, ctx)
        physical = w * p.turn_sign
        if physical != 0.0:
            side = 'LEFT' if physical > 0 else 'RIGHT'
            kind, cm = status(side, now)
            test.assertFalse(kind in ('VALID', 'STICKY') and cm < p.side_min_cm,
                             f'turned toward {side} at {cm} cm; {ctx}')
    return count


def run_tests():
    import unittest
    suite = unittest.TestSuite()
    for case in build_test_cases():
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
