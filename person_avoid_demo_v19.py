#!/usr/bin/env python3
"""Camera-only supervised person avoidance demonstration, V19.

Default prints decisions only. --publish-preview sends identical decisions as
Twist on /camera_person_avoid/preview_cmd to the existing camera motor bridge.
No ultrasonic, LiDAR, odometry or direct serial access is used.

Fresh camera -> drive straight -> stop for a person -> confirm -> stationary
turn (at most 6 seconds of commanded rotation) -> stopped visual recheck -> KEEP DRIVING on the new
heading. A new person detection in the center path starts another stop/turn
cycle. There is no elapsed-time stop for straight driving. The operator ends
the demonstration with motor power off / Ctrl+C; do not leave it unattended.

The recheck requires the encountered person to remain visible outside the padded
center corridor, on the opposite side from the turn, for 0.5 seconds of positively observed side-clear frames
(at least seven frames total). Brief detector dropouts pause the clearance check without discarding valid side observations; sustained loss stops and requires reconfirmation. After departure begins, losing
that detection does not stop straight driving; fresh camera data is still
required and any detected person in the center corridor triggers a new stop.
Camera faults still latch a stop until restart. A completed turn-time budget
waits stopped for verified visual clearance rather than requiring a restart. Blocked gaps
are stationary wait states that can recover if fresh frames show a valid gap.
A one-millisecond timestamp tolerance avoids false camera-fault latches from floating-point nanosecond rounding; stale frames still stop. A clearance check accepts fresh 0.25-second-spaced frames instead of requiring intervals under 0.16 seconds. A person reappearing in the center within three seconds of departure stops the robot and retains the previous encounter turn budget, preventing limitless restart-turn cycles.
Brief YOLO detection dropouts stop motion; prolonged loss waits for a new,
positive centered detection rather than latching. A single unstable tracking
frame temporarily holds the motors at zero; persistent mismatches require a
fresh stop/confirmation, without resetting the encounter turn budget.
Confirmation timeouts also wait stopped for new detection, not a program reset.
It never treats missing detections as evidence of clearance.
The final clearance check uses 0.5 seconds of observed side-clear frames, not time spent on frames with zero detections. It also requires at least two consecutive clean observations after any dropout, and discards old evidence after three seconds. Log-only mode has no turn timer: the physical robot is not moving in that mode.
In motor mode, only time actually spent commanding a turn uses the 6-second
turn budget; pauses for reacquisition are excluded. The budget is not reset
by tracking flicker. Once exhausted, rotation stops; the robot can only
resume if the tracked person is positively confirmed on the expected side,
using the same dropout-tolerant positive-evidence rule as the normal exit check.

This is an uncalibrated supervised demo, NOT measured clearance or a complete
route planner. Missing detections do not prove free space. It can miss people,
walls, stairs and other obstacles, including beside the wheels. Use only the
cleared demonstration area with a separate operator at the motor cutoff. It
continues on its NEW heading; it does not return to its original route.

One confidence threshold (0.35), no box-area veto. Physical clearance is checked
by the operator. Steering signs are specific to this user's tested robot.
A bridge watchdog is required; a broken serial link needs an MCU watchdog too.
Tracking recovery cannot verify actual physical clearance; an operator must
check the path and have immediate access to the motor cutoff.
Uses ugv.camera.observation.v1 and the SAME Jetson monotonic clock.
After a sustained detection loss DURING A POSITIVE SIDE CLEARANCE CHECK,
the robot now preserves the last confirmed outside position and turn side for
up to three seconds. If a geometrically matching person is visibly REACQUIRED
on that expected outside side, it can repeat the full positive clearance
confirmation and depart; it never moves on an empty detection frame, never
counts old clearance evidence, and never assumes disappeared means cleared.
Unmatched side boxes, center reentry, camera faults, or prolonged absence do
not authorize departure. Manual supervised recovery remains available when
no reliable positive clearance evidence can be obtained.
An optional manual operator confirmation service allows a supervised recovery
from waiting states. It does not infer clearance from missing detections: the
operator must first check the complete floor area is safe. After confirmation,
10 NEW fresh empty person-detection frames over at least 1 second are required;
any visible person cancels the request. The service cannot override a camera
fault, person detection, or an ordinary motion state.
Two-person mode is entered only after eight geometrically continuous pairs
observed over at least 0.55 seconds; this avoids accidental latching when a
single person's YOLO box momentarily splits into two or three detections. Once
confirmed, one direction remains locked. A single still-visible person can
permit at most 0.65 seconds of continued rotation on the previously selected,
visibly open side during an intermittent second-box dropout; no forward motion
is ever authorized from a lost person. Continuous absence, a closed turn side,
or the six-second rotation budget stops turning. During a stopped two-person
clearance check, short non-central box dropouts pause rather than discard
previously observed positive two-person evidence, exactly as in one-person
mode. When an earlier confirmed two-person turn sees the missing second
box reappear for two consecutive fresh frames, it resumes the SAME direction
without another eight-frame initial dwell. Reopened side gaps similarly
require three fresh paired frames, preventing indefinite re-confirmation.
The operator still must supervise the cleared demo environment.
Run --self-test for simulated checks without ROS.
V18 changes: when the originally centered person moves entirely outside the
image corridor *before* the robot turns, check continuous positive side
observations for at least one second and 12 frames before proceeding. An
empty, central, unstable, or different person cancels that check. In two-person
mode, an initially chosen turning direction can be changed once before any
rotation, only if the opposite visual gap is clearly open over three fresh
paired frames. This is NOT a guarantee of physical clearance. The robot still
stops if it loses an unresolved encountered person or both turn sides look
blocked.
V19 fixes: recover from a blocked-gap wait when the continuously tracked
person visibly clears the corridor; retain an already executed turn when
entering two-person mode from a paused state; require every tracked box to be
accounted for during side reacquisition; reset interrupted gap-replan evidence.
"""

import argparse
import json
import math
import time
from dataclasses import dataclass


FORWARD = 0.02
TURN = 0.15
FRAME_TIMEOUT = 0.5
FRAME_CLOCK_TOLERANCE = 0.001  # allow <=1 ms of float/clock rounding, not stale frames
MAX_TURN_SECONDS = 6.0  # accumulated commanded turning, motor mode only
SIDE_REACQUIRE_WINDOW = 3.0  # only recent, previously verified side target may requalify
OPERATOR_REARM_MIN_FRAMES = 10
OPERATOR_REARM_MIN_SECONDS = 1.0
OPERATOR_REARM_MAX_FRAME_INTERVAL = 0.40
CLEAR_DWELL = 0.5
CLEAR_EVIDENCE_WINDOW = 3.0  # do not carry old clearance evidence indefinitely
EXIT_REENTRY_GUARD = 3.0  # preserve turn budget on rapid reentry after a completed maneuver
CLEAR_MAX_VALID_FRAME_GAP = 0.35  # tolerate fresh 3-4 Hz detections; never count >0.35s gaps
CLEAR_MIN_VALID_FRAMES = 7
CLEAR_AFTER_DROPOUT_FRAMES = 2
TRACK_CHANGE_CONFIRM_FRAMES = 3  # consecutive fresh frames before replanning an unstable match
DETECTION_GRACE = 0.7  # stop immediately, permit short detection dropout
GAP_RECOVERY_FRAMES = 3  # fresh detections needed to replan a blocked gap
CONFIRM_TIMEOUT = 2.0
STOP_DWELL = 0.5
PATH_LEFT, PATH_RIGHT = 0.30, 0.70
PADDING = 0.06
MIN_GAP = 0.22
CAUTION_CONFIDENCE = 0.35
MULTI_TRIGGER_FRAMES = 8  # do not latch multi from 3 intermittent false positive boxes
MULTI_TRIGGER_DWELL = 0.55  # continuous evidence across this much camera time
MULTI_MAX_CANDIDATE_GAP = 0.35
MULTI_REACQUIRE_FRAMES = 2
MULTI_PARTIAL_TURN_GRACE = 0.65  # short YOLO dropout, NEVER blind forward
MULTI_ENTRY_SEPARATION = 0.18  # conservative: 2 clear horizontally separate people
MULTI_TRACK_SEPARATION = 0.09  # separation becomes smaller as both approach one edge
MULTI_BOX_GAP = 0.015
# If a centered person visibly steps fully out of the path *before turning*,
# require a longer uninterrupted positive visual check than a post-turn exit.
# This is only image-corridor confirmation, not a distance or obstacle map.
STATIONARY_CLEAR_DWELL = 1.0
STATIONARY_CLEAR_MIN_FRAMES = 12
MULTI_REPLAN_OPEN_MARGIN = 0.03
MULTI_REPLAN_FRAMES = 3


@dataclass(frozen=True)
class Person:
    left: float
    top: float
    right: float
    bottom: float
    confidence: float
    area: float

    @property
    def x(self):
        return (self.left + self.right) / 2

    @property
    def in_path(self):
        return self.left - PADDING <= PATH_RIGHT and self.right + PADDING >= PATH_LEFT


def finite(value):
    if isinstance(value, bool):
        raise ValueError('Boolean numeric field')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Nonfinite numeric field')
    return value


def parse_people(obs):
    width = finite(obs['image']['width'])
    height = finite(obs['image']['height'])
    if width <= 0 or height <= 0 or not isinstance(obs['detections'], list):
        raise ValueError('Invalid image or detections')
    people = []
    for d in obs['detections']:
        if not isinstance(d, dict) or type(d.get('class_id')) is not int:
            raise ValueError('Invalid detection')
        if d['class_id'] != 0:
            continue
        confidence = finite(d['confidence'])
        reported_area = finite(d['area_fraction'])
        x1, y1, x2, y2 = map(finite, d['xyxy_px'])
        if not (0 <= confidence <= 1 and 0 < reported_area <= 1
                and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError('Invalid person box')
        area = (x2 - x1) * (y2 - y1) / (width * height)
        if confidence >= CAUTION_CONFIDENCE:
            people.append(Person(x1 / width, y1 / height, x2 / width,
                                 y2 / height, confidence, max(area, reported_area)))
    return people


def gap_width(people, start, end):
    intervals = sorted((max(start, p.left - PADDING), min(end, p.right + PADDING))
                       for p in people if p.right + PADDING > start
                       and p.left - PADDING < end)
    cursor, best = start, 0.0
    for left, right in intervals:
        best = max(best, left - cursor)
        cursor = max(cursor, right)
    return max(best, end - cursor)


def has_independent_pair(people, min_separation=MULTI_ENTRY_SEPARATION):
    """Conservative proxy for two people, not a person identity algorithm.

    Multiple boxes from the same person often overlap or are very close.
    Require two horizontally non-overlapping boxes with separated centers.
    Overlapping people cannot be safely disambiguated by this camera alone.
    """
    for i, a in enumerate(people):
        for b in people[i + 1:]:
            horizontal_gap = max(b.left - a.right, a.left - b.right)
            if abs(a.x - b.x) >= min_separation and horizontal_gap >= MULTI_BOX_GAP:
                return True
    return False


def independent_pair(people, min_separation=MULTI_ENTRY_SEPARATION):
    """Return a separated left/right pair, or None; do not infer identity."""
    pairs = []
    for i, a in enumerate(people):
        for b in people[i + 1:]:
            horizontal_gap = max(b.left - a.right, a.left - b.right)
            if abs(a.x - b.x) >= min_separation and horizontal_gap >= MULTI_BOX_GAP:
                first, second = sorted((a, b), key=lambda p: p.x)
                pairs.append((first, second))
    return max(pairs, key=lambda pair: pair[1].x - pair[0].x) if pairs else None


def box_continuity(old, new):
    # Loose geometric continuity accommodates split/merged boxes. It is not
    # identity recognition and cannot disambiguate crossing/occluded people.
    overlap_x = max(0.0, min(old.right, new.right) - max(old.left, new.left))
    overlap_y = max(0.0, min(old.bottom, new.bottom) - max(old.top, new.top))
    smaller = min((old.right-old.left)*(old.bottom-old.top),
                  (new.right-new.left)*(new.bottom-new.top))
    return overlap_x * overlap_y / smaller >= 0.10 and abs(old.x-new.x) <= 0.20


class Controller:
    def __init__(self, enforce_turn_timeout=True):
        self.enforce_turn_timeout = enforce_turn_timeout
        self.last_step_time = None
        self.active_turn_seconds = 0.0
        self.session = None
        self.sequence = -1
        self.stamp = None
        self.processed = -1
        self.people = []
        self.phase = 'STARTUP'
        self.command = (0.0, 0.0, 'WAIT_CAMERA')
        self.halt_reason = None
        self.start_count = 0
        self.cruise_started = None
        self.encountered = None
        self.turn_started = None
        self.exit_started = None
        self.clear_started = None
        self.clear_count = 0
        self.clear_valid_seconds = 0.0
        self.clear_last_valid = None
        self.clear_streak = 0
        self.tracked_boxes = []
        self.track_change_count = 0
        self.direction = 0
        self.confirm_count = 0
        self.turn = 0.0
        self.missing_since = None
        self.side_reacquire_since = None
        self.gap_open_count = 0
        self.rearm_started = None
        self.rearm_frames = 0
        self.rearm_last_stamp = None
        self.summary = 'waiting for camera'
        self.multi_mode = False
        self.multi_candidate_frames = 0
        self.multi_ready_frames = 0
        self.multi_confirm_started = None
        self.multi_confirm_frames = 0
        self.multi_candidate_since = None
        self.multi_candidate_last_seen = None
        self.multi_candidate_pair = None
        self.multi_last_full_seen = None
        self.multi_last_pair = None
        self.multi_had_turn = False
        self.multi_replan_count = 0
        self.multi_replan_used = False

    def output(self, v, w, state):
        self.command = (v, w, state)
        return self.command

    def request_operator_rearm(self, now):
        """Request supervised recovery; no immediate motion is ever authorized.

        The human operator must visually inspect the surrounding floor and
        confirm the robot's planned forward path is clear. Camera data alone
        does NOT establish clearance, and this service is intentionally not
        usable during ordinary driving, turning, or camera faults.
        """
        if self.halt_reason:
            return False, 'Camera fault: stop and restart only after inspection'
        if self.phase not in ('WAIT_TARGET', 'TURN_LIMIT_WAIT', 'WAIT_GAP',
                               'MULTI_WAIT_BOTH', 'MULTI_WAIT_GAP', 'MULTI_WAIT_LAYOUT',
                               'MULTI_TURN_LIMIT_WAIT'):
            return False, 'Only allowed while stopped waiting for reconfirmation/clearance'
        if (self.stamp is None or
                not -FRAME_CLOCK_TOLERANCE <= now - self.stamp < FRAME_TIMEOUT):
            return False, 'Fresh camera frames required'
        if self.people:
            return False, 'A person is visible; manual recovery denied'
        self.phase = 'OPERATOR_REARM'
        self.side_reacquire_since = None
        self.rearm_started = now
        self.rearm_frames = 0
        self.rearm_last_stamp = None
        self.output(0.0, 0.0, 'OPERATOR_REARM_CHECK')
        return True, 'Accepted; waiting for >=10 new empty frames over >=1 second'

    def wait_for_side_reacquire(self, now):
        """Stop after sustained loss, retaining only enough side evidence to recheck.

        This DOES NOT authorize motion on missing frames or reuse prior dwell
        time. To leave the wait state, the same last-observed side target must
        reappear with positive detections, within a short association window,
        and satisfy the entire normal side-clear confirmation again.
        """
        self.phase = 'WAIT_TARGET'
        self.turn = 0.0
        self.missing_since = None
        self.side_reacquire_since = now
        self.track_change_count = 0
        self.reset_clear_evidence()
        return self.output(0.0, 0.0, 'PERSON_LOST_WAIT_FOR_SIDE_REACQUIRE')

    def reset_clear_evidence(self):
        """Clear side-passage evidence after a known obstruction/replanning."""
        self.clear_started = None
        self.clear_count = 0
        self.clear_valid_seconds = 0.0
        self.clear_last_valid = None
        self.clear_streak = 0

    def record_side_clear(self, now):
        """Count only fresh, positive side-clear detections; never credit empty frames.

        A brief detection dropout pauses confirmation rather than resetting it.
        More than CLEAR_EVIDENCE_WINDOW seconds of fragmented evidence is
        discarded. A central detection resets the state elsewhere in step().
        """
        if (self.clear_started is None or
                now - self.clear_started > CLEAR_EVIDENCE_WINDOW):
            self.clear_started = now
            self.clear_count = 0
            self.clear_valid_seconds = 0.0
            self.clear_last_valid = None
            self.clear_streak = 0
        if self.clear_last_valid is not None:
            delta = now - self.clear_last_valid
            if 0 < delta <= CLEAR_MAX_VALID_FRAME_GAP:
                self.clear_valid_seconds += delta
            else:
                self.clear_streak = 0
        self.clear_last_valid = now
        self.clear_count += 1
        self.clear_streak += 1
        return (self.clear_count >= CLEAR_MIN_VALID_FRAMES
                and self.clear_streak >= CLEAR_AFTER_DROPOUT_FRAMES
                and self.clear_valid_seconds >= CLEAR_DWELL)

    def halt(self, reason):
        if self.halt_reason is None:
            self.halt_reason = reason
        self.phase = 'HALTED'
        return self.output(0.0, 0.0, self.halt_reason + '_RESTART_TO_RETRY')

    def receive(self, data, now):
        if self.halt_reason:
            return
        try:
            obs = json.loads(data)
            if not isinstance(obs, dict) or obs.get('schema') != 'ugv.camera.observation.v1':
                raise ValueError('Invalid schema')
            if obs.get('inference_enabled') is not True:
                raise ValueError('Inference disabled')
            stamp = obs['capture_received_monotonic_ns']
            seq = obs['sequence']
            session = obs['session_id']
            if (type(stamp) is not int or type(seq) is not int or seq < 0
                    or not isinstance(session, str) or not session):
                raise ValueError('Invalid frame metadata')
            stamp /= 1e9
            if not -FRAME_CLOCK_TOLERANCE <= now - stamp < FRAME_TIMEOUT:
                raise ValueError('Stale frame')
            if self.session is not None and session != self.session:
                self.halt('CAMERA_RESTART_STOP')
                return
            if seq <= self.sequence:
                return
            if self.stamp is not None and stamp <= self.stamp:
                raise ValueError('Nonincreasing capture timestamp')
            people = parse_people(obs)
            self.session, self.sequence, self.stamp = session, seq, stamp
            self.people = people
        except (ValueError, TypeError, KeyError, IndexError, OverflowError):
            self.halt('INVALID_CAMERA_DATA_STOP')

    def step(self, now):
        # Charge the turn budget only for time the controller was actually
        # publishing a nonzero angular command. Pauses/visual checks cannot
        # exhaust it. A bounded interval prevents charging through long stalls.
        if self.last_step_time is not None and self.enforce_turn_timeout:
            elapsed = max(0.0, min(FRAME_TIMEOUT, now - self.last_step_time))
            if self.command[1] != 0.0 and self.phase in ('TURN', 'MULTI_TURN'):
                self.active_turn_seconds += elapsed
        self.last_step_time = now
        if self.halt_reason:
            return self.halt(self.halt_reason)
        if self.stamp is None:
            return self.output(0.0, 0.0, 'WAIT_CAMERA')
        if not -FRAME_CLOCK_TOLERANCE <= now - self.stamp < FRAME_TIMEOUT:
            return self.halt('CAMERA_TIMEOUT_STOP')
        if (self.enforce_turn_timeout and self.phase in
                ('TURN', 'CHECK_EXIT', 'WAIT_TARGET', 'WAIT_GAP', 'CONFIRM')
                and self.turn_started is not None
                and self.active_turn_seconds >= MAX_TURN_SECONDS):
            self.phase = 'TURN_LIMIT_WAIT'
            self.turn = 0.0
            self.reset_clear_evidence()
            return self.output(0.0, 0.0, 'TURN_LIMIT_WAIT_FOR_VISUAL_CLEAR')
        if self.phase == 'CONFIRM' and now - self.encountered >= CONFIRM_TIMEOUT:
            # Detector flicker can prevent a stable turn decision. Do not
            # require a program restart; stay stopped pending fresh detection.
            return self.reconfirm([], now, 'UNCONFIRMED_PERSON_WAIT_FOR_RECONFIRM')
        if self.sequence == self.processed:
            return self.command
        self.processed = self.sequence
        people = self.people
        left = gap_width(people, 0, 0.5)
        right = gap_width(people, 0.5, 1)
        central = [p for p in people if p.in_path]
        self.summary = (f'person_boxes={len(people)} | in_path={len(central)} | '
                        f'gap_left={left:.0%} | gap_right={right:.0%} | '
                        f'multi_mode={int(self.multi_mode)} | '
                        f'multi_candidates={self.multi_candidate_frames}')

        # A manual safety confirmation is not a motion command. After it,
        # require positive evidence of a functioning camera (new fresh frames)
        # and a human-verified clear floor. Any person observation aborts.
        if self.phase == 'OPERATOR_REARM':
            if people:
                # A canceled manual rearm is a fresh encounter, NOT a return
                # to an old latched two-person wait state.
                self.multi_mode = False
                self.multi_candidate_frames = 0
                self.multi_candidate_since = None
                self.multi_candidate_pair = None
                self.multi_candidate_last_seen = None
                self.multi_last_pair = None
                self.multi_last_full_seen = None
                self.multi_had_turn = False
                self.multi_replan_count = 0
                self.multi_replan_used = False
                self.rearm_started = None
                self.rearm_frames = 0
                self.rearm_last_stamp = None
                if central:
                    return self.start_avoidance(central, now)
                self.phase = 'WAIT_TARGET'
                return self.output(0.0, 0.0, 'OPERATOR_REARM_CANCELLED_PERSON_VISIBLE')
            if self.rearm_last_stamp is not None:
                frame_delta = self.stamp - self.rearm_last_stamp
                if frame_delta > OPERATOR_REARM_MAX_FRAME_INTERVAL:
                    self.rearm_started = now
                    self.rearm_frames = 0
            self.rearm_last_stamp = self.stamp
            self.rearm_frames += 1
            if (self.rearm_frames < OPERATOR_REARM_MIN_FRAMES or
                    now - self.rearm_started < OPERATOR_REARM_MIN_SECONDS):
                return self.output(0.0, 0.0, 'OPERATOR_REARM_VERIFY_CAMERA')
            self.phase = 'STRAIGHT'
            self.multi_mode = False
            self.multi_candidate_frames = 0
            self.multi_ready_frames = 0
            self.multi_candidate_since = None
            self.multi_candidate_last_seen = None
            self.multi_candidate_pair = None
            self.multi_last_full_seen = None
            self.multi_last_pair = None
            self.multi_had_turn = False
            self.multi_replan_count = 0
            self.multi_replan_used = False
            self.side_reacquire_since = None
            self.active_turn_seconds = 0.0
            self.turn_started = None
            self.exit_started = None
            self.reset_clear_evidence()
            self.tracked_boxes = []
            self.direction = 0
            self.missing_since = None
            return self.output(FORWARD, 0.0, 'OPERATOR_CONFIRMED_CLEAR_DRIVE')

        # Stable two-person evidence, not just three boxes in a row. Requiring
        # geometric continuity over time prevents a brief false YOLO split
        # from latching an unrecoverable multi-person state. When evidence
        # breaks, ordinary V14 one-person logic remains in full control.
        if not self.multi_mode:
            pair = independent_pair(people, MULTI_ENTRY_SEPARATION) if central else None
            still_same = (pair is not None and self.multi_candidate_pair is not None
                          and self.multi_candidate_last_seen is not None
                          and now - self.multi_candidate_last_seen <= MULTI_MAX_CANDIDATE_GAP
                          and all(box_continuity(a, b) for a, b in
                                  zip(self.multi_candidate_pair, pair)))
            if pair is None:
                self.multi_candidate_frames = 0
                self.multi_candidate_since = None
                self.multi_candidate_pair = None
                self.multi_candidate_last_seen = None
            else:
                if not still_same:
                    self.multi_candidate_frames = 1
                    self.multi_candidate_since = now
                else:
                    self.multi_candidate_frames += 1
                self.multi_candidate_pair = pair
                self.multi_candidate_last_seen = now
                if (self.multi_candidate_frames >= MULTI_TRIGGER_FRAMES
                        and now - self.multi_candidate_since >= MULTI_TRIGGER_DWELL):
                    return self.begin_multi(people, left, right, now)
        if self.multi_mode:
            return self.step_multi(people, central, left, right, now)

        if self.phase in ('STARTUP', 'STRAIGHT'):
            if not central:
                if self.phase == 'STARTUP':
                    self.start_count += 1
                    if self.start_count < 5:
                        return self.output(0.0, 0.0, 'CHECK_FRESH_CAMERA')
                    self.phase = 'STRAIGHT'
                    self.cruise_started = now
                return self.output(FORWARD, 0.0, 'DRIVE_STRAIGHT')
            return self.start_avoidance(central, now)

        # Continue on the new heading after the visual recheck. A new obstacle
        # always stops forward motion immediately and starts a fresh turn cycle.
        # The absence of a box is not measured free space; supervision is needed.
        if self.phase == 'EXIT':
            if central:
                # A fresh center detection always stops immediately. However,
                # a near-immediate reentry may be the same person wobbling at
                # the corridor boundary. Do not grant a fresh six-second turn
                # budget on every such recurrence.
                recent = (self.exit_started is not None and
                          now - self.exit_started < EXIT_REENTRY_GUARD)
                return self.start_avoidance(central, now, preserve_turn_budget=recent)
            return self.output(FORWARD, 0.0, 'CONTINUE_STRAIGHT')

        # The turn budget is exhausted. No more turning and never move just
        # because a person disappears. Only the continuously tracked person
        # staying on the EXPECTED outside edge can finish the visual recheck.
        # Otherwise the robot remains motionless, with no manual program reset.
        if self.phase == 'TURN_LIMIT_WAIT':
            # Turning has used its fixed per-encounter budget. Never command
            # another turn, even if the camera continues to see a person.
            # If that SAME detected group visibly reaches the expected side,
            # positive evidence can still finish the clearance check.
            if not people:
                if self.missing_since is None:
                    self.missing_since = now
                self.clear_last_valid = None
                self.clear_streak = 0
                if now - self.missing_since > DETECTION_GRACE:
                    self.reset_clear_evidence()
                return self.output(0.0, 0.0, 'TURN_LIMIT_WAIT_FOR_VISUAL_CLEAR')
            self.missing_since = None
            tracked = [p for p in people if any(box_continuity(old, p)
                                               for old in self.tracked_boxes)]
            old_all_found = all(any(box_continuity(old, p) for p in people)
                                for old in self.tracked_boxes)
            if not tracked or not old_all_found:
                self.reset_clear_evidence()
                return self.output(0.0, 0.0, 'TURN_LIMIT_WAIT_FOR_VISUAL_CLEAR')
            self.tracked_boxes = tracked
            if central or not self.person_on_expected_side(tracked):
                self.reset_clear_evidence()
                return self.output(0.0, 0.0, 'TURN_LIMIT_WAIT_FOR_VISUAL_CLEAR')
            if self.record_side_clear(now):
                self.phase = 'EXIT'
                self.side_reacquire_since = None
                self.exit_started = now
                return self.output(FORWARD, 0.0, 'CONTINUE_STRAIGHT')
            return self.output(0.0, 0.0, 'TURN_LIMIT_CHECK_VISUAL_CLEAR')

        # A blocked visual gap is not an emergency command to proceed; stay
        # stationary and reconsider on each new, fresh frame. This state may
        # only re-enter CONFIRM after a stable visible obstacle and viable gap.
        if self.phase == 'WAIT_TARGET':
            # A genuinely new center obstruction always cancels side recovery
            # and starts confirmation with zero forward motion.
            if central:
                return self.reconfirm(central, now, 'PERSON_REDETECTED_CONFIRM_STOP')
            # A CHECK_EXIT was previously reached with positive proof that the
            # tracked person was outside the corridor on the expected side.
            # After a sustained dropout, a RECENT matching visible side target
            # may repeat the full clearance check. No carryover of old frames.
            if (self.side_reacquire_since is not None
                    and now - self.side_reacquire_since <= SIDE_REACQUIRE_WINDOW
                    and people and self.tracked_boxes
                    and self.person_on_expected_side(people)
                    and all(any(box_continuity(old, p) for p in people)
                            for old in self.tracked_boxes)
                    and all(any(box_continuity(old, p)
                                for old in self.tracked_boxes) for p in people)):
                self.tracked_boxes = list(people)
                if self.record_side_clear(now):
                    self.phase = 'EXIT'
                    self.side_reacquire_since = None
                    self.exit_started = now
                    return self.output(FORWARD, 0.0, 'CONTINUE_STRAIGHT')
                return self.output(0.0, 0.0, 'REACQUIRED_SIDE_CHECK_VISUAL_CLEAR')
            # No fresh proof: hold zero. Empty, unmatched, or wrong-side boxes
            # are NOT authorization to drive or rotate.
            self.reset_clear_evidence()
            return self.output(0.0, 0.0, 'WAIT_FOR_PERSON_RECONFIRM')

        if self.phase == 'SIDE_VERIFY':
            # A person moved visibly out of the image corridor *before* the
            # robot turned. This case previously discarded the person position
            # and latched WAIT_TARGET. Never depart based on an empty frame.
            if central:
                self.reset_clear_evidence()
                return self.reconfirm(central, now, 'SIDE_VERIFY_PERSON_RETURNED_STOP')
            if not people or not self.tracked_boxes or not self.direction:
                self.reset_clear_evidence()
                return self.reconfirm([], now, 'SIDE_VERIFY_LOST_WAIT_FOR_RECONFIRM')
            if (not self.person_on_expected_side(people) or
                    not all(any(box_continuity(old, p) for p in people)
                            for old in self.tracked_boxes) or
                    not all(any(box_continuity(old, p) for old in self.tracked_boxes)
                            for p in people)):
                self.reset_clear_evidence()
                return self.reconfirm([], now, 'SIDE_VERIFY_UNCERTAIN_WAIT_FOR_RECONFIRM')
            self.tracked_boxes = list(people)
            self.record_side_clear(now)
            if (self.clear_count >= STATIONARY_CLEAR_MIN_FRAMES and
                    self.clear_streak >= STATIONARY_CLEAR_MIN_FRAMES and
                    self.clear_valid_seconds >= STATIONARY_CLEAR_DWELL):
                self.phase = 'EXIT'
                self.exit_started = now
                return self.output(FORWARD, 0.0, 'STATIONARY_PERSON_CLEARED_CONTINUE')
            return self.output(0.0, 0.0, 'VERIFY_PERSON_MOVED_OUTSIDE_PATH')

        if self.phase == 'WAIT_GAP':
            # Keep following the observed group while stopped. Otherwise its
            # gradual movement out of the corridor leaves this state stuck.
            same_group = (bool(people) and bool(self.tracked_boxes)
                          and all(any(box_continuity(old, p) for p in people)
                                  for old in self.tracked_boxes)
                          and all(any(box_continuity(old, p)
                                      for old in self.tracked_boxes) for p in people))
            if same_group:
                self.tracked_boxes = list(people)
                if not central:
                    if self.turn_started is None:
                        if all(p.right + PADDING < PATH_LEFT for p in people):
                            self.direction = 1
                        elif all(p.left - PADDING > PATH_RIGHT for p in people):
                            self.direction = -1
                        else:
                            self.gap_open_count = 0
                            return self.output(0.0, 0.0, 'WAIT_FOR_VISUAL_GAP')
                        self.phase = 'SIDE_VERIFY'
                    elif self.person_on_expected_side(people):
                        self.phase = 'CHECK_EXIT'
                    else:
                        self.gap_open_count = 0
                        return self.output(0.0, 0.0, 'WAIT_FOR_VISUAL_GAP')
                    self.reset_clear_evidence()
                    self.missing_since = None
                    self.turn = 0.0
                    return self.output(0.0, 0.0, 'GAP_WAIT_PERSON_CLEARED_VERIFY')
            if not central or (left < MIN_GAP and right < MIN_GAP):
                self.gap_open_count = 0
                return self.output(0.0, 0.0, 'WAIT_FOR_VISUAL_GAP')
            self.gap_open_count += 1
            if self.gap_open_count < GAP_RECOVERY_FRAMES:
                return self.output(0.0, 0.0, 'WAIT_GAP_RECHECK')
            self.phase = 'CONFIRM'
            self.encountered = now
            self.confirm_count = 0
            self.direction = 0
            self.turn = 0.0
            # Keep the encounter's executed-turn marker and remaining budget.
            self.tracked_boxes = list(central)
            self.track_change_count = 0
            self.missing_since = None
            return self.output(0.0, 0.0, 'GAP_RECOVERED_CONFIRM_STOP')

        # Many-to-many continuity: a person may split into overlapping leg
        # boxes. Do not require an exact bounding box, but never treat an
        # unrelated person as proof that the encountered group moved aside.
        if not people:
            self.track_change_count = 0
            if self.missing_since is None:
                self.missing_since = now
            # Pause immediately on detector dropout; never turn or drive.
            self.turn = 0.0
            if self.phase == 'CHECK_EXIT':
                # Preserve previously observed *positive* side-clear evidence
                # for a brief dropout, but never count missing-frame time.
                # Require new positive frames before resuming forward.
                self.clear_last_valid = None
                self.clear_streak = 0
                if now - self.missing_since < DETECTION_GRACE:
                    return self.output(0.0, 0.0, 'CHECK_EXIT_WAIT_PERSON_REDETECTION')
                return self.wait_for_side_reacquire(now)
            self.clear_started = None
            self.clear_count = 0
            if now - self.missing_since < DETECTION_GRACE:
                return self.output(0.0, 0.0, 'WAIT_PERSON_REDETECTION')
            return self.reconfirm([], now, 'PERSON_LOST_WAIT_FOR_RECONFIRM')
        self.missing_since = None
        tracked = [p for p in people if any(box_continuity(old, p)
                                           for old in self.tracked_boxes)]
        if (not tracked or
                any(not any(box_continuity(old, p) for p in people)
                    for old in self.tracked_boxes) or
                any(not any(box_continuity(old, p) for old in self.tracked_boxes)
                    for p in central)):
            # New unmatched centered people also require an immediate stop;
            # a match to the original person alone is not enough.
            # YOLO often alternates 1 -> 2 -> 1 boxes for the same person.
            # STOP on the first uncertain frame. Do not reset turn direction,
            # confirmation dwell or the active-turn budget for a single glitch.
            # A persistent geometry change requires a fresh stop/confirmation.
            self.track_change_count += 1
            self.turn = 0.0
            if self.phase == 'CHECK_EXIT':
                self.reset_clear_evidence()
            if self.track_change_count < TRACK_CHANGE_CONFIRM_FRAMES:
                return self.output(0.0, 0.0, 'TRACK_UNSTABLE_HOLD')
            return self.reconfirm(central, now, 'TRACK_CHANGE_RECONFIRM_STOP')
        self.track_change_count = 0
        self.tracked_boxes = tracked

        if not central:
            if self.phase == 'CONFIRM':
                # V17 deadlocked here: a person who stepped outside the
                # corridor during initial confirmation erased direction and
                # waited forever, even with positive side detections.
                # Require the entire observed group to be on one *fully*
                # outside side before considering a stationary visual check.
                if all(p.right + PADDING < PATH_LEFT for p in people):
                    self.direction = 1
                elif all(p.left - PADDING > PATH_RIGHT for p in people):
                    self.direction = -1
                else:
                    return self.reconfirm([], now, 'PERSON_MOVED_WAIT_FOR_RECONFIRM')
                self.phase = 'SIDE_VERIFY'
                self.tracked_boxes = list(people)
                self.reset_clear_evidence()
                return self.output(0.0, 0.0, 'PERSON_MOVED_SIDE_VERIFY_STOP')
            if not self.person_on_expected_side(tracked):
                return self.reconfirm([], now, 'WRONG_SIDE_WAIT_FOR_RECONFIRM')
            if self.phase != 'CHECK_EXIT':
                self.phase = 'CHECK_EXIT'
                self.clear_started = None
                self.clear_count = 0
            self.turn = 0.0
            if self.record_side_clear(now):
                self.phase = 'EXIT'
                self.side_reacquire_since = None
                self.exit_started = now
                return self.output(FORWARD, 0.0, 'CONTINUE_STRAIGHT')
            return self.output(0.0, 0.0, 'CHECK_PERSON_OUTSIDE_PATH')
        if self.phase == 'CHECK_EXIT':
            self.phase = 'TURN'
            self.clear_count = 0
            self.clear_started = None

        if left < MIN_GAP and right < MIN_GAP:
            self.phase = 'WAIT_GAP'
            self.gap_open_count = 0
            self.turn = 0.0
            self.clear_started = None
            self.clear_count = 0
            return self.output(0.0, 0.0, 'WAIT_FOR_VISUAL_GAP')
        if self.phase == 'CONFIRM':
            # Inherited corrected follower mapping: image-left=-, image-right=+.
            # User confirmed physical turning matches these labels.
            occupied_center = (min(p.left for p in central)
                               + max(p.right for p in central)) / 2
            direction = 1 if occupied_center < 0.45 else -1
            if left < MIN_GAP or right - left > 0.05:
                direction = 1
            elif right < MIN_GAP or left - right > 0.05:
                direction = -1
            self.confirm_count = self.confirm_count + 1 if direction == self.direction else 1
            self.direction = direction
            if self.confirm_count < 3 or now - self.encountered < STOP_DWELL:
                return self.output(0.0, 0.0, 'CONFIRM_PERSON_STOP')
            self.phase = 'TURN'
            if self.turn_started is None:
                self.turn_started = now
        if (left if self.direction < 0 else right) < MIN_GAP:
            # Do not turn into an apparently blocked side. A future set of
            # valid frames may choose a different direction after confirmation.
            self.phase = 'WAIT_GAP'
            self.gap_open_count = 0
            self.turn = 0.0
            self.clear_started = None
            self.clear_count = 0
            return self.output(0.0, 0.0, 'CHOSEN_GAP_CLOSED_WAIT')
        self.turn = 0.65 * self.turn + 0.35 * TURN * self.direction
        return self.output(0.0, self.turn,
                           'TURN_AWAY_LEFT' if self.direction < 0 else 'TURN_AWAY_RIGHT')

    def begin_multi(self, people, left, right, now):
        """Latch a single group-level turn direction, retaining spent turn time."""
        was_turning = (self.turn_started is not None or
                       self.active_turn_seconds > 0.0)
        old_direction = self.direction if was_turning else 0
        self.multi_mode = True
        self.phase = 'MULTI_CONFIRM'
        self.reset_clear_evidence()
        self.missing_since = None
        self.multi_ready_frames = 0
        self.multi_confirm_frames = 0
        self.multi_confirm_started = now
        self.multi_last_full_seen = now
        self.multi_last_pair = independent_pair(people, MULTI_TRACK_SEPARATION)
        self.multi_had_turn = was_turning
        self.multi_replan_count = 0
        self.multi_replan_used = False
        self.turn = 0.0
        # Keep an already-committed turn; otherwise choose the aggregate gap.
        if old_direction:
            self.direction = old_direction
        elif right - left > 0.05:
            self.direction = 1
        elif left - right > 0.05:
            self.direction = -1
        else:
            group_center = (min(p.left for p in people) +
                            max(p.right for p in people)) / 2.0
            self.direction = 1 if group_center < 0.5 else -1
        return self.output(0.0, 0.0, 'MULTI_PERSON_CONFIRM_STOP')

    def multi_expected_side(self, people):
        # For this camera-only demonstration, both people must remain visible
        # on the same side of the entire padded driving corridor. A person
        # disappearing, or people on opposite sides, does not prove clearance.
        return (has_independent_pair(people, MULTI_TRACK_SEPARATION)
                and not any(p.in_path for p in people)
                and self.person_on_expected_side(people))

    def finish_multi(self, now):
        self.phase = 'MULTI_EXIT'
        self.exit_started = now
        self.side_reacquire_since = None
        return self.output(FORWARD, 0.0, 'MULTI_CONTINUE_STRAIGHT')

    def step_multi(self, people, central, left, right, now):
        """Stay on one turn direction; never depart based on missing boxes.

        One missed person box must not permanently stop an otherwise stable
        multi-person encounter. Continue rotation *briefly* only when one
        person remains visible in the driving corridor and the already-chosen
        turn side remains open. A long missing detection always stops. During
        clearance checking, only fresh positive evidence of *both* people on
        the expected side can authorize any forward motion.
        """
        if self.phase == 'MULTI_EXIT':
            if central:
                self.phase = 'MULTI_CONFIRM'
                self.multi_confirm_frames = 0
                self.multi_confirm_started = now
                self.reset_clear_evidence()
                return self.output(0.0, 0.0, 'MULTI_PERSON_REENTRY_STOP')
            if self.exit_started is not None and now - self.exit_started >= EXIT_REENTRY_GUARD:
                self.multi_mode = False
                self.multi_candidate_frames = 0
                self.multi_candidate_since = None
                self.multi_candidate_last_seen = None
                self.multi_candidate_pair = None
                self.phase = 'EXIT'
            return self.output(FORWARD, 0.0, 'CONTINUE_STRAIGHT')

        pair = independent_pair(people, MULTI_TRACK_SEPARATION)
        if pair is not None:
            self.multi_last_full_seen = now
            self.multi_last_pair = pair

        if self.enforce_turn_timeout and self.active_turn_seconds >= MAX_TURN_SECONDS:
            if self.phase != 'MULTI_TURN_LIMIT_WAIT':
                self.phase = 'MULTI_TURN_LIMIT_WAIT'
                self.reset_clear_evidence()
            if self.multi_expected_side(people):
                if self.record_side_clear(now):
                    return self.finish_multi(now)
                return self.output(0.0, 0.0, 'MULTI_LIMIT_CHECK_BOTH_OUTSIDE')
            self.reset_clear_evidence()
            return self.output(0.0, 0.0, 'MULTI_TURN_LIMIT_WAIT')

        # Clear only on actual positive TWO-person side observations. A short
        # noncentral dropout pauses the check, similar to V14. We never count
        # the missing time, and reset evidence if a center obstruction returns.
        if self.phase == 'MULTI_CHECK' and pair is None:
            if not central and self.multi_last_full_seen is not None and \
                    now - self.multi_last_full_seen <= DETECTION_GRACE:
                self.clear_last_valid = None
                self.clear_streak = 0
                return self.output(0.0, 0.0, 'MULTI_CHECK_WAIT_SECOND_REDETECTION')
            self.reset_clear_evidence()

        if pair is None:
            # Replanning requires consecutive paired observations, not three
            # isolated frames separated by disappearance of the second person.
            self.multi_replan_count = 0
            chosen_gap = right if self.direction > 0 else left
            can_coast_turn = (self.phase == 'MULTI_TURN' and len(people) == 1
                              and bool(central) and self.multi_last_full_seen is not None
                              and now - self.multi_last_full_seen <= MULTI_PARTIAL_TURN_GRACE
                              and chosen_gap >= MIN_GAP)
            if can_coast_turn:
                # Keep the PREVIOUS direction, never choose the other person.
                # This is turn-in-place only, no forward command.
                self.turn = 0.65 * self.turn + 0.35 * TURN * self.direction
                return self.output(0.0, self.turn,
                                   'MULTI_TURN_SHORT_DROPOUT_LEFT' if self.direction < 0
                                   else 'MULTI_TURN_SHORT_DROPOUT_RIGHT')
            self.multi_ready_frames = 0
            self.reset_clear_evidence()
            self.phase = 'MULTI_WAIT_BOTH'
            self.turn = 0.0
            return self.output(0.0, 0.0, 'MULTI_HOLD_WAIT_BOTH_PEOPLE')

        if self.phase == 'MULTI_WAIT_BOTH':
            self.multi_ready_frames += 1
            if self.multi_ready_frames < MULTI_REACQUIRE_FRAMES:
                return self.output(0.0, 0.0, 'MULTI_RECONFIRM_BOTH_STOP')
            if self.multi_expected_side(people):
                self.phase = 'MULTI_CHECK'
                self.reset_clear_evidence()
                return self.output(0.0, 0.0, 'MULTI_REACQUIRED_CHECK_BOTH')
            # V16 restarted an 8-frame confirmation every time
            # the second box flickered back into view. A 1->2->1 camera stream
            # therefore never resumed turning. After TWO fresh paired frames,
            # reuse the already confirmed direction and already-spent turn budget
            # instead of repeating the full initial confirmation.
            chosen_gap = right if self.direction > 0 else left
            if self.multi_had_turn and central and chosen_gap >= MIN_GAP:
                self.phase = 'MULTI_TURN'
                self.turn = 0.0
                return self.output(0.0, 0.0, 'MULTI_REACQUIRED_TURN_READY_STOP')
            if self.multi_had_turn and central and chosen_gap < MIN_GAP:
                self.phase = 'MULTI_WAIT_GAP'
                self.multi_ready_frames = 0
                return self.output(0.0, 0.0, 'MULTI_REACQUIRED_GAP_BLOCKED_STOP')
            self.phase = 'MULTI_CONFIRM'
            self.multi_confirm_frames = 0
            self.multi_confirm_started = now
            return self.output(0.0, 0.0, 'MULTI_REACQUIRED_CONFIRM_STOP')

        if self.multi_expected_side(people):
            if self.phase != 'MULTI_CHECK':
                self.phase = 'MULTI_CHECK'
                self.reset_clear_evidence()
            if self.record_side_clear(now):
                return self.finish_multi(now)
            return self.output(0.0, 0.0, 'MULTI_CHECK_BOTH_OUTSIDE_PATH')

        # A confirmed central obstacle, or a person on the wrong side,
        # invalidates old positive clearance observations.
        self.reset_clear_evidence()
        if not central:
            self.phase = 'MULTI_WAIT_LAYOUT'
            self.turn = 0.0
            return self.output(0.0, 0.0, 'MULTI_HOLD_LAYOUT_UNCLEAR')
        chosen_gap = right if self.direction > 0 else left
        other_gap = left if self.direction > 0 else right
        # Before ANY rotation begins, the initially favored visual side may
        # close as two independent boxes settle. The previous controller waited
        # indefinitely even if the other side was visibly open. Replan only once,
        # using three fresh paired frames and a margin; NEVER reverse an
        # already executed turn, and never rotate when both sides are closed.
        if (chosen_gap < MIN_GAP and not self.multi_had_turn and
                not self.multi_replan_used and
                other_gap >= MIN_GAP + MULTI_REPLAN_OPEN_MARGIN):
            self.multi_replan_count += 1
            if self.multi_replan_count >= MULTI_REPLAN_FRAMES:
                self.direction *= -1
                self.multi_replan_used = True
                self.multi_replan_count = 0
                self.phase = 'MULTI_CONFIRM'
                self.multi_confirm_started = now
                self.multi_confirm_frames = 0
                return self.output(0.0, 0.0, 'MULTI_REPLAN_OPEN_SIDE_STOP')
            return self.output(0.0, 0.0, 'MULTI_REPLAN_OPEN_SIDE_VERIFY')
        self.multi_replan_count = 0
        if chosen_gap < MIN_GAP:
            self.phase = 'MULTI_WAIT_GAP'
            self.multi_ready_frames = 0
            self.turn = 0.0
            return self.output(0.0, 0.0, 'MULTI_WAIT_CHOSEN_GAP')
        if self.phase == 'MULTI_WAIT_GAP' and self.multi_had_turn:
            # A formerly blocked chosen side can reopen. Do not require the
            # original eight-frame start dwell again for an already confirmed
            # and time-limited turn. Require three fresh paired frames instead.
            self.multi_ready_frames += 1
            if self.multi_ready_frames < GAP_RECOVERY_FRAMES:
                return self.output(0.0, 0.0, 'MULTI_GAP_RECOVERY_CHECK')
            self.phase = 'MULTI_TURN'
            self.turn = 0.0
            return self.output(0.0, 0.0, 'MULTI_GAP_RECOVERED_TURN_READY_STOP')
        if self.phase in ('MULTI_WAIT_GAP', 'MULTI_WAIT_LAYOUT', 'MULTI_CHECK'):
            self.phase = 'MULTI_CONFIRM'
            self.multi_confirm_started = now
            self.multi_confirm_frames = 0
            return self.output(0.0, 0.0, 'MULTI_RECONFIRM_DIRECTION_STOP')
        if self.phase == 'MULTI_CONFIRM':
            self.multi_confirm_frames += 1
            if (self.multi_confirm_frames < MULTI_TRIGGER_FRAMES or
                    now - self.multi_confirm_started < STOP_DWELL):
                return self.output(0.0, 0.0, 'MULTI_PERSON_CONFIRM_STOP')
            self.phase = 'MULTI_TURN'
            self.multi_had_turn = True
            if self.turn_started is None:
                self.turn_started = now
        self.turn = 0.65 * self.turn + 0.35 * TURN * self.direction
        return self.output(0.0, self.turn,
                           'MULTI_TURN_AWAY_LEFT' if self.direction < 0
                           else 'MULTI_TURN_AWAY_RIGHT')

    def reconfirm(self, central, now, state):
        # Never resume forward movement just because boxes disappeared.
        # Keep the original turn deadline so noisy tracking cannot prolong
        # the same turning attempt without limit.
        self.turn = 0.0
        self.clear_started = None
        self.clear_count = 0
        self.confirm_count = 0
        self.direction = 0
        self.gap_open_count = 0
        self.missing_since = None
        self.tracked_boxes = list(central)
        self.track_change_count = 0
        self.side_reacquire_since = None
        self.phase = 'CONFIRM' if central else 'WAIT_TARGET'
        if central:
            self.encountered = now
        return self.output(0.0, 0.0, state)

    def start_avoidance(self, central, now, preserve_turn_budget=False):
        self.phase = 'CONFIRM'
        self.side_reacquire_since = None
        self.encountered = now
        self.tracked_boxes = list(central)
        self.track_change_count = 0
        if not preserve_turn_budget:
            self.turn_started = None
            self.active_turn_seconds = 0.0
        elif self.turn_started is None:
            self.turn_started = now
        self.exit_started = None
        self.clear_started = None
        self.clear_count = 0
        self.confirm_count = 0
        self.direction = 0
        self.turn = 0.0
        self.missing_since = None
        self.gap_open_count = 0
        return self.output(0.0, 0.0, 'PERSON_IN_PATH_STOP')

    def person_on_expected_side(self, boxes):
        if self.direction == 0:
            # An encounter without a confirmed turn direction cannot claim
            # that a person is on the expected side of the path.
            return False
        if self.direction > 0:  # Turn right, keep encountered person to the left.
            return all(p.right + PADDING < PATH_LEFT for p in boxes)
        return all(p.left - PADDING > PATH_RIGHT for p in boxes)



def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--publish-preview', action='store_true',
                        help='Publish proposed Twist commands on the separate preview topic.')
    parser.add_argument('--self-test', action='store_true', help='Run logic tests without ROS.')
    args = parser.parse_args()
    if args.self_test:
        run_tests()
        return
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    from geometry_msgs.msg import Twist

    class PersonAvoidDemo(Node):
        def __init__(self):
            super().__init__('person_avoid_demo')
            self.controller = Controller(enforce_turn_timeout=bool(args.publish_preview))
            self.cmd_pub = (self.create_publisher(Twist, '/camera_person_avoid/preview_cmd', 10)
                            if args.publish_preview else None)
            self.state_pub = self.create_publisher(String, '/camera_person_avoid/state', 10)
            self.create_subscription(String, '/camera_observer/detections', self.on_frame,
                                     qos_profile_sensor_data)
            self.operator_rearm_srv = self.create_service(
                Trigger, '/camera_person_avoid/operator_confirm_clear',
                self.on_operator_confirm_clear)
            self.last_state = None
            self.last_log = 0.0
            self.create_timer(0.05, self.tick)
            mode = ('PUBLISHING /camera_person_avoid/preview_cmd'
                    if self.cmd_pub else 'LOG ONLY: no movement commands published')
            self.get_logger().info('PERSON AVOID DEMO V19 | ' + mode)

        def on_operator_confirm_clear(self, request, response):
            # This action is solely operator-initiated. No unattended recovery
            # is allowed from ambiguous camera evidence.
            response.success, response.message = self.controller.request_operator_rearm(
                time.monotonic())
            self.get_logger().warn('OPERATOR CLEAR REQUEST: ' + response.message)
            self.tick()
            return response

        def on_frame(self, msg):
            self.controller.receive(msg.data, time.monotonic())
            self.tick()  # React to a person/fault immediately, not only at next timer.

        def tick(self):
            now = time.monotonic()
            v, w, state = self.controller.step(now)
            if self.cmd_pub:
                cmd = Twist()
                cmd.linear.x, cmd.angular.z = v, w
                self.cmd_pub.publish(cmd)
            self.state_pub.publish(String(data=state))
            if state != self.last_state or now - self.last_log >= 1.0:
                self.get_logger().info(f'{state} | proposed_forward={v:.3f} | '
                                       f'proposed_turn={w:.3f} | '
                                       f'turn_used={self.controller.active_turn_seconds:.2f}/'
                                       f'{MAX_TURN_SECONDS:.0f}s | '
                                       f'clear_frames={self.controller.clear_count} | '
                                       f'clear_time={self.controller.clear_valid_seconds:.2f}s | '
                                       f'track_glitches={self.controller.track_change_count} | '
                                       f'rearm_frames={self.controller.rearm_frames} | '
                                       f'side_reacquire={self.controller.side_reacquire_since is not None} | '
                                       f'{self.controller.summary}')
                self.last_state, self.last_log = state, now

    rclpy.init()
    node = PersonAvoidDemo()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok() and node.cmd_pub:
            node.cmd_pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def run_tests():
    import unittest

    def person(x=0.5, confidence=0.9, width=0.18):
        return {'class_id': 0, 'confidence': confidence, 'area_fraction': width * 0.6,
                'xyxy_px': [(x-width/2)*1000, 200, (x+width/2)*1000, 800]}

    class Checks(unittest.TestCase):
        def setUp(self):
            self.c = Controller()
            self.now, self.seq = 100.0, 0

        def feed(self, boxes=(), **changes):
            self.now += 0.1
            self.seq += 1
            obs = {'schema': 'ugv.camera.observation.v1', 'inference_enabled': True,
                   'capture_received_monotonic_ns': int(self.now*1e9),
                   'sequence': self.seq, 'session_id': 'test',
                   'image': {'width': 1000, 'height': 1000}, 'detections': list(boxes)}
            obs.update(changes)
            self.last = json.dumps(obs)
            self.c.receive(self.last, self.now)
            return self.c.step(self.now)

        def turning(self, x=0.4):
            for _ in range(9):
                out = self.feed([person(x)])
            self.assertEqual(self.c.phase, 'TURN')
            return out

        def exit_move(self, right=True):
            self.turning(0.4 if right else 0.6)
            xs = [0.35,0.3,0.25,0.2,0.14] if right else [0.65,0.7,0.75,0.8,0.86]
            for x in xs:
                self.feed([person(x)])
            for _ in range(7):
                out = self.feed([person(xs[-1])])
            self.assertEqual(self.c.phase, 'EXIT')
            self.assertEqual(out[:2], (FORWARD, 0.0))

        def multi_turning(self, group=None):
            if group is None:
                group = [person(0.30,width=0.12),person(0.60,width=0.12)]
            for _ in range(20):
                out = self.feed(group)
            self.assertTrue(self.c.multi_mode)
            self.assertEqual(self.c.phase, 'MULTI_TURN')
            return out

        def test_multi_person_locks_direction_and_keeps_turning(self):
            out = self.multi_turning()
            self.assertGreater(out[1], 0)
            # First person now clear on left, second still centered.
            for _ in range(5):
                out = self.feed([person(0.10,width=0.10),person(0.48,width=0.10)])
            self.assertEqual(out[0], 0.0)
            self.assertGreater(out[1], 0)
            self.assertEqual(out[2], 'MULTI_TURN_AWAY_RIGHT')
            self.assertEqual(self.c.direction, 1)

        def test_multi_person_can_continue_only_after_both_positively_clear(self):
            self.multi_turning()
            seen_continue = False
            for _ in range(10):
                out = self.feed([person(0.08,width=0.08),person(0.19,width=0.08)])
                seen_continue |= out[2] == 'MULTI_CONTINUE_STRAIGHT'
            self.assertTrue(seen_continue)
            self.assertIn(out[2], ('MULTI_CONTINUE_STRAIGHT','CONTINUE_STRAIGHT'))
            self.assertEqual(out[:2], (FORWARD,0.0))

        def test_multi_person_left_direction(self):
            pair = [person(0.40,width=0.12),person(0.70,width=0.12)]
            out = self.multi_turning(pair)
            self.assertLess(out[1], 0)
            seen_continue = False
            for _ in range(10):
                out = self.feed([person(0.82,width=0.06), person(0.95,width=0.06)])
                seen_continue |= out[2] == 'MULTI_CONTINUE_STRAIGHT'
            self.assertTrue(seen_continue)
            self.assertIn(out[2], ('MULTI_CONTINUE_STRAIGHT','CONTINUE_STRAIGHT'))
            self.assertEqual(out[:2],(FORWARD,0.0))

        def test_multi_missing_person_stops_not_chases_other(self):
            self.multi_turning()
            out = self.feed([person(0.48,width=0.10)])
            self.assertEqual(out[0],0.0)
            self.assertGreater(out[1],0)  # short single-box dropout, same turn
            for _ in range(12):
                out = self.feed([person(0.48,width=0.10)])
            self.assertEqual(out[:2],(0.0,0.0))
            self.assertEqual(self.c.direction,1)
            self.assertTrue(self.c.multi_mode)

        def test_actual_log_style_one_two_one_flicker_not_latched(self):
            # The uploaded failure log had a lone centered person plus brief
            # 2/3-box YOLO detections, then MULTI_HOLD forever. Never enter
            # multi based on disjoint short runs of extra boxes.
            self.turning()
            two = [person(0.30,width=0.12), person(0.60,width=0.12)]
            for i in range(60):
                boxes = two if i % 4 in (0, 1) else [person(0.4)]
                out = self.feed(boxes)
                self.assertFalse(self.c.multi_mode)
                self.assertNotIn(out[2], ('MULTI_HOLD_WAIT_BOTH_PEOPLE',
                                          'MULTI_WAIT_CHOSEN_GAP'))

        def test_multi_pair_must_be_stable_for_dwell(self):
            pair = [person(0.30,width=0.12),person(0.60,width=0.12)]
            for _ in range(MULTI_TRIGGER_FRAMES - 1):
                self.feed(pair)
            self.assertFalse(self.c.multi_mode)
            self.feed([])
            self.assertFalse(self.c.multi_mode)
            for _ in range(MULTI_TRIGGER_FRAMES):
                self.feed(pair)
            self.assertTrue(self.c.multi_mode)

        def test_multi_short_single_box_flicker_keeps_direction(self):
            self.multi_turning()
            before = self.c.direction
            for _ in range(3):
                out = self.feed([person(0.49,width=0.10)])
                self.assertEqual(out[0], 0.0)
                self.assertGreater(out[1], 0.0)
            self.assertEqual(self.c.direction, before)
            for _ in range(4):
                out = self.feed([person(0.10,width=0.10),
                                 person(0.49,width=0.10)])
            self.assertEqual(self.c.direction, before)
            self.assertGreater(out[1], 0.0)
            self.assertEqual(out[2], 'MULTI_TURN_AWAY_RIGHT')

        def test_v17_reacquired_pair_resumes_committed_turn(self):
            self.multi_turning()
            prior_direction = self.c.direction
            prior_budget = self.c.active_turn_seconds
            # Loss beyond 0.65s must stop. Reacquire requires fresh two boxes.
            for _ in range(12):
                out = self.feed([person(0.48,width=0.10)])
            self.assertEqual(out[:2], (0.0,0.0))
            pair = [person(0.10,width=0.10),person(0.48,width=0.10)]
            out = self.feed(pair)
            self.assertEqual(out[:2],(0.0,0.0))
            out = self.feed(pair)
            self.assertEqual(out[2], 'MULTI_REACQUIRED_TURN_READY_STOP')
            out = self.feed(pair)
            self.assertEqual(out[2], 'MULTI_TURN_AWAY_RIGHT')
            self.assertGreater(out[1],0.0)
            self.assertEqual(self.c.direction,prior_direction)
            self.assertGreaterEqual(self.c.active_turn_seconds,prior_budget)

        def test_v17_actual_log_style_oscillating_one_two_keeps_turning(self):
            self.multi_turning()
            pair = [person(0.10,width=0.10), person(0.48,width=0.10)]
            single = [person(0.48,width=0.10)]
            turning = 0
            for k in range(65):
                boxes = pair if k % 5 in (0,1,2) else single
                out = self.feed(boxes)
                self.assertEqual(out[0],0.0)
                if out[1] > 0.0: turning += 1
            self.assertGreater(turning, 20)
            self.assertEqual(self.c.direction,1)
            self.assertLessEqual(self.c.active_turn_seconds, MAX_TURN_SECONDS+0.1)

        def test_v17_closed_gap_still_stops_until_fresh_recovery(self):
            self.multi_turning()
            pair = [person(0.10,width=0.1), person(0.48,width=0.1)]
            # Choose blocked right side by wide box occupying right half.
            blocked = [person(0.10,width=0.10), person(0.78,width=0.34)]
            for _ in range(4):
                out = self.feed(blocked)
            self.assertEqual(out[:2],(0.0,0.0))
            self.assertIn('GAP',out[2])
            out=self.feed(pair)
            self.assertEqual(out[:2],(0.0,0.0))
            out=self.feed(pair)
            self.assertEqual(out[:2],(0.0,0.0))
            out=self.feed(pair)
            self.assertEqual(out[2], 'MULTI_GAP_RECOVERED_TURN_READY_STOP')
            out=self.feed(pair)
            self.assertGreater(out[1],0.0)

        def test_v17_missing_person_does_not_authorize_forward(self):
            self.multi_turning()
            for k in range(45):
                boxes = [person(0.48,width=0.1)] if k%3 else []
                out = self.feed(boxes)
                self.assertEqual(out[0],0.0)
            self.assertNotEqual(self.c.phase,'MULTI_EXIT')

        def test_multi_no_turn_during_long_missing_box(self):
            self.multi_turning()
            for _ in range(10):
                out = self.feed([person(0.48,width=0.10)])
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(out[2], 'MULTI_HOLD_WAIT_BOTH_PEOPLE')
            for _ in range(20):
                out = self.feed([])
                self.assertEqual(out[:2], (0.0, 0.0))
            self.assertTrue(self.c.multi_mode)

        def test_multi_dropouts_dont_count_toward_clearance(self):
            self.multi_turning()
            clear=[person(0.08,width=0.08),person(0.19,width=0.08)]
            for _ in range(3):
                self.assertEqual(self.feed(clear)[0], 0.0)
            for _ in range(4):
                self.assertEqual(self.feed([])[:2], (0.0, 0.0))
            out = self.feed(clear)
            self.assertEqual(out[:2], (0.0, 0.0))
            for _ in range(12):
                out = self.feed(clear)
            self.assertEqual(out[:2], (FORWARD, 0.0))

        def test_multi_empty_frame_never_proves_safe(self):
            self.multi_turning()
            for _ in range(25):
                out = self.feed([])
                self.assertEqual(out[:2],(0.0,0.0))
            self.assertNotEqual(self.c.phase,'MULTI_EXIT')

        def test_multi_dropout_recovers_same_turn_direction(self):
            self.multi_turning()
            self.feed([])
            for _ in range(12):
                out = self.feed([person(0.10,width=0.10),person(0.48,width=0.10)])
            self.assertEqual(self.c.direction,1)
            self.assertGreater(out[1],0)

        def test_multi_turn_time_budget_is_bounded(self):
            pair = [person(0.30,width=0.12),person(0.60,width=0.12)]
            self.multi_turning(pair)
            for _ in range(100):
                out = self.feed(pair)
            self.assertEqual(out[:2],(0.0,0.0))
            self.assertEqual(out[2],'MULTI_TURN_LIMIT_WAIT')
            self.assertGreaterEqual(self.c.active_turn_seconds, MAX_TURN_SECONDS)
            for _ in range(20):
                self.assertEqual(self.feed(pair)[:2],(0.0,0.0))

        def test_multi_two_different_edges_not_proof_of_clearance(self):
            self.multi_turning()
            for _ in range(20):
                out=self.feed([person(0.08,width=0.08),person(0.92,width=0.08)])
            self.assertEqual(out[:2],(0.0,0.0))
            self.assertNotEqual(self.c.phase,'MULTI_EXIT')

        def test_multi_both_people_must_remain_visible_through_clearance(self):
            self.multi_turning()
            clear=[person(0.08,width=0.08),person(0.19,width=0.08)]
            for _ in range(5):
                out=self.feed(clear)
            self.assertEqual(out[0],0.0)
            out=self.feed([clear[0]])
            self.assertEqual(out[:2],(0.0,0.0))
            # Old, positively observed two-person side frames may contribute
            # to the 0.5-second proof window, but the missing frame itself
            # cannot authorize movement. It takes fresh paired observations.
            out = self.feed(clear)
            self.assertEqual(out[0], 0.0)
            for _ in range(10):
                out = self.feed(clear)
            self.assertEqual(out[:2], (FORWARD, 0.0))

        def test_overlapping_duplicate_boxes_dont_trigger_multi(self):
            boxes=[person(0.40,width=0.22),person(0.43,width=0.22)]
            for _ in range(15):
                self.feed(boxes)
            self.assertFalse(self.c.multi_mode)

        def test_multi_new_center_during_exit_stops_before_turning(self):
            self.multi_turning()
            clear=[person(0.08,width=0.08),person(0.19,width=0.08)]
            for _ in range(10): self.feed(clear)
            self.assertEqual(self.c.phase,'MULTI_EXIT')
            out=self.feed([person(0.5,width=0.10)])
            self.assertEqual(out[:2],(0.0,0.0))
            self.assertEqual(out[2],'MULTI_PERSON_REENTRY_STOP')
            self.assertEqual(self.feed([person(0.5,width=0.10)])[:2],(0.0,0.0))

        def test_wait_camera(self):
            self.assertEqual(self.c.step(self.now)[:2], (0.0,0.0))

        def test_startup_then_straight(self):
            for _ in range(4):
                self.assertEqual(self.feed()[:2], (0.0,0.0))
            self.assertEqual(self.feed()[:2], (FORWARD,0.0))

        def test_first_person_stops_immediately(self):
            for _ in range(5): self.feed()
            self.assertEqual(self.feed([person()])[:2], (0.0,0.0))

        def test_person_left_turn_right(self):
            self.assertGreater(self.turning()[1], 0)

        def test_person_right_turn_left(self):
            self.assertLess(self.turning(0.6)[1], 0)

        def test_center_nonzero(self):
            self.assertNotEqual(self.turning(0.5)[1], 0)

        def test_full_right_sequence(self):
            self.exit_move()
            for _ in range(35): out = self.feed([person(0.14)])
            self.assertEqual(out[:2], (FORWARD,0.0))
            self.assertEqual(out[2], 'CONTINUE_STRAIGHT')

        def test_full_left_sequence(self):
            self.exit_move(False)
            for _ in range(35): out = self.feed([person(0.86)])
            self.assertEqual(out[2], 'CONTINUE_STRAIGHT')

        def test_exit_does_not_use_turn_deadline(self):
            self.turning()
            for _ in range(40): self.feed([person(0.4)])
            for x in (0.35,0.3,0.25,0.2,0.14): self.feed([person(x)])
            for _ in range(7): self.feed([person(0.14)])
            self.assertEqual(self.c.phase, 'EXIT')
            for _ in range(10): self.feed([person(0.14)])
            self.assertEqual(self.c.phase, 'EXIT')

        def test_no_forward_while_turning(self):
            for _ in range(20):
                self.assertEqual(self.feed([person()])[0], 0)

        def test_split_and_merge(self):
            self.turning()
            for boxes in ([person(0.35,width=0.12),person(0.45,width=0.12)],
                          [person(0.4)], [person(0.4),person(0.4)]):
                out = self.feed(boxes)
                self.assertGreater(out[1], 0)
                self.assertEqual(out[0], 0)

        def test_unrelated_person_cannot_replace_lost_person(self):
            self.turning()
            out = self.feed([person(0.86)])
            self.assertEqual(out[:2], (0.0,0.0))
            self.assertEqual(out[2], 'TRACK_UNSTABLE_HOLD')
            for _ in range(2): out = self.feed([person(0.86)])
            self.assertIn('RECONFIRM',out[2])

        def test_one_of_multiple_encountered_people_disappears(self):
            # Once two independent people were confirmed, losing one must
            # hold rather than treating the remaining box as a new target.
            for _ in range(20): self.feed([person(0.27,width=0.12),person(0.48,width=0.12)])
            self.assertTrue(self.c.multi_mode)
            for _ in range(10): out = self.feed([person(0.27,width=0.12)])
            self.assertEqual(out[:2], (0.0,0.0))
            self.assertTrue(self.c.multi_mode)

        def test_person_lost_during_turn(self):
            self.turning()
            self.assertEqual(self.feed()[:2], (0.0,0.0))
            self.assertEqual(self.feed()[:2], (0.0,0.0))

        def test_person_lost_after_exit_continues(self):
            self.exit_move()
            started = self.c.exit_started
            self.assertEqual(self.feed()[:2], (FORWARD,0.0))
            for _ in range(35): out = self.feed()
            self.assertEqual(out[:2], (FORWARD,0.0))
            self.assertEqual(out[2], 'CONTINUE_STRAIGHT')
            self.assertEqual(self.c.exit_started, started)

        def test_side_detection_flicker_does_not_stop_cruise(self):
            self.exit_move()
            started = self.c.exit_started
            for i in range(35):
                out = self.feed([person(0.14)] if i % 2 else [])
            self.assertEqual(self.c.exit_started, started)
            self.assertEqual(out[:2], (FORWARD,0.0))
            self.assertEqual(out[2], 'CONTINUE_STRAIGHT')

        def test_camera_loss_during_empty_departure_stops(self):
            self.exit_move()
            self.feed()
            self.assertEqual(self.c.step(self.now+0.51)[:2], (0.0,0.0))
            self.assertIn('CAMERA_TIMEOUT', self.c.command[2])

        def test_person_lost_during_recheck_never_starts_departure(self):
            self.turning()
            for x in (0.35,0.3,0.25,0.2,0.14): self.feed([person(x)])
            self.assertEqual(self.c.phase, 'CHECK_EXIT')
            out = self.feed()
            self.assertEqual(out[:2], (0.0,0.0))
            self.assertIsNone(self.c.exit_started)

        def test_person_returns_after_absence_in_departure(self):
            self.exit_move()
            self.feed()
            self.assertEqual(self.feed([person(0.5)])[:2], (0.0,0.0))

        def test_person_reenters_during_exit(self):
            self.exit_move()
            out = self.feed([person(0.2)])
            self.assertEqual(out[:2], (0.0,0.0))
            self.assertEqual(out[2], 'PERSON_IN_PATH_STOP')

        def test_new_person_blocks_exit(self):
            self.exit_move()
            out = self.feed([person(0.14),person(0.5)])
            self.assertEqual(out[:2], (0.0,0.0))

        def test_clear_check_duplicate_frames(self):
            self.turning()
            for x in (0.35,0.3,0.25,0.2,0.14): self.feed([person(x)])
            for _ in range(10):
                self.c.receive(self.last,self.now)
                self.assertEqual(self.c.step(self.now)[:2], (0.0,0.0))
            self.assertEqual(self.c.clear_count,1)

        def test_clear_check_reentry_restarts_confirmation(self):
            self.turning()
            for x in (0.35,0.3,0.25,0.2,0.14): self.feed([person(x)])
            self.feed([person(0.2)])
            self.assertEqual(self.c.phase,'TURN')
            self.assertEqual(self.c.clear_count,0)

        def test_wrong_side_never_resumes(self):
            self.turning()
            for x in (0.5,0.6,0.7,0.8,0.86): out=self.feed([person(x)])
            self.assertEqual(out[:2], (0.0,0.0))
            self.assertNotEqual(self.c.phase,'EXIT')

        def test_lower_confidence_can_turn(self):
            for _ in range(9): out=self.feed([person(0.4,confidence=0.45)])
            self.assertGreater(out[1],0)

        def test_large_box_can_turn_if_gap_available(self):
            for _ in range(9): out=self.feed([person(0.35,width=0.45)])
            self.assertGreater(out[1],0)

        def test_blocked_sides_stop(self):
            for _ in range(9): out=self.feed([person(0.27,width=0.3),person(0.73,width=0.3)])
            self.assertEqual(out[:2],(0.0,0.0))
            self.assertIn('GAP',out[2])

        def test_blocked_gap_rechecks_and_recovers(self):
            # A blocked image must remain stopped, not permanently latch.
            # Single large box exercises unchanged V14 WAIT_GAP behavior.
            # Two independent people instead use the safer MULTI_WAIT_GAP.
            blocked = [person(0.5,width=0.96)]
            for _ in range(30): out = self.feed(blocked)
            self.assertEqual(self.c.phase, 'WAIT_GAP')
            self.assertIsNone(self.c.halt_reason)
            self.assertEqual(out[:2], (0.0, 0.0))
            # Stable opening permits a new confirmation and turn.
            for _ in range(12): out = self.feed([person(0.4)])
            self.assertEqual(self.c.phase, 'TURN')
            self.assertNotEqual(out[1], 0.0)

        def test_single_missing_detection_stops_then_recovers(self):
            self.turning()
            out = self.feed()
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(out[2], 'WAIT_PERSON_REDETECTION')
            self.assertIsNone(self.c.halt_reason)
            out = self.feed([person(0.4)])
            self.assertEqual(self.c.phase, 'TURN')
            self.assertNotEqual(out[1], 0.0)

        def test_recheck_dropout_pauses_confirmation_cleanly(self):
            self.turning()
            for x in (0.35, 0.3, 0.25, 0.2, 0.14):
                self.feed([person(x)])
            self.assertEqual(self.c.phase, 'CHECK_EXIT')
            out = self.feed()
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'CHECK_EXIT')
            for _ in range(8):
                out = self.feed([person(0.14)])
            self.assertEqual(self.c.phase, 'EXIT')
            self.assertEqual(out[:2], (FORWARD, 0.0))

        def test_short_dropout_does_not_discard_observed_side_evidence(self):
            self.turning()
            for x in (0.35, 0.30, 0.25, 0.20, 0.14):
                self.feed([person(x)])
            self.assertEqual(self.c.phase, 'CHECK_EXIT')
            for _ in range(3):
                self.assertEqual(self.feed([person(0.14)])[0], 0.0)
            previous = self.c.clear_valid_seconds
            out = self.feed()
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'CHECK_EXIT')
            self.assertEqual(self.c.clear_valid_seconds, previous)
            for _ in range(8):
                out = self.feed([person(0.14)])
            self.assertEqual(self.c.phase, 'EXIT')
            self.assertEqual(out[:2], (FORWARD, 0.0))

        def test_alternating_side_and_missing_frames_can_finish_after_positive_proof(self):
            self.turning()
            for x in (0.35, 0.30, 0.25, 0.20, 0.14):
                self.feed([person(x)])
            self.assertEqual(self.c.phase, 'CHECK_EXIT')
            output = None
            for i in range(27):
                output = self.feed(() if i % 3 == 2 else [person(0.14)])
                if i % 3 == 2:
                    self.assertEqual(output[0], 0.0)
                if self.c.phase == 'EXIT':
                    break
            self.assertEqual(self.c.phase, 'EXIT')
            self.assertEqual(output[:2], (FORWARD, 0.0))

        def test_missing_frames_alone_cannot_certify_clearance(self):
            self.turning()
            for x in (0.35, 0.30, 0.25, 0.20, 0.14):
                self.feed([person(x)])
            for i in range(12):
                out = self.feed(() if i % 2 == 0 else [person(0.14)])
                self.assertEqual(out[0], 0.0)
            self.assertNotEqual(self.c.phase, 'EXIT')
            for _ in range(10):
                out = self.feed()
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'WAIT_TARGET')

        def test_center_reentry_cancels_accumulated_clearance(self):
            self.turning()
            for x in (0.35, 0.30, 0.25, 0.20, 0.14):
                self.feed([person(x)])
            for _ in range(4):
                self.feed([person(0.14)])
            self.assertGreater(self.c.clear_valid_seconds, 0.0)
            out = self.feed([person(0.4)])
            self.assertEqual(out[0], 0.0)
            self.assertIn(self.c.phase, ('TURN', 'CONFIRM', 'CHECK_EXIT'))
            self.assertIsNone(self.c.clear_started)
            for _ in range(2):
                out = self.feed([person(0.14)])
                self.assertEqual(out[0], 0.0)
            self.assertNotEqual(self.c.phase, 'EXIT')

        def test_persistent_loss_still_fails_safe(self):
            self.turning()
            for _ in range(10): out = self.feed()
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertIn('RECONFIRM', out[2])
            self.assertEqual(self.c.phase, 'WAIT_TARGET')
            self.assertIsNone(self.c.halt_reason)

        def test_splitting_boxes_no_longer_latches_reboot(self):
            self.turning()
            # Observe same pattern as live logs: 1 -> 3 -> 1, different geometry.
            self.feed([person(0.35,width=0.10), person(0.47,width=0.10),
                       person(0.58,width=0.10)])
            out = self.feed([person(0.58,width=0.16)])
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertIsNone(self.c.halt_reason)
            self.assertIn(self.c.phase, ('CONFIRM', 'TURN'))
            for _ in range(12):
                out = self.feed([person(0.58,width=0.16)])
            self.assertIsNone(self.c.halt_reason)
            self.assertNotEqual(out[2], 'ENCOUNTERED_PERSON_LOST_STOP_RESTART_TO_RETRY')

        def test_recovery_from_tracking_mismatch_requires_reconfirmation(self):
            self.turning()
            # An unmatchable centered person must stop instantly, not keep moving.
            out = self.feed([person(0.62,width=0.12)])
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'TURN')
            self.assertEqual(out[2], 'TRACK_UNSTABLE_HOLD')
            self.assertIsNone(self.c.halt_reason)
            self.feed([person(0.62,width=0.12)])
            self.feed([person(0.62,width=0.12)])
            self.assertEqual(self.c.phase, 'CONFIRM')
            out = self.feed([person(0.62,width=0.12)])
            self.assertEqual(out[0], 0.0)

        def test_long_loss_waits_for_positive_detection_before_recovery(self):
            self.turning()
            for _ in range(12):
                out = self.feed()
            self.assertEqual(self.c.phase, 'WAIT_TARGET')
            self.assertEqual(out[:2], (0.0,0.0))
            for _ in range(20):
                out = self.feed()
            self.assertEqual(out[:2], (0.0,0.0))
            self.assertIsNone(self.c.halt_reason)
            out = self.feed([person(0.4)])
            self.assertEqual(out[:2], (0.0,0.0))
            self.assertEqual(self.c.phase, 'CONFIRM')

        def test_new_outside_box_after_loss_cannot_resume_forward(self):
            self.turning()
            out = self.feed([person(0.85,width=0.12)])
            self.assertEqual(out[:2], (0.0,0.0))
            self.assertEqual(self.c.phase, 'TURN')
            self.assertEqual(out[2], 'TRACK_UNSTABLE_HOLD')
            for _ in range(15):
                out = self.feed([person(0.85,width=0.12)])
            self.assertEqual(out[:2], (0.0,0.0))
            self.assertIsNone(self.c.exit_started)

        def test_repeated_box_changes_cannot_extend_turn_deadline(self):
            self.turning()
            for i in range(80):
                out = self.feed([person(0.4 if i % 2 else 0.61,width=0.1)])
                self.assertEqual(out[0], 0.0)
            self.assertLessEqual(self.c.active_turn_seconds, MAX_TURN_SECONDS + 0.1)
            self.assertIsNone(self.c.halt_reason)
            # Frequent box changes cannot allow forward into a centered person
            # or reset the accumulated physical-turn budget.

        def test_single_tracking_glitch_holds_without_restarting_confirm(self):
            self.turning()
            old_started = self.c.turn_started
            used = self.c.active_turn_seconds
            out = self.feed([person(0.63,width=0.1)])
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(out[2], 'TRACK_UNSTABLE_HOLD')
            self.assertEqual(self.c.phase, 'TURN')
            self.assertEqual(self.c.turn_started, old_started)
            out = self.feed([person(0.4)])
            self.assertGreater(out[1], 0.0)
            self.assertEqual(self.c.phase, 'TURN')
            self.assertGreaterEqual(self.c.active_turn_seconds, used)

        def test_repeated_one_two_one_boxes_do_not_restart_turn(self):
            self.turning()
            first = self.c.turn_started
            for _ in range(12):
                out = self.feed([person(0.4), person(0.66,width=0.12)])
                self.assertEqual(out[:2], (0.0, 0.0))
                self.assertEqual(out[2], 'TRACK_UNSTABLE_HOLD')
                out = self.feed([person(0.4)])
                self.assertGreater(out[1], 0.0)
            self.assertEqual(self.c.turn_started, first)
            self.assertIsNone(self.c.halt_reason)

        def test_tracking_change_during_exit_check_clears_old_proof(self):
            self.turning()
            for x in (0.35,0.30,0.25,0.20,0.14):
                self.feed([person(x)])
            self.assertEqual(self.c.phase, 'CHECK_EXIT')
            for _ in range(3): self.feed([person(0.14)])
            self.assertGreater(self.c.clear_valid_seconds, 0.0)
            out = self.feed([person(0.14), person(0.62,width=0.12)])
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(out[2], 'TRACK_UNSTABLE_HOLD')
            self.assertEqual(self.c.clear_count, 0)
            self.assertEqual(self.c.clear_valid_seconds, 0.0)
            self.assertNotEqual(self.c.phase, 'EXIT')

        def test_turn_limit_clearance_dropout_needs_positive_evidence(self):
            for _ in range(80): self.feed([person(0.4)])
            self.assertEqual(self.c.phase, 'TURN_LIMIT_WAIT')
            for x in (0.35,0.30,0.25,0.2,0.14): self.feed([person(x)])
            self.assertEqual(self.c.phase, 'TURN_LIMIT_WAIT')
            for _ in range(2): self.feed([person(0.14)])
            self.assertGreaterEqual(self.c.clear_count, 1)
            self.feed()
            self.assertEqual(self.c.phase, 'TURN_LIMIT_WAIT')
            for _ in range(3): self.feed([person(0.14)])
            self.assertNotEqual(self.c.phase, 'EXIT')
            for _ in range(8): out = self.feed([person(0.14)])
            self.assertEqual(self.c.phase, 'EXIT')
            self.assertEqual(out[:2], (FORWARD, 0.0))

        def test_budget_exhaustion_never_resumes_on_empty_frames(self):
            for _ in range(80): self.feed([person(0.4)])
            self.assertEqual(self.c.phase, 'TURN_LIMIT_WAIT')
            for _ in range(30):
                out = self.feed()
                self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'TURN_LIMIT_WAIT')
            self.assertIsNone(self.c.exit_started)

        def test_confirm_timeout_waits_stopped_not_latched(self):
            for _ in range(5): self.feed()
            self.feed([person(0.4)])
            self.assertEqual(self.c.phase, 'CONFIRM')
            # Force a confirmation deadline with a FRESH camera frame, without
            # simultaneously simulating camera failure.
            self.c.encountered = self.now - CONFIRM_TIMEOUT - 0.01
            out = self.c.step(self.now)
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(out[2], 'UNCONFIRMED_PERSON_WAIT_FOR_RECONFIRM')
            self.assertEqual(self.c.phase, 'WAIT_TARGET')
            self.assertIsNone(self.c.halt_reason)
            out = self.feed([person(0.4)])
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'CONFIRM')
            for _ in range(8): out = self.feed([person(0.4)])
            self.assertEqual(out[0], 0.0)
            self.assertIsNone(self.c.halt_reason)

        def test_camera_failure_still_latches_emergency_stop(self):
            self.turning()
            out = self.c.step(self.now + FRAME_TIMEOUT + 0.01)
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'HALTED')
            self.assertIn('CAMERA_TIMEOUT_STOP', out[2])

        def test_turn_timeout(self):
            for _ in range(80): out=self.feed([person()])
            self.assertEqual(out[:2],(0.0,0.0))
            self.assertIn('TURN_LIMIT_WAIT',out[2])
            self.assertEqual(self.c.phase, 'TURN_LIMIT_WAIT')
            self.assertIsNone(self.c.halt_reason)

        def test_log_only_does_not_expire_a_fake_turn(self):
            # A stationary camera cannot rotate the person out of the path.
            self.c = Controller(enforce_turn_timeout=False)
            for _ in range(200):
                out = self.feed([person(0.4)])
            self.assertEqual(self.c.phase, 'TURN')
            self.assertTrue(out[2].startswith('TURN_AWAY_'))
            self.assertIsNone(self.c.halt_reason)

        def test_missing_frames_do_not_use_up_turn_budget(self):
            self.turning()
            starting = self.c.active_turn_seconds
            for _ in range(30):
                out = self.feed()
            self.assertEqual(self.c.phase, 'WAIT_TARGET')
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertLess(self.c.active_turn_seconds - starting, 0.25)
            self.assertIsNone(self.c.halt_reason)

        def test_turn_budget_exhaustion_does_not_restart(self):
            for _ in range(80):
                out = self.feed([person(0.4)])
            self.assertEqual(self.c.phase, 'TURN_LIMIT_WAIT')
            self.assertEqual(out[:2], (0.0,0.0))
            for _ in range(40):
                out = self.feed([person(0.4)])
            self.assertEqual(out[:2], (0.0,0.0))
            self.assertIsNone(self.c.halt_reason)
            self.assertIsNone(self.c.exit_started)

        def test_turn_budget_wait_refuses_missing_person_or_wrong_side(self):
            for _ in range(80):
                self.feed([person(0.4)])
            for _ in range(10):
                out = self.feed()
            self.assertEqual(out[:2], (0.0,0.0))
            for _ in range(10):
                out = self.feed([person(0.86)])
            self.assertEqual(out[:2], (0.0,0.0))
            self.assertIsNone(self.c.exit_started)

        def test_turn_limit_wait_can_confirm_continuous_target_outside(self):
            for _ in range(80):
                self.feed([person(0.4)])
            self.assertEqual(self.c.phase, 'TURN_LIMIT_WAIT')
            # Same tracked person moves progressively to expected image-left
            # side. It must remain visible outside the corridor for 0.5s.
            for x in (0.36,0.32,0.28,0.24,0.20,0.16,0.14):
                out = self.feed([person(x)])
                self.assertEqual(out[0], 0.0)
            for _ in range(8):
                out = self.feed([person(0.14)])
            self.assertEqual(self.c.phase, 'EXIT')
            self.assertEqual(out[:2], (FORWARD, 0.0))

        def test_straight_keeps_going(self):
            for _ in range(1000): out=self.feed()
            self.assertEqual(out[:2],(FORWARD,0.0))
            self.assertEqual(out[2],'DRIVE_STRAIGHT')

        def test_second_avoidance_resets_previous_turn(self):
            self.exit_move()
            for _ in range(100): self.feed()
            out = self.feed([person(0.6)])
            self.assertEqual(out[:2], (0.0,0.0))
            self.assertIsNone(self.c.turn_started)
            self.assertEqual(self.c.direction, 0)
            for _ in range(9): out = self.feed([person(0.6)])
            self.assertLess(out[1], 0)
            self.assertEqual(out[0], 0)

        def test_reentry_stops_then_replans_without_restart(self):
            self.exit_move()
            self.assertEqual(self.feed([person(0.4)])[:2],(0.0,0.0))
            for _ in range(9): out=self.feed([person(0.4)])
            self.assertGreater(out[1],0)
            self.assertEqual(out[0],0)

        def test_long_continuation_still_times_out_camera(self):
            self.exit_move()
            for _ in range(1000): out=self.feed()
            self.assertEqual(out[:2],(FORWARD,0.0))
            self.assertEqual(self.c.step(self.now+0.51)[:2],(0.0,0.0))

        def test_stale_stops_in_every_motion_phase(self):
            for phase in ('STRAIGHT','TURN','EXIT'):
                self.setUp()
                if phase=='STRAIGHT':
                    for _ in range(5): self.feed()
                elif phase=='TURN': self.turning()
                else: self.exit_move()
                self.assertEqual(self.c.step(self.now+0.51)[:2],(0.0,0.0))
                self.assertEqual(self.feed([person(0.14)])[:2],(0.0,0.0))

        def test_session_restart_stops(self):
            self.turning()
            self.assertEqual(self.feed([person()],session_id='new')[:2],(0.0,0.0))

        def test_invalid_data(self):
            for raw in ('null','broken','{}','[]'):
                c=Controller();c.receive(raw,self.now)
                self.assertEqual(c.step(self.now)[:2],(0.0,0.0))
                self.assertIsNotNone(c.halt_reason)

        def test_inference_disabled(self):
            self.turning()
            self.assertEqual(self.feed(inference_enabled=False)[:2],(0.0,0.0))

        def test_nonfinite_box(self):
            b=person();b['xyxy_px'][0]=float('nan')
            self.assertEqual(self.feed([b])[:2],(0.0,0.0))
            self.assertIsNotNone(self.c.halt_reason)

        def test_submillisecond_timestamp_rounding_does_not_latch_stop(self):
            c = Controller()
            now = 101.67999999999999  # float under-represents 101.68
            stamp = 101680000000  # nanosecond stamp converts to 101.68
            obs = {'schema':'ugv.camera.observation.v1','inference_enabled':True,
                   'capture_received_monotonic_ns':stamp,
                   'sequence':1,'session_id':'test',
                   'image':{'width':1000,'height':1000},'detections':[]}
            c.receive(json.dumps(obs),now)
            out = c.step(now)
            self.assertIsNone(c.halt_reason)
            self.assertEqual(out[2], 'CHECK_FRESH_CAMERA')

        def test_large_future_timestamp_is_rejected(self):
            c = Controller()
            now=100.0
            obs = {'schema':'ugv.camera.observation.v1','inference_enabled':True,
                   'capture_received_monotonic_ns':int((now+0.02)*1e9),
                   'sequence':1,'session_id':'test',
                   'image':{'width':1000,'height':1000},'detections':[]}
            c.receive(json.dumps(obs),now)
            self.assertEqual(c.phase,'HALTED')

        def test_side_check_accepts_fresh_four_hz_camera(self):
            # Previously a fixed 0.16s maximum gap prevented departure forever
            # when a fresh camera delivered detections every 0.25 seconds.
            self.turning()
            for x in (0.35, 0.30, 0.25, 0.20, 0.14):
                self.now += 0.15  # feed() adds another 0.10s
                self.feed([person(x)])
            for _ in range(16):
                self.now += 0.15
                out = self.feed([person(0.14)])
                if self.c.phase == 'EXIT':
                    break
            self.assertEqual(self.c.phase, 'EXIT')
            self.assertEqual(out[:2], (FORWARD, 0.0))

        def test_immediate_exit_reentry_preserves_turn_budget(self):
            self.exit_move()
            spent = self.c.active_turn_seconds
            self.assertGreater(spent, 0.0)
            out = self.feed([person(0.4)])
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'CONFIRM')
            self.assertAlmostEqual(self.c.active_turn_seconds, spent)
            self.assertIsNotNone(self.c.turn_started)

        def test_new_encounter_after_settled_exit_gets_budget(self):
            self.exit_move()
            for _ in range(35):
                self.feed()
            self.assertGreater(self.now - self.c.exit_started, EXIT_REENTRY_GUARD)
            self.feed([person(0.4)])
            self.assertEqual(self.c.phase, 'CONFIRM')
            self.assertEqual(self.c.active_turn_seconds, 0.0)
            self.assertIsNone(self.c.turn_started)

        def test_turn_budget_exhaustion_clears_old_exit_evidence(self):
            self.turning()
            for x in (0.35,0.30,0.25,0.20,0.14):
                self.feed([person(x)])
            for _ in range(3):
                self.feed([person(0.14)])
            self.assertGreater(self.c.clear_valid_seconds, 0)
            self.feed([person(0.22)])
            self.assertEqual(self.c.phase, 'TURN')
            self.c.active_turn_seconds = MAX_TURN_SECONDS
            self.feed([person(0.4)])
            self.assertEqual(self.c.phase, 'TURN_LIMIT_WAIT')
            self.assertEqual(self.c.clear_valid_seconds, 0.0)
            self.assertIsNone(self.c.clear_last_valid)
            self.assertEqual(self.c.clear_streak, 0)

        def test_unconfirmed_direction_never_claims_expected_side(self):
            self.c.direction = 0
            self.assertFalse(self.c.person_on_expected_side([Person(0.8,0.2,0.9,0.8,0.9,0.06)]))

        def test_wait_target_stays_stopped_without_operator_clear(self):
            self.turning()
            for _ in range(20):
                out = self.feed()
            self.assertEqual(self.c.phase, 'WAIT_TARGET')
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(out[2], 'WAIT_FOR_PERSON_RECONFIRM')

        def test_operator_rearm_rejected_when_person_visible(self):
            self.turning()
            for _ in range(10): self.feed()
            self.feed([person(0.5)])
            # Return to wait without people, then present a peripheral box.
            for _ in range(10): self.feed()
            self.c.people = [Person(0.82,0.2,0.96,0.9,0.9,0.1)]
            allowed, message = self.c.request_operator_rearm(self.now)
            self.assertFalse(allowed)
            self.assertIn('visible', message)

        def test_operator_rearm_requires_fresh_empty_frames(self):
            self.turning()
            for _ in range(10): self.feed()
            self.assertEqual(self.c.phase, 'WAIT_TARGET')
            allowed, _ = self.c.request_operator_rearm(self.now)
            self.assertTrue(allowed)
            self.assertEqual(self.c.command[:2], (0.0, 0.0))
            for _ in range(9):
                out = self.feed()
                self.assertEqual(out[:2], (0.0, 0.0))
            saw_resume = False
            for _ in range(3):
                out = self.feed()
                saw_resume = saw_resume or out[2] == 'OPERATOR_CONFIRMED_CLEAR_DRIVE'
            self.assertTrue(saw_resume)
            self.assertEqual(out[:2], (FORWARD, 0.0))
            self.assertAlmostEqual(self.c.active_turn_seconds, 0.0)

        def test_operator_rearm_cancels_on_any_person(self):
            self.turning()
            for _ in range(10): self.feed()
            allowed, _ = self.c.request_operator_rearm(self.now)
            self.assertTrue(allowed)
            for _ in range(4): self.feed()
            out = self.feed([person(0.9, width=0.1)])
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'WAIT_TARGET')
            for _ in range(15):
                out = self.feed()
                self.assertEqual(out[:2], (0.0, 0.0))

        def test_operator_rearm_rejected_when_not_waiting(self):
            for _ in range(10): self.feed()
            self.assertEqual(self.c.phase, 'STRAIGHT')
            allowed, _ = self.c.request_operator_rearm(self.now)
            self.assertFalse(allowed)
            self.assertEqual(self.c.phase, 'STRAIGHT')

        def test_operator_rearm_camera_timeout_stops(self):
            self.turning()
            for _ in range(10): self.feed()
            self.assertTrue(self.c.request_operator_rearm(self.now)[0])
            self.assertEqual(self.c.step(self.now + 0.6)[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'HALTED')

        def test_operator_rearm_cannot_override_fault(self):
            self.turning()
            for _ in range(10): self.feed()
            self.c.halt('TEST_CAMERA_STOP')
            allowed, _ = self.c.request_operator_rearm(self.now)
            self.assertFalse(allowed)
            self.assertEqual(self.c.phase, 'HALTED')

        def prepare_side_loss(self):
            self.turning()
            for x in (0.35, 0.30, 0.25, 0.20, 0.14):
                self.feed([person(x)])
            self.assertEqual(self.c.phase, 'CHECK_EXIT')
            for _ in range(9):
                out = self.feed()
            self.assertEqual(self.c.phase, 'WAIT_TARGET')
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertIsNotNone(self.c.side_reacquire_since)

        def test_side_reacquisition_after_long_dropout_recovers_on_new_proof(self):
            self.prepare_side_loss()
            for _ in range(CLEAR_MIN_VALID_FRAMES - 1):
                out = self.feed([person(0.14)])
                self.assertEqual(out[:2], (0.0, 0.0))
                self.assertEqual(out[2], 'REACQUIRED_SIDE_CHECK_VISUAL_CLEAR')
            for _ in range(5):
                out = self.feed([person(0.14)])
                if self.c.phase == 'EXIT':
                    break
            self.assertEqual(out[:2], (FORWARD, 0.0))
            self.assertEqual(out[2], 'CONTINUE_STRAIGHT')
            self.assertAlmostEqual(self.c.clear_valid_seconds, 0.6, delta=0.25)

        def test_side_reacquire_preserves_old_turn_budget(self):
            self.prepare_side_loss()
            used = self.c.active_turn_seconds
            for _ in range(10):
                out = self.feed([person(0.14)])
            self.assertEqual(self.c.phase, 'EXIT')
            self.assertAlmostEqual(self.c.active_turn_seconds, used)

        def test_side_reacquire_does_not_autodrive_on_empty_camera(self):
            self.prepare_side_loss()
            for _ in range(60):
                out = self.feed()
                self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'WAIT_TARGET')

        def test_side_reacquire_requires_recent_evidence(self):
            self.prepare_side_loss()
            for _ in range(40):
                out = self.feed()
            for _ in range(15):
                out = self.feed([person(0.14)])
                self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'WAIT_TARGET')

        def test_unrelated_or_wrong_side_boxes_cannot_release_wait(self):
            self.prepare_side_loss()
            for _ in range(10):
                out = self.feed([person(0.94, width=0.10)])
                self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'WAIT_TARGET')

        def test_center_reentry_cancels_side_reacquisition(self):
            self.prepare_side_loss()
            out = self.feed([person(0.4)])
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'CONFIRM')
            self.assertIsNone(self.c.side_reacquire_since)

        def test_old_pre_loss_clear_frames_do_not_count(self):
            self.turning()
            for x in (0.35, 0.30, 0.25, 0.20, 0.14):
                self.feed([person(x)])
            for _ in range(3):
                self.feed([person(0.14)])
            self.assertGreater(self.c.clear_count, 0)
            for _ in range(9):
                self.feed()
            self.assertEqual(self.c.phase, 'WAIT_TARGET')
            self.assertEqual(self.c.clear_count, 0)
            for _ in range(3):
                out = self.feed([person(0.14)])
            self.assertEqual(self.c.phase, 'WAIT_TARGET')
            self.assertEqual(out[:2], (0.0, 0.0))

        def test_lost_center_only_never_qualifies_side_reacquire(self):
            self.turning()
            for _ in range(9):
                self.feed()
            self.assertEqual(self.c.phase, 'WAIT_TARGET')
            self.assertIsNone(self.c.side_reacquire_since)
            for _ in range(13):
                out = self.feed([person(0.14)])
                self.assertEqual(out[:2], (0.0, 0.0))

        def test_side_reacquire_camera_fault_latches_zero(self):
            self.prepare_side_loss()
            self.feed([person(0.14)])
            out = self.c.step(self.now + FRAME_TIMEOUT + 0.1)
            self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'HALTED')


        def test_v18_person_moves_to_left_before_turn_can_positive_verify(self):
            self.feed([person(0.35,width=0.12)])
            self.feed([person(0.27,width=0.12)])
            self.feed([person(0.20,width=0.12)])
            out = self.feed([person(0.14,width=0.12)])
            self.assertEqual(out[2], 'PERSON_MOVED_SIDE_VERIFY_STOP')
            self.assertEqual(out[:2], (0.0,0.0))
            states=[]
            for _ in range(13):
                out=self.feed([person(0.14,width=0.12)])
                states.append(out[2])
            self.assertIn('STATIONARY_PERSON_CLEARED_CONTINUE', states)
            self.assertEqual(out[:2], (FORWARD,0.0))
            self.assertEqual(self.c.active_turn_seconds,0.0)

        def test_v18_side_verify_missing_person_never_authorizes_forward(self):
            self.feed([person(0.35,width=0.12)])
            self.feed([person(0.27,width=0.12)])
            self.feed([person(0.20,width=0.12)])
            self.feed([person(0.14,width=0.12)])
            for _ in range(3): self.feed([person(0.14,width=0.12)])
            for _ in range(25):
                out=self.feed([])
                self.assertEqual(out[:2],(0.0,0.0))
            self.assertEqual(self.c.phase,'WAIT_TARGET')

        def test_v18_side_verify_center_reappears_stops(self):
            self.feed([person(0.35,width=0.12)])
            self.feed([person(0.27,width=0.12)])
            self.feed([person(0.20,width=0.12)])
            self.feed([person(0.14,width=0.12)])
            for _ in range(5): self.feed([person(0.14,width=0.12)])
            out=self.feed([person(0.35,width=0.12)])
            self.assertEqual(out[:2],(0.0,0.0))
            self.assertEqual(self.c.phase,'CONFIRM')
            self.assertEqual(self.c.clear_count,0)

        def test_v18_side_verify_requires_continuous_positive_frames(self):
            self.feed([person(0.35,width=0.12)])
            self.feed([person(0.27,width=0.12)])
            self.feed([person(0.20,width=0.12)])
            self.feed([person(0.14,width=0.12)])
            for i in range(45):
                out=self.feed([person(0.14,width=0.12)] if i%4!=0 else [])
                self.assertNotEqual(out[2],'STATIONARY_PERSON_CLEARED_CONTINUE')
            self.assertNotEqual(self.c.phase,'EXIT')

        def test_v18_multi_initial_blocked_gap_replans_only_before_turn(self):
            initial=[person(0.30,width=0.12),person(0.60,width=0.12)]
            self.c.begin_multi([Person(0.24,0.2,0.36,0.8,0.9,0.1),
                                Person(0.54,0.2,0.66,0.8,0.9,0.1)],
                               0.18, 0.28, self.now)
            self.assertFalse(self.c.multi_had_turn)
            self.assertEqual(self.c.direction,1)
            other_open=[person(0.42,width=0.08), person(0.80,width=0.12)]
            out=None
            for _ in range(3): out=self.feed(other_open)
            self.assertEqual(out[2],'MULTI_REPLAN_OPEN_SIDE_STOP')
            self.assertEqual(self.c.direction,-1)
            self.assertEqual(out[:2],(0.0,0.0))
            self.assertTrue(self.c.multi_replan_used)

        def test_v18_multi_still_stops_if_both_gaps_are_blocked(self):
            pair=[person(0.27,width=0.30),person(0.73,width=0.30)]
            self.c.begin_multi([Person(0.12,0.2,0.42,0.8,0.9,0.18),
                                Person(0.58,0.2,0.88,0.8,0.9,0.18)],
                               0.06,0.06,self.now)
            for _ in range(20):
                out=self.feed(pair)
                self.assertEqual(out[:2],(0.0,0.0))
            self.assertTrue(self.c.multi_mode)

        def test_v18_operator_rearm_cancel_resets_multi_mode(self):
            pair = [person(0.30,width=0.12),person(0.60,width=0.12)]
            self.multi_turning(pair)
            for _ in range(18): self.feed([])
            self.assertTrue(self.c.multi_mode)
            self.assertTrue(self.c.request_operator_rearm(self.now)[0])
            out=self.feed([person(0.4,width=0.10)])
            self.assertEqual(out[:2],(0.0,0.0))
            self.assertFalse(self.c.multi_mode)
            for _ in range(12): out=self.feed([person(0.4,width=0.10)])
            self.assertEqual(self.c.phase,'TURN')
            self.assertGreater(out[1],0.0)

        def test_v18_multi_direction_not_reversed_after_turn(self):
            self.multi_turning()
            saved=self.c.direction
            blocked=[person(0.40,width=0.08),person(0.80,width=0.12)]
            for _ in range(8): out=self.feed(blocked)
            self.assertEqual(self.c.direction,saved)
            self.assertNotEqual(out[2],'MULTI_REPLAN_OPEN_SIDE_STOP')
        def test_v19_gap_wait_tracks_person_moving_aside_before_turn(self):
            self.feed([person(0.4)])
            self.c.phase = 'WAIT_GAP'
            # The person walks aside while the opening is being rechecked.
            for x in (0.24, 0.14):
                out = self.feed([person(x)])
            for _ in range(15):
                out = self.feed([person(0.14)])
            self.assertEqual(out[:2], (FORWARD, 0.0))
            self.assertEqual(self.c.active_turn_seconds, 0.0)

        def test_v19_gap_wait_after_turn_requires_expected_side(self):
            self.turning()
            self.c.phase = 'WAIT_GAP'
            used = self.c.active_turn_seconds
            for x in (0.24, 0.14):
                out = self.feed([person(x)])
            for _ in range(15):
                out = self.feed([person(0.14)])
            self.assertEqual(out[:2], (FORWARD, 0.0))
            self.assertGreaterEqual(self.c.active_turn_seconds, used)

        def test_v19_gap_wait_never_clears_on_missing_or_unrelated_person(self):
            self.turning()
            self.c.phase = 'WAIT_GAP'
            for _ in range(15):
                self.assertEqual(self.feed()[:2], (0.0, 0.0))
            for _ in range(15):
                self.assertEqual(self.feed([person(0.1, width=0.08)])[:2],
                                 (0.0, 0.0))

        def test_v19_side_reacquire_cannot_forget_one_of_tracked_group(self):
            self.prepare_side_loss()
            # Two non-overlapping tracked boxes; only one returns.
            self.c.tracked_boxes = [Person(0.01,0.2,0.07,0.8,0.9,0.04),
                                    Person(0.14,0.2,0.22,0.8,0.9,0.05)]
            for _ in range(15):
                out = self.feed([person(0.18, width=0.08)])
                self.assertEqual(out[:2], (0.0, 0.0))
            self.assertEqual(self.c.phase, 'WAIT_TARGET')

        def test_v19_multi_activation_retains_turn_during_paused_gap(self):
            self.turning()
            self.c.phase = 'WAIT_GAP'
            saved_direction = self.c.direction
            used = self.c.active_turn_seconds
            pair = [Person(0.3,0.2,0.4,0.8,0.9,0.06),
                    Person(0.7,0.2,0.8,0.8,0.9,0.06)]
            self.c.begin_multi(pair, 0.4, 0.1, self.now)
            self.assertEqual(self.c.direction, saved_direction)
            self.assertTrue(self.c.multi_had_turn)
            self.assertEqual(self.c.active_turn_seconds, used)

        def test_v19_multi_replan_requires_uninterrupted_pair_frames(self):
            pair = [Person(0.24,0.2,0.36,0.8,0.9,0.1),
                    Person(0.54,0.2,0.66,0.8,0.9,0.1)]
            self.c.begin_multi(pair, 0.18, 0.28, self.now)
            blocked = [person(0.42,width=0.08),person(0.80,width=0.12)]
            self.feed(blocked)
            self.feed(blocked)
            self.assertEqual(self.c.multi_replan_count, 2)
            self.feed([])
            self.assertEqual(self.c.multi_replan_count, 0)
            self.assertFalse(self.c.multi_replan_used)

    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    if not result.wasSuccessful(): raise SystemExit(1)


if __name__ == '__main__':
    main()
