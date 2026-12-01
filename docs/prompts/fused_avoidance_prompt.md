# Task: Fused camera + ultrasonic continuous obstacle avoidance for our UGV

You are working in the `SDP_Camera` repo on branch `potential-additions`.

**Hardware**

- Jetson Orin Nano running ROS 2 Humble.
- Arducam IMX477 CSI camera.
- ESP32-S3 motor controller over USB serial, running the firmware in
  `firmware/bot_firmware_v4_lidar_only_test.ino`.
- Three HC-SR04 ultrasonic sensors.
- Parallax Motor Mount & Wheel Kit – Aluminum (#28962).

**Operating situation.** The robot's LiDAR is unplugged and its software is
not running. This code is the only thing driving the robot, and every
component is available to it. It runs on an indoor lab floor: a large
rectangular room with people, chairs, tables, stools and walls.

Start in plan mode.

## Context (re-read the files and confirm before coding)

### Repo code

- `camera_toolkit.py` + `ugv_camera/`: camera capture + YOLOv8 on CUDA.
  - Capture supports only the CSI camera (`nvarguscamerasrc` in
    `ugv_camera/core.py`) or a recorded video file (`--source-file`).
    `--flip` sets the image orientation.
  - With `--ros`, it publishes JSON `ugv.camera.observation.v1` on
    `/camera_observer/detections` (std_msgs/String, best-effort, depth 1).
  - Fields: `session_id`, `sequence`, `capture_received_monotonic_ns`,
    `image.width/height`, `inference_enabled`, and `detections[]` with
    `class_id`, `label`, `confidence`, `xyxy_px`, `center_normalized`,
    `area_fraction`, `track_id` (null unless `--track`).
  - The contract is in `docs/INTERFACES.md`.
- `person_avoid_demo_v9.py`: the current, most mature avoidance node. It is
  person-only and camera-only: stop, confirm, turn in place, recheck, then
  continue on the new heading. It has 51 passing `--self-test` tests. **Copy
  its style:** a pure-Python controller class separate from the ROS node,
  strict input validation, fail-safe-to-stop, `--self-test`, and
  `--publish-preview`.
- `camera_avoid_preview.py`: person + chair variant with `widest_gap()` and a
  `MIN_BOX_BOTTOM` ground-contact heuristic. Reuse its ideas.
- `camera_motor_bridge_usb_test.py`: Twist to serial `CMD v w` at 30 Hz.
  - **Commands:** subscribes to the `cmd_vel_topic` parameter (default
    `/cmd_vel`). It sends zero after 0.25 s without commands, clamps to
    0.08 m/s and 0.4 rad/s (the `max_linear_speed` / `max_angular_speed`
    parameters), never reverses (v<0 becomes 0), and latches on serial
    faults.
  - **Debug output:** with the `debug_serial:=true` parameter, it sends
    `DEBUG 1` to the firmware and republishes `DBG|T:...` lines on
    `/esp/motor_status` (std_msgs/String). It also logs every serial line,
    which is noisy.
  - **No synthetic odometry:** the bridge never estimates odometry from
    commands, and that rule must stay.
  - **`/esp/ultrasonic_raw`** (std_msgs/String):
    `T:<mcu_ms>|FRONT:<cm>|LEFT:<cm>|RIGHT:<cm>|BACK:<cm>|VALID_FRONT:<0|1>|VALID_LEFT:..|VALID_RIGHT:..|VALID_BACK:..`
    - It is built from per-sensor `US|ID:..|T:..|VALID:..|CM:..` firmware
      lines.
    - **Any sensor that isn't VALID is published as 400.0 with `VALID_x:0`,
      so a 400 alone means nothing.**
    - The bridge marks a sensor invalid after 0.8 s without a new sample, so
      a VALID=1 reading can be up to 0.8 s old.
    - It publishes only when the message text changes (about 10 Hz in
      practice), so silence means the microcontroller or bridge has stopped.
  - **`/tof/front/summary` and `/odom`:** parsers exist, but this firmware
    sends neither.

### Firmware (`firmware/bot_firmware_v4_lidar_only_test.ino`)

This file is a read-only reference. Read all of it and verify each point
below.

- **Commands.**
  - `CMD v w` enters MANUAL mode, and `CMD v 0 w 0` stops the motors
    immediately, with no ramp-down.
  - MANUAL commands expire after 500 ms (`CMD_TIMEOUT_MS`), so the ESP32
    stops the motors by itself if the Jetson or bridge dies.
  - Nonzero commands ramp up at 8 PWM per 20 ms.
- **Open-loop drive.** There is no encoder speed feedback.
  - Wheel PWM = 60 + (|wheel speed| / 0.6) × 140, out of 255, limited to
    200.
  - Within the bridge caps, every command lands at about PWM 60 to 80, close
    to the motors' breakaway point.
  - The wheel diameter (0.065 m), counts per revolution (15) and wheelbase
    (0.15 m) are placeholders that don't match the 6-inch wheels.
  - **So v and w are nominal command units, not measured speeds.** The real
    speed and turn rate must be measured.
  - The AUTO-mode "lowest PWM that reliably moves" floors (90 for driving,
    100 for spinning) are also placeholders.
- **Profile `JETSON_LIDAR_ONLY_TEST = true`.**
  - The firmware's ultrasonic safety veto is OFF for Jetson commands, and
    MODE AUTO is disabled. With the LiDAR gone, nothing except this node and
    the operator currently prevents collisions.
  - If the flag is set to false, the veto works like this:
    - forward motion is blocked when a fresh FRONT reading is ≤ 40 + 3 +
      50·v cm;
    - spinning in place (|v| < 0.02) is blocked if either fresh side is
      ≤ 25 cm;
    - turning while moving is blocked toward a fresh side ≤ 18 cm;
    - missing readings never block.
- **Sonar timing and filtering.**
  - Sensors are pinged in rotation, one every 60 ms, so each of FRONT, LEFT
    and RIGHT gets a new reading about every 180 ms.
  - Each reported value is the median of that sensor's last 3 readings. It
    needs at least 2 valid readings; with exactly 2, it reports the closer.
  - One `US|` line per sensor is sent every 100 ms. T is the ping time, so
    repeated lines for the same sample keep the same T.
  - BACK is disabled.
- **VALID:0 means "no echo", not just "fault".**
  - The echo wait times out at 25 ms (about 4.3 m). Open space beyond about
    4 m, soft surfaces and walls hit at a shallow angle all report VALID:0,
    and a disconnected sensor looks exactly the same.
  - Objects closer than 2 cm are reported as 2.0 and valid.
  - **In a large lab, VALID:0 on FRONT and on the sides will be common and
    usually means open space.**
- **Encoders.**
  - Only A-channel rising edges are counted, and the counts appear in
    `DBG|...|ENC:<left>/<right>|...` lines every 200 ms when DEBUG is on.
  - `EMIT_EXTRA_TELEMETRY = false`, so no ODOM lines are sent. The ODOM math
    also uses the placeholder geometry, so it would be wrong even if
    enabled.
- **DBG line fields:** `MODE`, `DOING` (for example `FORWARD`,
  `SPIN LEFT`, `BLOCKED BY VETO`), `WHY`, `F/L/R` (cm or `noecho`), `V`,
  `W`, `PWM:l/r`, `ENC:l/r`, `LIDAR_ONLY`, `SONAR_VETO`.
- **Turn-direction mismatch.**
  - Firmware `mixWheels()` treats positive w as a LEFT turn (ROS REP-103).
  - v9 and `person_follow_preview.py` say positive `angular.z` physically
    turns this robot RIGHT, and the user confirmed that on the robot.
  - The likely cause is either swapped left/right motor channels, or a
    mirrored or rotated camera image making "left" ambiguous in the earlier
    tests. The pre-flight orientation checks (Phase 4) settle it.
  - **Never hard-code the sign.** Define `turn_sign` as "the sign of
    `angular.z` that turns the robot physically LEFT", defaulting to -1 to
    match v9. Make every decision in physical terms (turn left / turn right)
    and convert at the output.
  - If the motors turn out to be swapped, the firmware's veto would check the
    wrong side while turning. Write in the docs that the swap must be fixed
    before the veto is re-enabled.
- **AUTO mode (`runAuto()`) as a reference design:** slow from 80 cm, spin
  at 50 cm with 10 cm hysteresis, push away from a side closer than 35 cm,
  and steer toward the more open side.

## Robot facts

Each value is tagged with its source:

- [FW] the firmware file;
- [SPEC] Parallax;
- [CAD];
- [HISTORICAL] older project reports;
- [INFERRED].

**Rule:** values tagged CAD, HISTORICAL or INFERRED may only be used to choose
conservative parameter defaults. Never use them as calibrated sensor
transforms. Do not block on unknowns: make them parameters and list them in
the final "Assumptions to verify on the robot" section.

**Footprint**

- Chassis shell about 45.9 cm wide × 46.6 cm long × 14.9 cm tall [CAD],
  excluding wheels, so the real footprint is larger.
- A 23.4 cm "chassis radius" in the CAD may mean the shell is roughly round.
  This is unverified.
- The 6-inch tires probably stick out past the shell sides.

**Drive**

- Two 12 V worm-drive gear motors [SPEC], differential drive.
- 6-inch (15.24 cm) pneumatic tires [SPEC], about 47.9 cm travel per wheel
  revolution.
- Encoders rated at 144 positions per wheel revolution [SPEC]. The firmware
  counts only A-channel rising edges, so expect roughly 36 counts per
  revolution [INFERRED]; this must be measured.
- About 100 rpm with no load [distributor figure], so a theoretical top speed
  of about 0.8 m/s.
- Worm drives usually stop quickly when power is cut; measure it.
- Track width is unknown.

**Ultrasonic**

- Three HC-SR04 sensors (FRONT, LEFT, RIGHT) on the faces of the shell
  [FW + CAD]; readings are distances from the shell face.
- LEFT and RIGHT face straight sideways [INFERRED].
- Mounted about 14 cm above the floor [HISTORICAL].
- BACK is disabled [FW]; the robot never reverses.
- About 15° beam; unreliable on soft or angled surfaces.
- **Diagonal blind spot** between the front beam and the sideways sensors.

**ToF.** None in this firmware [FW]: keep it disabled.

**Odometry.** Not sent [FW]. Encoder counts are available only through DBG
lines.

**Camera**

- Arducam IMX477 on CSI, confirmed. Ignore any references to a Logitech
  C210.
- Historically about 15 cm above the floor and tilted slightly upward
  [HISTORICAL].
- Current height and tilt are unknown, so camera-to-floor distance geometry
  stays disabled by default.

**Still to be measured** (list these in your final report):

- full footprint including how far the tires stick out;
- track width;
- encoder counts per wheel revolution;
- the actual speed and turn rate for given commands, and the slowest command
  that reliably moves the robot;
- stopping distance;
- sensor mounting angles and heights;
- camera height and tilt;
- the result of the orientation checks (turn direction, camera mirroring,
  sonar labels).

## Goal

Build a new ROS 2 node, `fused_avoid.py`, that fuses camera detections with
ultrasonic ranges for **continuous** avoidance in the lab. The robot should:

1. cruise;
2. slow down when something is ahead;
3. curve around the obstacle while still moving, not only stop and spin;
4. keep a side gap while passing;
5. return to its original heading only when heading data is available (it
   isn't by default; then it continues on the new heading, like v9);
6. repeat this indefinitely.

This is a supervised demonstration, not a certified safety system. The
success scenario is defined in Phase 4.

## Safety rules (non-negotiable)

1. **Fail safe.** Any stale, missing or malformed input gives zero velocity.
   Missing camera detections NEVER mean the path is clear.
2. **Hard stops.** These override everything and go straight to zero,
   bypassing the slew limit:
   - FRONT valid and below the stop distance;
   - the "sticky close" rule (rule 3) holding FRONT below the stop distance;
   - the ultrasonic topic going stale;
   - the camera going stale;
   - a detected stall.
3. **No-echo policy.** A sensor reporting VALID:0 while the topic is fresh is
   **UNKNOWN**: neither clear nor a fault.
   - With FRONT unknown, forward motion is allowed only at
     `unknown_front_speed`, only while the camera is fresh and shows nothing
     near in the corridor, and only after the startup sonar self-test has
     passed.
   - **Sticky close:** if a sensor was valid and below the slow distance
     within the last `sticky_close_s` and then switches to VALID:0 without
     first reading valid above the clear distance, keep using its last close
     value. Angled walls deflect pings, so a close obstacle can suddenly
     produce no echo.
4. **Sides.**
   - Never turn or pass toward a side that is valid (or sticky) below
     `side_min`.
   - Never spin in place unless both sides are above `rotate_side_min` or
     unknown.
   - When choosing a side, prefer valid-and-open over unknown, and unknown
     over close.
5. **Velocity limits.**
   - Never command negative linear velocity.
   - Clamp |v| and |w| to parameters whose defaults are within the bridge
     caps.
   - Slew-limit increases and ordinary changes, but never hard stops.
   - A forward command is either 0 or at least `min_moving_speed`.
6. **Latching.** Malformed data, a camera session change, or repeated stalls
   latch a halt until restart. For stale data that later recovers, use a
   parameter `latch_on_stale`, default true.
7. **Log-only by default.** No Twist is published unless `--publish-preview`
   is given, and then only on `/camera_fused_avoid/preview_cmd`. Never
   publish to `/cmd_vel` directly.
8. **No synthetic heading.** Never estimate heading or odometry from
   commanded velocities. Measured encoder counts are allowed (Phase 1).
9. **During this task:**
   - Do not open serial ports, start the motor bridge or flash firmware.
   - Do not `pip install` torch, torchvision, opencv-python or
     opencv-python-headless (the README explains why).
   - Do not modify `person_avoid_demo_v9.py`,
     `camera_motor_bridge_usb_test.py` or the firmware.

## Phase 0: Read and plan (then stop for my approval)

1. Read `README.md`, `docs/INTERFACES.md`, `docs/VALIDATION.md`,
   `person_avoid_demo_v9.py`, `camera_avoid_preview.py`,
   `person_follow_preview.py`, `camera_motor_bridge_usb_test.py`,
   `ugv_camera/core.py`, `ugv_camera/capture.py`, `ugv_camera/cli.py` and
   the firmware.
2. Confirm or correct every statement in Context and in Robot facts that the
   files can verify.
3. Present:
   - the state machine (states, transitions, exact conditions);
   - a parameter table with defaults, units, and which fact each default
     depends on;
   - the full test list;
   - a **stopping-distance budget.**
4. Wait for my approval before writing code.

**How to build the stopping-distance budget**

- Add up the worst-case data age along the whole chain:
  1. the sonar sample period (about 180 ms);
  2. median-filter lag;
  3. the 100 ms telemetry interval;
  4. bridge receive and transmit timing;
  5. the node's tick;
  6. the firmware control tick.
- Add braking distance.
- Until real speeds are measured, assume the robot may actually move as fast
  as about 0.25 m/s. Open-loop PWM of 60 to 80 out of 255 on motors with
  about 0.8 m/s top speed makes this plausible.
- Show that the stop distance covers the result with at least 2× margin.

## Phase 1: `fused_avoid.py`

**Structure.** Follow v9: a `FusedController` class (pure Python, standard
library only, no rclpy/cv2/numpy at module level), a ROS node wrapper in
`main()`, and `--self-test`.

**Inputs**

- **Camera observations.** Validate exactly like v9's `receive()`: schema,
  `inference_enabled`, freshness of the monotonic stamp, sequence ordering,
  and session ID.
- **Ultrasonic string.**
  - Parse strictly: all four distance fields and all four VALID flags must be
    present.
  - Use only FRONT, LEFT and RIGHT. T is MCU milliseconds and may wrap at
    2^32.
  - Apply a topic-level receive watchdog, default 0.5 s, documented as "at
    least 3× the period measured with `ros2 topic hz`".
- **Motor status** (`/esp/motor_status`, DBG lines; needs the bridge's
  `debug_serial:=true`). Parse MODE, DOING, PWM, ENC, LIDAR_ONLY and
  SONAR_VETO, and use them for:
  - **Stall detection:** while the node commands motion and PWM is nonzero,
    if the encoders change by fewer than 3 counts in total over `stall_s`,
    that is a STALL. Stop, treat the front as blocked, and re-plan. Three
    stalls within 60 s latch a halt.
  - `DOING: BLOCKED BY VETO`: treat it as blocked and re-plan.
  - Logging the firmware profile flags.

  If no DBG lines arrive, stall detection is unavailable. Warn once and
  continue; add a `require_motor_status` parameter, default false.
- **Encoder heading** (optional, `use_encoder_heading: false`).
  - Integrate heading from DBG ENC deltas, using parameters
    `counts_per_wheel_rev`, `wheel_diameter_m` (0.1524), `track_width_m`
    (no default: it must be set), and per-wheel sign/swap settings.
  - This is measured data, so it is allowed under rule 8.
  - It must reject counter jumps and stale DBG data.
- **`/odom`** (optional, `use_odom: false`) and **ToF** (`use_tof: false`):
  keep the hooks, but both stay disabled.

**Camera obstacles**

- Make the class list a parameter, default `[0, 56, 60]` (person, chair,
  dining table). Document optional extras: 13 bench, 24 backpack,
  28 suitcase, 57 couch, 58 potted plant.
- Stools have no COCO class and walls are not detected by the camera; both
  rely on the ultrasonics and stall detection.
- Use the center corridor (v9's `PATH_LEFT`/`PATH_RIGHT` + padding).
- Use gap widths from v9's `gap_width()` / `camera_avoid_preview.widest_gap()`.
- Use a tunable "near" heuristic based on box bottom and area. A box touching
  the bottom image edge counts as near.
- When `track_id` is present, use it for obstacle continuity; otherwise fall
  back to v9's `box_continuity()`.
- The node assumes image-left is physical-left. The pre-flight checks make
  that true using the toolkit's `--flip`.

**States** (suggested; refine them in Phase 0): STARTUP, SONAR_SELFTEST,
CRUISE, CAUTION, AVOID_ARC, ROTATE_IN_PLACE, PASS, RETURN_HEADING,
WAIT_BLOCKED, HALTED.

**Behavior**

- **SONAR_SELFTEST** (`require_sonar_selftest: true`): no motion until each
  of FRONT, LEFT and RIGHT has reported VALID:1 at least once since start.
  Log "hold a hand about 30 cm in front of each sensor". This proves each
  sensor is alive, because a disconnected sensor otherwise looks like open
  space.
- **CRUISE:**
  - FRONT valid and above the slow distance: cruise speed.
  - FRONT unknown: `unknown_front_speed`, under rule 3.
  - w = 0, or heading hold when heading data is enabled and fresh.
- **Entering CAUTION:** when FRONT is valid (or sticky) below the slow
  distance, or a near camera obstacle is in the corridor. Reduce speed, save
  the heading if heading data is enabled, and choose a side.
- **Choosing a side:**
  - Combine LEFT/RIGHT ultrasonic state with the camera gap widths. Use the
    order valid-open > unknown > close; a side that is close is never
    chosen.
  - When the sensors disagree, the ultrasonics win within their range.
  - Use hysteresis: don't switch sides mid-maneuver unless the chosen side
    becomes blocked.
- **AVOID_ARC:**
  - v = avoid speed (>0) with w toward the chosen side.
  - Exit only when FRONT is valid above the clear distance (or unknown and
    not sticky) for N fresh samples AND the camera corridor is clear for M
    fresh frames.
  - Because of the diagonal blind spot, FRONT being clear alone is never
    enough while the camera still shows the obstacle near the corridor.
- **ROTATE_IN_PLACE:** used when FRONT is too close to arc but a side is
  usable. Rule 4 applies, and total rotation is limited by an
  accumulated-rotation budget like v9's 6 s.
- **PASS:**
  - Drive forward and keep the obstacle side at or above `side_min`,
    steering away with a proportional term.
  - The obstacle counts as passed when that side stays above `side_clear` (or
    unknown) for K samples.
  - If the side sensor never sees the obstacle, finish after the camera
    corridor has been clear for M frames and a PASS time limit has elapsed.
- **RETURN_HEADING:**
  - Only with fresh heading data (`use_encoder_heading` or `use_odom`):
    proportional yaw control back to the saved heading, with every hard-stop
    check still active.
  - Otherwise CRUISE on the current heading and report
    `NO_HEADING_CONTINUE_NEW_HEADING`.
- **WAIT_BLOCKED:** front and both sides blocked: stop (no forward, no
  reverse) and re-evaluate on fresh data.

**Parameters.** Every threshold is a ROS parameter loaded from
`config/fused_avoid.yaml`, with a comment giving its source. The
distance-based stops sit above the firmware veto distances, so they work
whether or not the veto is re-enabled. All speeds are nominal command units
until calibrated.

| Parameter | Default | Note |
|---|---|---|
| stop distance | 50 cm | above the firmware's 40 + 3 + 50·v forward veto |
| slow distance | 100 cm | |
| clear distance | 120 cm | |
| `sticky_close_s` | 2.0 s | |
| `side_min` | 25 cm | from the shell face; above the firmware's 18 cm turning veto |
| `side_clear` | 45 cm | |
| `rotate_side_min` | 30 cm | above the firmware's 25 cm spin veto |
| cruise speed | 0.04 | |
| avoid speed | 0.025 | |
| `unknown_front_speed` | 0.025 | |
| `min_moving_speed` | 0.02 | |
| max w | 0.25 | |
| `turn_sign` | -1 | matches v9 |
| camera timeout | 0.5 s | |
| ultrasonic topic timeout | 0.5 s | |
| `stall_s` | 1.0 s | |
| `require_sonar_selftest` | true | |
| `use_encoder_heading` | false | |
| `use_odom` | false | |
| `use_tof` | false | |
| classes | [0, 56, 60] | person, chair, dining table |

**Outputs**

- Twist, only with `--publish-preview`.
- `/camera_fused_avoid/state`: JSON String with the state, reason, v, w,
  FRONT/LEFT/RIGHT values with status (valid/unknown/sticky), a camera
  summary, the motor status, and the heading error if any.
- Run a 20 Hz timer (the bridge watchdog is 0.25 s) and also step immediately
  on every new input.
- Publish a zero Twist on shutdown.
- `--log-dir DIR` writes a JSONL log of every input message (with its receive
  time) and every decision, for replay and metrics.

## Phase 2: Tests (must pass before moving on)

Put the tests in `--self-test` and in `tests/test_fused_avoid.py` (unittest,
standard library only, runnable with `python3 -m unittest discover -s tests`
without ROS). Cover at least the following.

**Startup, missing or stale input**

1. No data: stop.
2. Fresh, clear inputs with `BACK=400, VALID_BACK=0`: CRUISE after startup
   and the self-test.
3. Before each of FRONT/LEFT/RIGHT has been valid once: no motion.
4. FRONT VALID:0 with a fresh topic and a clear camera: forward only at
   `unknown_front_speed`. Same, but the camera shows a near obstacle: no
   forward motion.
5. FRONT VALID:0 with a stale camera: stop.
6. Ultrasonic topic silent: stop.
7. Camera stale: stop.
8. Malformed message, missing field or camera session change: latched halt.
9. Duplicate or out-of-order camera sequence numbers are ignored.

**Obstacle response**

10. FRONT valid below the stop distance: zero immediately, bypassing the
    slew limit.
11. FRONT valid in the slow band: slow down and pick a side.
12. Sticky close: FRONT valid at 60 cm, then VALID:0, is still treated as
    close.
13. Far person in the camera corridor: CAUTION, then an arc away.
14. A box touching the bottom image edge counts as near.
15. Camera shows a gap on the left but LEFT is valid and close: never turn
    left.
16. Diagonal blind spot: during AVOID_ARC, FRONT becomes clear while the
    camera still shows the obstacle near the corridor. Keep avoiding.
17. Boxed in: rotate only if both sides are above `rotate_side_min` or
    unknown, and only within the budget; then WAIT_BLOCKED; never forward.
18. `turn_sign` = -1 and +1 each give the correct physical direction, and
    `turn_sign` = -1 reproduces v9's "obstacle on image-left gives w > 0".

**Motor status**

19. Commanding motion with nonzero PWM and flat encoders for longer than
    `stall_s`: stop and re-plan. Three stalls latch a halt.
20. `BLOCKED BY VETO`: re-plan.
21. No motor status at all: still works and warns once.

**Passing and returning**

22. During PASS, side distance drops below `side_min`: steer away.
23. PASS when the side sensor never sees the obstacle: ends through the
    camera-clear-plus-time-limit path.
24. No heading data: continue on the new heading.
25. Encoder heading with simulated ENC counts: RETURN_HEADING converges. If
    the ENC data goes stale or jumps: fall back safely.

**Stability**

26. A value hovering around a threshold does not make the state chatter
    (hysteresis).
27. 1000 steps of fresh, clear data keep the robot cruising.

**Randomized property test.** Use a fixed seed and thousands of random input
sequences, and assert that:

- v is never negative;
- v is either 0 or at least `min_moving_speed`;
- |v| and |w| never exceed the caps;
- outputs are always finite;
- v == 0 whenever FRONT is valid or sticky below the stop distance, or either
  required topic is stale;
- v ≤ `unknown_front_speed` whenever FRONT is unknown;
- the robot never turns toward a side that is valid or sticky below
  `side_min`.

**Replay test.** Feed a synthetic `--log-dir` log through the replay tool and
get the same decisions.

**Regression check.** Also run `python3 person_avoid_demo_v9.py --self-test`
and the existing unittest suite; neither may regress. Missing cv2 or pyserial
outside the Jetson is expected: report it, and do not install packages to
make it go away.

## Phase 3: Supporting tools

- **`tools/replay_fused_log.py`:** re-runs `FusedController` on a recorded
  log, offline and standard-library only. Use it to turn every field problem
  into a regression test.
- **`tools/summarize_run.py`:** computes metrics from a log:
  - percentage of time moving;
  - completed avoidance maneuvers by type;
  - stops by reason, and the longest stop;
  - the minimum valid FRONT reading;
  - stalls, halts and interventions.
- **Tracking:**
  - Confirm that the toolkit's `--track` path emits `track_id`, and use it in
    the fused node.
  - Document the README's isolated-venv `lap` install, but do not install it.
- **TensorRT:**
  - Add `tools/export_tensorrt.sh` to run on the Jetson: `yolo export
    model=<pt> format=engine half=True imgsz=<same as runtime>`.
  - Check that `ugv_camera/cli.py` `load_model()` accepts `.engine` files;
    make a minimal fix with tests if it doesn't.
  - Do not run the export here.
- **Optional ground-plane distance:**
  - Estimate distance from the box bottom using camera height, tilt and
    vertical FOV parameters.
  - It stays **disabled** unless all of those are set and the tilt is
    downward.
  - It may only make the robot slow down or stop earlier, never declare the
    path clear.
  - Unit-test the geometry.

## Phase 4: Launch, config and docs

### Launch and config

- **`config/fused_avoid.yaml`** with all parameters, each commented with its
  source tag.
- **`launch/fused_avoid.launch.py`:**
  - Starts the camera toolkit via ExecuteProcess (`--ros`, the class list,
    optional `--track` and `--flip`) and `fused_avoid` in log-only mode with
    `--log-dir`.
  - With `drive:=true`, it also starts the bridge with
    `cmd_vel_topic:=/camera_fused_avoid/preview_cmd` and
    `debug_serial:=true`, and passes `--publish-preview` to `fused_avoid`.
    The LiDAR stack is not running, so this bridge is the only motor owner.
  - The default is `drive:=false`.
- **README:** add a short section that links to the new doc.

### `docs/FUSED_AVOIDANCE.md`

It should contain the following sections, in this order.

**1. Overview**

- an architecture diagram and the state machine;
- the parameter table and the stopping-distance budget;
- the robot facts with their source tags, plus the "Still to be measured"
  checklist;
- sensor limitations:
  - HC-SR04 no-echo behavior, angled and soft surfaces, and the diagonal
    blind spot;
  - obstacles below or above the beam at about 14 cm height (table tops,
    thin stool and chair legs);
  - the camera only seeing trained classes.

**2. Pre-flight orientation checks** (run on the Jetson before any driving;
the results set `turn_sign` and `--flip`)

1. Run `python3 camera_toolkit.py --no-inference --stream --frames 300` and
   place an object on the robot's physical LEFT. It must appear on the image
   LEFT with the floor at the bottom of the image; otherwise choose a
   `--flip` value.
2. With the bridge running and propulsion off, run
   `ros2 topic echo /esp/ultrasonic_raw`. Hold a hand about 20 cm from each
   sensor in turn: the matching FRONT/LEFT/RIGHT value must change, and
   VALID_BACK must stay 0. Then run `ros2 topic hz /esp/ultrasonic_raw`
   (expect about 10 Hz).
3. Wheels off the ground, with `debug_serial:=true`:
   - send v = 0.04 and check that both wheels turn forward and both ENC
     counts increase;
   - send w = +0.15 and record which way the robot would turn, which sets
     `turn_sign`.
4. Read `LIDAR_ONLY` and `SONAR_VETO` in `/esp/motor_status`.

**3. Calibration stage** (on the floor, with an operator at the motor
cutoff)

- For v = 0.02, 0.04 and 0.08, drive for 5 s and measure the distance, to get
  the actual speed.
- For w = 0.15, 0.25 and 0.4, spin for 5 s and measure the angle, to get the
  actual turn rate.
- Find the slowest command that reliably moves the robot, and set
  `min_moving_speed` from it.
- Measure the stopping distance from cruise speed.
- Turn one wheel through exactly one revolution by hand with DEBUG on, to get
  the counts per revolution.
- Measure the track width.
- Update the parameters and the stopping-distance budget.
- If the robot will not move within the bridge caps, raise the bridge's
  `max_linear_speed` / `max_angular_speed` launch parameters, and only with
  the operator's agreement.

**4. Success scenario** (lab floor, every run logged with `--log-dir`; record
contacts and interventions by hand)

*Tier 1: scripted trials,* 10 runs each, **0 contacts**:

- T1: wall head-on, starting 3 m away.
- T2: wall at 30–45°. This tests the no-echo and sticky-close rules.
- T3: a chair in the path.
- T4: a standing person in the path.
- T5: a person steps into the path during cruise.
- T6: a table in the path.
- T7: a stool in the path. This is a known weak spot; report the result
  honestly.
- T8: corner or boxed in. The robot must turn out or wait, and never push
  into anything.

*Tier 2: endurance.* A 10-minute continuous run in the lab with 6 to 10
mixed obstacles and 1 or 2 people walking around. It passes when:

- there are 0 contacts;
- there is at most 1 operator intervention;
- the robot is moving at least 70% of the time;
- no stop lasts longer than 15 s unless the robot is genuinely boxed in.

Stretch goals: three consecutive passing runs, then a 30-minute run.

*Fault injection* (each must end in a stop):

- kill the toolkit: the robot stops within 0.5 s;
- kill `fused_avoid`: the bridge sends zero within 0.25 s;
- kill the bridge: the ESP32 stops within 0.5 s;
- hold a hand 20 cm in front of FRONT: stop.

Report the metrics from `tools/summarize_run.py`.

**5. Staged procedure**

1. Log-only with the robot stationary.
2. Wheels off the ground with `--publish-preview`.
3. The calibration stage.
4. The Tier 1 trials.
5. The Tier 2 run.

**6. Firmware TODOs** (out of scope here; document them only)

- Resolve the left/right turn mismatch, by rewiring or swapping the pin
  assignments, then flip `turn_sign`. Note that v9 and
  `person_follow_preview.py` hard-code the old sign.
- Set the real wheel diameter (0.1524 m), the measured counts per revolution
  and the measured wheelbase. Then optionally set `EMIT_EXTRA_TELEMETRY =
  true` to get ODOM.
- With the LiDAR gone, set `JETSON_LIDAR_ONLY_TEST = false` to restore the
  sonar veto as an independent backstop, but only after the turn mismatch is
  fixed.
- Tune `PWM_BREAKAWAY`, `DRIVE_PWM_MIN`, `SPIN_PWM_MIN` and `MAX_WHEEL_MPS`
  from the calibration results. Consider closed-loop wheel speed control
  using the encoders, which would make v and w real physical units.

## Working rules

- Commit after each phase on `potential-additions` with clear messages. Push
  only when I confirm.
- Don't delete old files or refactor unrelated scripts. List cleanup
  suggestions at the end instead, for example the bridge's per-line debug
  logging and the old v7/v8/backup files.
- Keep the controller standard-library-only and compatible with Python 3.10.
- When a fact is uncertain, choose the safer behavior, make it a parameter,
  and add it to the final "Assumptions to verify on the robot" list.

## Definition of done

- `python3 fused_avoid.py --self-test` and all new and existing tests pass,
  with any pre-existing failures caused only by the environment explained.
- A final report with:
  - the files changed;
  - the state machine, parameter table and stopping-distance budget;
  - the test output;
  - the assumptions to verify on the robot (including everything under
    "Still to be measured");
  - the exact commands for the pre-flight checks, the calibration stage, and
    each success-scenario stage on the Jetson.
