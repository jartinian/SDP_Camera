# Fused camera + ultrasonic avoidance (`fused_avoid.py`)

A ROS 2 Humble node for the UGV (Jetson Orin Nano, IMX477 CSI camera, ESP32-S3 running
`firmware/bot_firmware_v4_lidar_only_test.ino`, three HC-SR04 sonars). It fuses YOLO detections
with the FRONT/LEFT/RIGHT ranges and drives continuously:

1. cruise;
2. slow down when something is ahead;
3. curve around it while still moving, and rotate in place only when the front is too close to curve;
4. keep a side gap while passing;
5. return to the original heading only with measured heading data (off by default), otherwise
   continue on the new heading;
6. repeat.

> **This is a supervised demonstration, not a certified safety system.** With firmware v4 the
> ESP32 sonar veto is OFF (`JETSON_LIDAR_ONLY_TEST = true`) and the LiDAR is unplugged. Only this
> node and the operator prevent collisions. An operator must stay at the motor cutoff for every
> run that can move the robot.

Files:

| File | Purpose |
|---|---|
| `fused_avoid.py` | `FusedController` (pure Python, stdlib only), ROS node in `main()`, `--self-test` |
| `config/fused_avoid.yaml` | every parameter, each with its source tag |
| `launch/fused_avoid.launch.py` | camera toolkit + node (+ motor bridge with `drive:=true`) |
| `tools/replay_fused_log.py` | re-runs a `--log-dir` log offline and compares every decision |
| `tools/summarize_run.py` | run metrics and the Tier 2 verdict |
| `tools/export_tensorrt.sh` | TensorRT FP16 export, run on the Jetson |
| `tests/test_fused_*.py`, `tests/test_engine_model.py` | unittest, no ROS needed |

## 1. Overview

### 1.1 Architecture

```text
 IMX477 (CSI) ─> camera_toolkit.py --ros [--track] [--flip N] ──/camera_observer/detections──────┐
                 (YOLOv8, CUDA or TensorRT)                     ugv.camera.observation.v1 JSON  │
                                                                best effort, depth 1            │
 ESP32-S3 firmware v4                                                                            v
   US|ID:..|T:..|VALID:..|CM:..  every 100 ms ─┐                                       ┌──────────────┐
   DBG|T:..|MODE:..|...|ENC:l/r  every 200 ms ─┤  camera_motor_bridge_usb_test.py      │ fused_avoid  │
                                               ├─> /esp/ultrasonic_raw ───────────────>│ .py          │
                                               ├─> /esp/motor_status (debug_serial) ──>│              │
   <── CMD v <v> w <w> at 30 Hz ───────────────┘<── /camera_fused_avoid/preview_cmd ───│ (Twist only  │
       500 ms command timeout                       (cmd_vel_topic remapped;           │  with        │
       zero after 0.25 s without a Twist             drive:=true only)                 │  --publish-  │
                                                                                       │  preview)    │
              /camera_fused_avoid/state (JSON, always) <───────────────────────────────│              │
              --log-dir JSONL: every input + decision ─> tools/replay_fused_log.py      └──────────────┘
                                                        tools/summarize_run.py
```

The node never publishes `/cmd_vel`. It publishes a Twist only with `--publish-preview`, and only on
`/camera_fused_avoid/preview_cmd`. Each step outputs `angular.z = turn_sign × (physical
left-positive rate)`; every decision is made in physical LEFT/RIGHT terms. The node steps on a
20 Hz timer and also immediately on every input. It publishes a zero Twist on shutdown.

### 1.2 State machine

```text
 STARTUP ──5 fresh camera frames + fresh sonar (+DBG if required)──> SONAR_SELFTEST
 SONAR_SELFTEST ──FRONT, LEFT, RIGHT each VALID:1 once since start──> CRUISE

 CRUISE ──FRONT valid/sticky < slow_cm, or camera near/close box in the corridor──> CAUTION
        (a far box in the corridor only caps v at avoid_speed; caution_on_cam_ahead:=true makes it trigger)
 CAUTION ──same side best for 2 fresh evaluations──> AVOID_ARC        (front >= arc_min_front_cm, forward allowed)
                                                  └> ROTATE_IN_PLACE  (otherwise, if spinning is allowed)
                                                  └> WAIT_BLOCKED     (otherwise / no eligible side)
         ──trigger gone, front clear N samples, camera quiet M frames──> CRUISE
 AVOID_ARC ──FRONT valid > clear_cm (or unknown, not sticky) for N samples AND
             the widened corridor camera-clear for M frames──> PASS
           ──forward not allowed / front < arc_min_front_cm──> ROTATE_IN_PLACE or WAIT_BLOCKED
 ROTATE_IN_PLACE ──forward allowed and front >= arc_min_front_cm for N samples──> AVOID_ARC
                 ──budget used / spin not allowed──> WAIT_BLOCKED
 PASS ──obstacle side seen, then clear (> side_clear_cm or unknown) for K samples──┐
      ──side never saw it: camera clear M frames AND pass_time_s elapsed───────────┴> RETURN_HEADING (heading data)
                                                                                     or CRUISE + NO_HEADING_CONTINUE_NEW_HEADING
      ──new trigger──> CAUTION (same tracked obstacle back in the corridor ──> AVOID_ARC, same side)
 RETURN_HEADING ──|error| < heading_tol for 3 samples──> CRUISE; heading lost/jump/timeout ──> CRUISE
 any moving state ──FRONT valid/sticky < stop_cm, stall, firmware veto──> WAIT_BLOCKED (hard stop)
 WAIT_BLOCKED ──after 0.5 s and new sonar + camera data: clear ──> PASS / CRUISE;
               arc possible ──> AVOID_ARC; spin possible ──> ROTATE_IN_PLACE; else stay stopped
 any ──malformed camera/sonar data, camera session change, MCU reset, 3 stalls in 60 s,
       repeated malformed DBG, firmware MODE AUTO/RAW_PWM, stale input (latch_on_stale)──> HALTED (restart)
```

Exact rules, all implemented in `FusedController` and covered by tests:

* **Fail safe.** Before the first message from each required input, the output is zero. A stale
  input (ultrasonic receive age ≥ 0.5 s, camera capture age ≥ 0.5 s, DBG only if
  `require_motor_status`) is a hard stop. It latches a HALT if `latch_on_stale` (default), and
  otherwise returns to STARTUP. Missing camera detections never mean clear.
* **Hard stops** go straight to (0, 0) and bypass the slew. They are: FRONT valid or sticky below
  `stop_cm`, a stale topic, a stall, and a firmware veto. A hard stop must be exactly zero,
  because the firmware stops instantly only for `CMD v 0 w 0`; every other change is ramped at
  8 PWM per 20 ms.
* **No echo is UNKNOWN.**
  * FRONT VALID:0 on a fresh topic allows forward motion only at `unknown_front_speed`, only with
    a fresh camera showing nothing near in the corridor, and only after the sonar self-test.
  * **Sticky close:** a sensor that was valid below `slow_cm` within `sticky_close_s` and then
    goes VALID:0 keeps its last close value, unless it first reads valid above `clear_cm`.
* **Front-block latch** (safety addition):
  * After a FRONT hard stop, forward motion needs a valid FRONT reading ≥ `arc_min_front_cm`, or
    `unblock_rotate_s` of commanded rotation. This stops the robot creeping into an angled wall
    after the sticky value expires.
  * After a stall or a veto, the sonar already read clear, so only rotation releases the latch.
* **Sides.**
  * Never turn or pass toward a side that is valid or sticky below `side_min_cm`, or toward a side
    where the camera shows a close box outside the corridor (the diagonal blind spot).
  * Spin in place only when both sides are above `rotate_side_min_cm` or unknown, FRONT is not
    below `rotate_front_min_cm`, and the per-maneuver `rotate_budget_s` is not used up.
  * Side choice, in order:
    1. sonar rank: valid-open (> 45 cm) beats unknown, unknown beats narrow (25–45 cm); a blocked
       side (< 25 cm) is never chosen;
    2. a camera gap ≥ `min_gap`;
    3. the wider gap, by `gap_margin`;
    4. away from the obstacle (v9 rule);
    5. the previous side;
    6. LEFT.
  * The ultrasonics win within their beam. The chosen side is kept for the whole maneuver unless
    it becomes blocked.
* **Velocity limits.**
  * v is never negative, and is either 0 or ≥ `min_moving_speed`.
  * \|v\| ≤ `max_v` and \|w\| ≤ `max_w`; both defaults are within the bridge caps (0.08 / 0.4).
  * Increases and ordinary changes are slew-limited. The safety caps are applied after the slew
    and act immediately.
* **No synthetic heading.** Heading comes only from DBG encoder counts (`use_encoder_heading`) or
  `/odom` (`use_odom`); both are off by default.
* **Malformed DBG lines** are counted and warned about. They halt only if `require_motor_status`,
  or if 3 arrive within 10 s. Malformed camera or ultrasonic data halts immediately.
* **Ultrasonic T** is wrap-aware. The bridge takes T from the most recently received sensor line,
  so it can step back by up to about 180 ms between messages. Only a backstep larger than
  `us_t_backstep_ms` (1000 ms) is treated as an ESP32 reset, and that halts.

### 1.3 Parameters

All of them are ROS parameters in `config/fused_avoid.yaml`, where each carries a source tag. The
distance stops sit above the firmware veto distances, so they work whether or not the veto is
re-enabled. Speeds are nominal command units until calibrated.

| Parameter | Default | Unit | Depends on |
|---|---|---|---|
| `stop_cm` / `slow_cm` / `clear_cm` | 50 / 100 / 120 | cm | [FW] veto 40+3+50·v (≤ 47 at the 0.08 cap); stopping budget (1.4) |
| `arc_min_front_cm` | 70 | cm | [INFERRED]: curve above this, rotate between `stop_cm` and this |
| `rotate_front_min_cm` | 20 | cm | [CAD] corner sweep ≈ 10 cm for the 45.9 × 46.6 cm shell |
| `sticky_close_s` | 2.0 | s | prompt |
| `side_min_cm` / `side_clear_cm` / `rotate_side_min_cm` | 25 / 45 / 30 | cm | [FW] 18 cm turn veto, `SIDE_SLOW_CM` 45, 25 cm spin veto; [CAD] |
| `cruise_speed` / `avoid_speed` / `unknown_front_speed` | 0.04 / 0.025 / 0.025 | cmd | bridge cap 0.08; ≈ PWM 69 / 66 / 66 [FW] |
| `min_moving_speed` / `max_v` | 0.02 / 0.05 | cmd | [FW] `MIN_TRANSLATE_MPS` 0.02 (≈ PWM 65); bridge cap |
| `max_w` / `arc_w` / `rotate_w` | 0.25 / 0.20 / 0.20 | cmd | bridge cap 0.4; [V9] 0.15 turn. Spin at 0.2 ≈ PWM ±64 [FW] |
| `return_max_w` / `hold_max_w` / `heading_gain` / `pass_gain` | 0.15 / 0.10 / 0.5 / 0.01 | — | [INFERRED]; `pass_gain` is half the [FW] `SIDE_REPEL_GAIN` |
| `v_accel` / `v_decel` / `w_rate` | 0.05 / 0.10 / 1.0 | per s | [INFERRED] |
| `turn_sign` | −1 | ±1 | [V9], user-confirmed; set by pre-flight check 3 |
| `camera_timeout_s` / `us_timeout_s` / `motor_status_timeout_s` | 0.5 / 0.5 / 0.6 | s | [V9]; ≥ 3 × the measured period (sonar ≈ 0.1 s, DBG 0.2 s) |
| `latch_on_stale` / `require_motor_status` / `require_sonar_selftest` | true / false / true | — | prompt |
| `motor_malformed_halt_count` / `motor_malformed_window_s` | 3 / 10 | n / s | prompt |
| `stall_s` / `stall_min_counts` / `stall_count` / `stall_window_s` | 1.0 / 3 / 3 / 60 | s / n / n / s | prompt; covers the ≈ 160 ms PWM ramp [FW] |
| `startup_camera_frames` / `side_confirm_n` / `clear_samples_n` / `clear_min_s` / `camera_clear_frames_m` / `pass_k` | 5 / 2 / 3 / 0.4 / 3 / 3 | n, s | [V9]; ≥ 2 FRONT pings (≈ 180 ms each) [FW] |
| `pass_time_s` / `arc_max_s` / `rotate_budget_s` / `wait_dwell_s` / `unblock_rotate_s` / `return_timeout_s` | 5 / 15 / 6 / 0.5 / 1.5 / 10 | s | [CAD] length 0.47 m; [V9] 6 s budget and 0.5 s dwell; [INFERRED] |
| `us_t_backstep_ms` | 1000 | ms | bridge T ordering (≤ ≈ 180 ms backsteps) |
| `obstacle_classes` | [0, 56, 60] | COCO | person, chair, dining table. Optional: 13 bench, 24 backpack, 28 suitcase, 57 couch, 58 potted plant |
| `caution_on_cam_ahead` | false | — | far boxes only cap the speed |
| `cam_min_conf` / `cam_min_area` / `cam_ground_bottom` | 0.35 / 0.01 / 0.40 | — | [V9] / [INFERRED] / [CAP] `MIN_BOX_BOTTOM` |
| `corridor_left` / `corridor_right` / `corridor_pad` / `arc_exit_pad` | 0.30 / 0.70 / 0.06 / 0.08 | image | [V9] `PATH_LEFT`/`PATH_RIGHT`/`PADDING`; [INFERRED] |
| `min_gap` / `gap_margin` | 0.22 / 0.05 | image | [V9] `MIN_GAP`; [CAP] |
| `cam_near_bottom` / `cam_near_area` / `cam_close_area` / `bottom_edge_frac` | 0.80 / 0.10 / 0.25 / 0.98 | image | [INFERRED]; [CAP] `CLOSE_AREA` |
| `use_encoder_heading` / `counts_per_wheel_rev` / `wheel_diameter_m` / `track_width_m` | false / unset / 0.1524 / unset | — | must be measured; [SPEC] 6-inch tire |
| `enc_left_sign` / `enc_right_sign` / `enc_swap` / `enc_max_jump` / `heading_tol_rad` | 1 / 1 / false / 50 / 0.10 | — | [INFERRED] |
| `use_odom` / `odom_timeout_s` / `use_tof` | false / 0.5 / false | — | [FW]: neither is sent; the ToF hook refuses to enable |
| `use_ground_distance` / `cam_height_m` / `cam_tilt_down_deg` / `cam_vfov_deg` | false / unset / unset / unset | m, deg | [HISTORICAL] camera tilted up, so this stays disabled |

Camera tiers. Boxes are obstacle classes with confidence ≥ 0.35, in image fractions:

* *ground*: bottom ≥ 0.40;
* *ahead*: a ground box overlapping the corridor [0.24, 0.76];
* *near*: an ahead box with bottom ≥ 0.80, or area ≥ 0.10, or touching the bottom edge;
* *close*: any corridor box with area ≥ 0.25 or touching the bottom edge. A close box blocks
  forward motion.

With `--track`, `track_id` gives obstacle continuity; without it, the node falls back to v9's
`box_continuity()`.

### 1.4 Stopping-distance budget

Worst case: a FRONT obstacle appears just after a FRONT ping.

| Stage | ms |
|---|---|
| Next FRONT ping (3 enabled sensors × 60 ms) | 180 |
| Echo + `pulseIn` return (T is stamped after it; ≈ 3 ms at 50 cm, 25 ms timeout) | 25 |
| Median-of-3 needs a second confirming ping | 180 |
| Next 100 ms `US|` telemetry line | 100 |
| ESP32 TX queue + USB CDC | 10 |
| Bridge RX poll (50 Hz) + ROS delivery | 25 |
| Node: steps on arrival; budgeted as one 20 Hz tick | 50 |
| Bridge TX timer (30 Hz) + USB | 35 |
| Firmware: `CMD v 0 w 0` calls `stopRobot()` at once; budgeted as one 20 ms control tick | 20 |
| **Total data age to motors off** | **625 ms ≈ 0.65 s** |

* At an assumed real speed of up to 0.25 m/s (open-loop PWM 60–86 of 255 on motors with about
  0.8 m/s top speed): 0.25 × 0.65 = **16.3 cm** of travel.
* Braking: worm drives usually stop quickly; unmeasured, assume ≤ **5 cm** [INFERRED].
* Total **21.3 cm**. **`stop_cm` = 50 cm is 2.35 × that** (≥ 2× required).
* If anything (tires, bumper) sticks out *p* cm ahead of the FRONT sensor face, the 2× margin needs
  *p* ≤ 7.4 cm; otherwise raise `stop_cm` to 42.6 + *p*.
* The firmware veto, if re-enabled, fires at 45 cm at cruise and 47 cm at the bridge cap. Both are
  below 50 cm, so this node stops first.
* Fault path (not an obstacle path): if the ESP32 stops producing sonar data, the bridge keeps
  reporting the last values as VALID for up to 0.8 s. After that it reports VALID:0 once and then
  goes silent, and the node's 0.5 s watchdog stops the robot. The ESP32's own 500 ms command
  timeout stops it if the Jetson side dies.
* Recompute this table with the calibration results (section 3).

### 1.5 Robot facts and sources

Tags: [FW] firmware file, [SPEC] Parallax, [CAD], [HISTORICAL] older reports, [INFERRED]. Values
tagged CAD, HISTORICAL or INFERRED only choose conservative defaults; none is used as a calibrated
transform.

* **Footprint.**
  * Shell about 45.9 cm wide × 46.6 cm long × 14.9 cm tall, without wheels [CAD].
  * A 23.4 cm "chassis radius" in the CAD may mean the shell is round (unverified).
  * The 6-inch tires probably stick out past the shell sides.
* **Drive.**
  * Two 12 V worm-drive gear motors, differential drive [SPEC].
  * 6-inch (15.24 cm) pneumatic tires, about 47.9 cm per wheel revolution [SPEC].
  * About 100 rpm with no load, so a theoretical top speed of about 0.8 m/s.
  * Track width unknown.
  * Open-loop PWM = 60 + (\|wheel speed\| / 0.6) × 140, limited to 200 [FW]; any wheel speed
    ≥ 0.001 gets at least PWM 60.
  * Wheel diameter 0.065 m, counts per revolution 15 and wheelbase 0.15 m in the firmware are
    placeholders [FW].
  * v and w are nominal command units, not measured speeds.
  * Within the bridge caps, commands land at PWM 60–86 [FW]. The inner wheel of a default arc gets
    about PWM 62 and may not turn.
* **Encoders.**
  * 144 positions per wheel revolution [SPEC]. The firmware counts only A-channel rising edges,
    with direction from the B level, so expect about 36 signed counts per revolution [INFERRED].
  * Counts appear only in DBG `ENC:l/r` every 200 ms [FW]. No ODOM is sent
    (`EMIT_EXTRA_TELEMETRY = false`) [FW].
* **Ultrasonic.**
  * Three HC-SR04 sensors (FRONT, LEFT, RIGHT) on the shell faces [FW + CAD]; BACK is disabled
    [FW], and the robot never reverses.
  * LEFT and RIGHT face straight sideways [INFERRED]. Mounted about 14 cm above the floor
    [HISTORICAL]. About a 15° beam.
  * Pinged in rotation every 60 ms, so each sensor every ≈ 180 ms. Median of 3, needing ≥ 2 valid
    readings (the closer one when exactly 2). One line per sensor every 100 ms [FW].
* **Camera.**
  * Arducam IMX477 on CSI (`nvarguscamerasrc`).
  * Historically about 15 cm high and tilted slightly upward [HISTORICAL]; current height and tilt
    unknown, so ground-plane distance stays disabled.
* **ToF:** none [FW]. **Odometry:** not sent [FW].
* **Turn direction.**
  * The firmware's `mixWheels()` treats +w as a left turn (REP-103).
  * v9 and `person_follow_preview.py` behave as if +w turns this robot **right**, and the user
    confirmed this. (The follower's comment says the opposite of its math.)
  * The likely causes are swapped motor channels, or a mirrored or rotated image in the earlier
    tests. Pre-flight check 3 settles it.

**Still to be measured** (checklist):

- [ ] full footprint, including how far the tires stick out (sides and front);
- [ ] track width;
- [ ] encoder counts per wheel revolution (each wheel);
- [ ] actual speed and turn rate for given commands, and the slowest command that reliably moves
      the robot;
- [ ] stopping distance from cruise speed;
- [ ] sensor mounting angles and heights;
- [ ] camera height and tilt;
- [ ] orientation-check results: turn direction (`turn_sign`), camera mirroring/rotation
      (`--flip`), sonar labels.

### 1.6 Sensor limitations

* **HC-SR04 no-echo.**
  * VALID:0 means "no echo within 25 ms" (about 4.3 m). Open space beyond about 4 m, soft
    surfaces (clothing, upholstery), walls hit at a shallow angle, and a disconnected sensor all
    look the same.
  * In a large lab, VALID:0 is common and usually means open space. That is why it is UNKNOWN,
    capped at `unknown_front_speed`, and backed by the camera, sticky-close, the start-up self-test
    and the front-block latch.
  * A close object that turns into no-echo (angled wall) is held by sticky-close for 2 s only.
* **Diagonal blind spot** between the FRONT beam and the sideways sensors. Leaving an arc needs
  the camera to clear a widened corridor as well; close boxes off to one side veto that side.
  Undetected objects in that zone (walls, stools) are not seen by either sensor.
* **Beam height (≈ 14 cm).** Table tops and chair seats are above the beam. Thin chair and stool
  legs may not return an echo. The camera detects chairs and dining tables. **Stools have no COCO
  class:** they rely on the ultrasonics and stall detection.
* **The camera only sees trained classes** (here person, chair, dining table). It never sees walls.
  Box size and position are uncalibrated heuristics, not distances. Missing detections never mean
  clear.
* **Stall detection** needs DBG lines (bridge `debug_serial:=true`). Without them the node warns
  once and continues without it.

### 1.7 Assumptions to verify on the robot

1. Everything under "Still to be measured" above.
2. `turn_sign = −1`: +angular.z turns the robot physically RIGHT (pre-flight check 3).
3. Image-left = physical-left with the chosen `--flip`, and the floor is at the bottom of the image
   (check 1).
4. FRONT/LEFT/RIGHT labels match the physical sensors, VALID_BACK stays 0, and the topic period is
   about 0.1 s so the 0.5 s watchdog is ≥ 3× it (check 2).
5. Real speed at the default commands ≤ 0.25 m/s, braking ≤ 5 cm, and nothing sticks out more than
   7.4 cm ahead of the FRONT sensor (stopping budget).
6. The robot actually moves at `min_moving_speed`, `avoid_speed`, `rotate_w` and the arc's inner
   wheel speed (PWM about 62–66 is near breakaway).
7. The robot fits the camera corridor [0.24, 0.76] of the image at the distances that matter. The
   corridor is in image fractions, not measured clearance.
8. `cam_ground_bottom`, `cam_near_*` and `cam_close_area` suit the current camera height and tilt.
9. A shell-face distance of 25 cm (`side_min_cm`) clears the tires, which stick out further than
   the shell.
10. The corner sweep while spinning (≈ 10 cm for a square shell) is covered by
    `rotate_side_min_cm` = 30 cm and `rotate_front_min_cm` = 20 cm.
11. `pass_time_s` (5 s) drives the body past an obstacle the side sensor never saw. This depends
    on the real speed.
12. `sticky_close_s` (2 s) is long enough for angled walls (T2).
13. Encoders count up when driving forward, with no channel swap (only if `use_encoder_heading` is
    enabled).
14. The firmware reports `MODE:MANUAL`/`IDLE` only. AUTO or RAW_PWM halts the node.

### 1.8 Logging, replay, tracking and TensorRT

* **Logs.** `--log-dir DIR` writes `fused_avoid_<UTC>_<pid>.jsonl`:
  * a header with all parameters;
  * every camera, ultrasonic and DBG input with its receive time;
  * every decision `(t, v, w, state, reason)`;
  * every event (maneuvers, stalls, halts, warnings).
* **Disk use.** Camera records are about 0.5–3 kB each, so expect roughly 50–150 MB per hour.
* **Replay.** `python3 tools/replay_fused_log.py LOG` replays offline and must report
  `0 mismatches`. `--set name=value` runs a what-if replay. To turn a field problem into a
  regression test, keep the log, replay it, change the code or parameters, and replay again.
* **Summary.** `python3 tools/summarize_run.py LOG --contacts N --interventions N` prints the
  metrics and the Tier 2 verdict.
* **Trying the tools without a robot.** `python3 fused_avoid.py --synthetic-log DIR` writes a
  scripted, simulated log.
* **Tracking.** The toolkit's `--track` emits integer `track_id`s (null for unconfirmed tracks),
  and the node uses them for obstacle continuity. Tracking needs `lap`, which is not installed.
  Use the README's isolated venv, after the operator agrees:

  ```bash
  python3 -m venv --system-site-packages .venv-tracking
  .venv-tracking/bin/python -m pip install --no-deps 'lap>=0.5.12,<0.6'
  ros2 launch launch/fused_avoid.launch.py track:=true camera_python:=$PWD/.venv-tracking/bin/python
  ```

* **TensorRT.** Run `tools/export_tensorrt.sh ~/YOLO_scripts/yolov8n.pt 640` on the Jetson, then
  pass `model:=$HOME/YOLO_scripts/yolov8n.engine imgsz:=640`. The engine's `imgsz` must equal the
  runtime `--imgsz`. `ugv_camera/cli.py load_model()` already accepts `.engine` files
  (`tests/test_engine_model.py`). The export never pip-installs anything
  (`YOLO_AUTOINSTALL=False`).
* **Optional ground-plane distance.** Set `use_ground_distance`, `cam_height_m`,
  `cam_tilt_down_deg` (must be > 0, i.e. downward) and `cam_vfov_deg`. It can only make the robot
  slow down or stop earlier, never declare the path clear. It stays disabled while the camera is
  tilted up.

## 2. Pre-flight orientation checks

Run these on the Jetson before any driving. Their results set `turn_sign` (in
`config/fused_avoid.yaml`) and `flip` (launch argument).

```bash
cd ~/SDP_Camera                 # wherever this repository is checked out
source /opt/ros/humble/setup.bash
python3 fused_avoid.py --self-test          # must end with OK
python3 -m unittest discover -s tests -v    # see the note on optional dependencies below
```

**Check 1: camera orientation.**

```bash
python3 camera_toolkit.py --no-inference --stream --frames 300
# view http://127.0.0.1:8080/ on the Jetson, or from a laptop:
ssh -N -L 8080:127.0.0.1:8080 sdp2026@YOUR_JETSON_HOST   # then open http://127.0.0.1:8080/
```

* Place an object on the robot's **physical LEFT**. It must appear on the **image LEFT**, with the
  floor at the bottom of the image.
* If it doesn't, repeat with `--flip N` (`nvvidconv flip-method`):
  * 4: the image is mirrored left/right;
  * 2: rotated 180°;
  * 6: upside down but not mirrored.
* Use the chosen value as `flip:=N` in every launch below.

**Check 2: sonar labels and rate.** Motor power OFF (propulsion off). The bridge runs on a dead
command topic, so it only ever sends zero.

```bash
# terminal A
python3 camera_motor_bridge_usb_test.py --ros-args \
  -p cmd_vel_topic:=/camera_fused_avoid/no_motion_cmd -p debug_serial:=true
# terminal B
ros2 topic echo /esp/ultrasonic_raw
```

* Hold a hand about 20 cm from FRONT, then LEFT, then RIGHT. Only the matching value must change to
  about 20 with `VALID_x:1`. `VALID_BACK` must stay 0.
* Then:

  ```bash
  ros2 topic hz /esp/ultrasonic_raw      # expect about 10 Hz (up to about 20 Hz is normal)
  ros2 topic hz /esp/motor_status        # expect about 5 Hz
  ```

  `us_timeout_s` (0.5 s) must be at least 3× the measured period.

**Check 3: wheel direction and `turn_sign`.** Wheels OFF the ground, motor power on, operator at
the cutoff.

```bash
# terminal A
python3 camera_motor_bridge_usb_test.py --ros-args \
  -p cmd_vel_topic:=/camera_fused_avoid/preview_cmd -p debug_serial:=true
# terminal B (the bridge zeroes commands 0.25 s after the last message; Ctrl-C stops)
ros2 topic echo /esp/motor_status | grep -o 'PWM:[^|]*|AUTOEN:[^|]*|ENC:[^|]*'
# terminal C
timeout 5 ros2 topic pub -r 10 /camera_fused_avoid/preview_cmd geometry_msgs/msg/Twist \
  "{linear: {x: 0.04}, angular: {z: 0.0}}"
```

* With v = 0.04, both wheels must turn **forward** and **both ENC counts must increase**. If a
  count decreases, record it: it sets the `enc_*_sign` parameters for encoder heading.
* Then:

  ```bash
  timeout 5 ros2 topic pub -r 10 /camera_fused_avoid/preview_cmd geometry_msgs/msg/Twist \
    "{linear: {x: 0.0}, angular: {z: 0.15}}"
  ```

* Record which way the robot **would** turn: left wheel backward and right wheel forward means
  LEFT.
  * Turns LEFT: `turn_sign: 1`.
  * Turns RIGHT: `turn_sign: -1` (the default, matching v9).
* If the turn is opposite to the firmware's REP-103 convention, either the motor channels are
  swapped or the motor signs are wrong. See section 6 before re-enabling the veto.

**Check 4: firmware profile.**

```bash
ros2 topic echo --once /esp/motor_status
```

Read `LIDAR_ONLY` and `SONAR_VETO`. With firmware v4 expect `LIDAR_ONLY:1|SONAR_VETO:0`: the veto
is OFF and the node logs `FIRMWARE_SONAR_VETO_OFF`. `MODE` must be `IDLE` or `MANUAL`.

**Optional, only before enabling `use_encoder_heading`.** Launch log-only with
`bridge_sensors_only:=true`, rotate the robot by hand about 90° to the LEFT, and check
`heading.value_rad` in `ros2 topic echo /camera_fused_avoid/state`. It should rise by about +1.57.

## 3. Calibration stage

Do this on the floor, with an operator at the motor cutoff. Run the bridge as in check 3 and
publish for exactly 5 s (bash):

```bash
for v in 0.02 0.04 0.08; do
  read -p "place robot at the start mark, Enter to drive v=$v for 5 s"
  timeout 5 ros2 topic pub -r 10 /camera_fused_avoid/preview_cmd geometry_msgs/msg/Twist \
    "{linear: {x: $v}, angular: {z: 0.0}}"
done        # measure each distance: real speed = distance / 5 s
for w in 0.15 0.25 0.4; do
  read -p "Enter to spin w=$w for 5 s"
  timeout 5 ros2 topic pub -r 10 /camera_fused_avoid/preview_cmd geometry_msgs/msg/Twist \
    "{linear: {x: 0.0}, angular: {z: $w}}"
done        # measure each angle: real turn rate = angle / 5 s
```

* **Slowest reliable command.** Step v = 0.005, 0.01, 0.015, 0.02, 0.03 (and w likewise). Every
  nonzero wheel speed is already at least PWM 60. Set `min_moving_speed` to the slowest command
  that starts the robot every time, and set `avoid_speed`, `unknown_front_speed`, `rotate_w` and
  `arc_w` at or above it.
* **Stopping distance.**
  * Drive at `cruise_speed` along a tape measure with `timeout 4 ros2 topic pub ...` and film at
    60 fps. The bridge sends zero ≤ 0.25 s after the publisher ends, and the firmware stops on
    `CMD v 0 w 0` at once (`PWM:0/0` in DBG). The stopping distance is the travel after that
    point.
  * End-to-end check: in a T1 run, read the final FRONT distance in
    `/camera_fused_avoid/state` after `FRONT_STOP`.
* **Counts per revolution.** Wheels off the ground, DEBUG on (bridge running). Mark a tire, turn it
  exactly one revolution by hand, and read the ENC change in `/esp/motor_status`. Do both wheels;
  about 36 is expected.
* **Track width.** Measure tire-center to tire-center.
* **Mounts.** Measure the sensor mounting angles and heights, the camera height and tilt, and how
  far the tires stick out.
* **Update the parameters.** Set `cruise_speed`, `avoid_speed`, `unknown_front_speed`,
  `min_moving_speed`, `max_v`, `arc_w`, `rotate_w`, `max_w`, `pass_time_s` (≈ 0.5 m / real
  `avoid_speed` + margin), `rotate_budget_s` (≈ 180° / real `rotate_w` rate), and
  `counts_per_wheel_rev` / `track_width_m` if heading is wanted. Recompute the stopping budget in
  1.4 with the measured speed and braking, and raise `stop_cm` if needed.
* **If the robot will not move within the bridge caps,** raise the bridge's `max_linear_speed` /
  `max_angular_speed` launch arguments, **only with the operator's agreement**. Raise the node's
  `max_v` / `max_w` to match.
* **If the robot does not move at the default commands, stall detection will stop it and then halt
  it** (3 stalls in 60 s, `REPEATED_STALL`). Raise the speeds from the calibration results
  **before the Tier 1 trials**.

## 4. Success scenario

The lab floor. Log every run with `--log-dir` (the launch file always does). Record contacts and
operator interventions by hand.

```bash
# every driving trial (operator at the cutoff):
ros2 launch launch/fused_avoid.launch.py drive:=true flip:=N \
  model:=$HOME/YOLO_scripts/yolov8n.pt log_dir:=$PWD/runs/fused_avoid/T1_run01
python3 tools/summarize_run.py runs/fused_avoid/T1_run01 --contacts 0 --interventions 0
python3 tools/replay_fused_log.py runs/fused_avoid/T1_run01      # must report 0 mismatches
```

**Tier 1: scripted trials.** 10 runs each, **0 contacts**:

| Trial | Setup | What it tests |
|---|---|---|
| T1 | wall head-on, start 3 m away | FRONT stop/arc; stopping budget |
| T2 | wall at 30–45° | no-echo, sticky-close and the front-block latch |
| T3 | chair in the path | camera + sonar |
| T4 | standing person in the path | camera (soft target: sonar often no-echo) |
| T5 | a person steps into the path during cruise | reaction time |
| T6 | table in the path | camera; table top above the sonar beam |
| T7 | stool in the path | **known weak spot**: no COCO class, thin legs. Report the result honestly |
| T8 | corner or boxed in | must turn out or wait, never push into anything |

**Tier 2: endurance.**

* A 10-minute continuous run in the lab with 6–10 mixed obstacles and 1–2 people walking around.
* It passes when all of these hold:
  * 0 contacts;
  * at most 1 operator intervention;
  * moving at least 70 % of the time;
  * no stop longer than 15 s unless the robot is genuinely boxed in.
* `summarize_run.py` prints `PASS`, `FAIL`, `REVIEW` (a WAIT_BLOCKED stop over 15 s for the
  operator to judge) or `INCOMPLETE`.
* Stretch goals: three consecutive passing runs, then a 30-minute run.

**Fault injection.** Each must end in a stop:

| Fault | Command (while driving) | Expected |
|---|---|---|
| kill the toolkit | `pkill -9 -f camera_toolkit.py` | `CAMERA_STALE` halt within 0.5 s (log: HALT time − last `cam` record ≤ 0.5 s) |
| kill `fused_avoid` | `pkill -9 -f fused_avoid.py` | bridge sends zero within 0.25 s (`PWM:0/0` in `/esp/motor_status`; `CAMERA_TX v=0.000` in the bridge's once-per-second log) |
| kill the bridge | `pkill -9 -f camera_motor_bridge_usb_test.py` | the ESP32 stops within 0.5 s (500 ms command timeout; verify on video) |
| hand 20 cm in front of FRONT | — | `FRONT_STOP` |

Report the `tools/summarize_run.py` metrics for every run.

## 5. Staged procedure

1. **Log-only, robot stationary.**

   ```bash
   ros2 launch launch/fused_avoid.launch.py bridge_sensors_only:=true flip:=N
   ros2 topic echo /camera_fused_avoid/state     # ROS smoke test
   ```

   * Walk around the robot and hold hands at each sensor. Check the states, reasons and sonar
     status in the state topic.
   * `ros2 topic info /camera_fused_avoid/preview_cmd` must report `Publisher count: 0`, or the
     topic must not exist. Log-only mode publishes no Twist.
2. **Wheels off the ground**, `drive:=true`. Watch arcs and spins: physical directions,
   `turn_sign`, and stall detection with the wheels free.
3. **The calibration stage** (section 3). Update `config/fused_avoid.yaml`.
4. **The Tier 1 trials** (section 4).
5. **The Tier 2 run** (section 4).

Each stage needs the previous one to pass. Replay every log that shows a problem, and keep it as a
regression test.

## 6. Firmware TODOs

These are out of scope here; they are documented only.

* **Turn mismatch.** Resolve the left/right mismatch by rewiring or by swapping the pin
  assignments (`LEFT_*`/`RIGHT_*` or the motor signs), then flip `turn_sign`.
  `person_avoid_demo_v9.py` and `person_follow_preview.py` hard-code the old sign. **Fix the swap
  before re-enabling the veto**: with swapped motors, the firmware's turning veto checks the wrong
  side.
* **Geometry.** Set the real wheel diameter (0.1524 m), the measured counts per revolution and the
  measured wheelbase. Then optionally set `EMIT_EXTRA_TELEMETRY = true` to get ODOM (and
  `use_odom`).
* **Veto.** With the LiDAR gone, set `JETSON_LIDAR_ONLY_TEST = false` to restore the sonar veto as
  an independent backstop, **only after the turn mismatch is fixed**. `stop_cm`, `side_min_cm` and
  `rotate_side_min_cm` already sit above the veto distances.
* **Tuning.** Tune `PWM_BREAKAWAY`, `DRIVE_PWM_MIN`, `SPIN_PWM_MIN` and `MAX_WHEEL_MPS` from the
  calibration results. Consider closed-loop wheel speed control using the encoders, which would
  make v and w real physical units.

### Tests and optional dependencies

* `python3 -m unittest discover -s tests -v` runs the fused-avoidance tests with the standard
  library only.
* The pre-existing toolkit tests in `tests/test_toolkit.py` need OpenCV, NumPy and pyserial. They
  pass on the Jetson but error on a machine without them; do not pip-install them there.
* The ROS loopback test runs only with `UGV_TEST_ROS=1` (README).
