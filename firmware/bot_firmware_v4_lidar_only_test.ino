/*
  ESP32-S3 differential-drive robot firmware (v4, LiDAR-only test variant)

  TEMPORARY TEST PROFILE: Config::JETSON_LIDAR_ONLY_TEST = true.
  Jetson MANUAL velocity commands bypass ultrasonic movement vetoes.
  Sonar acquisition and US telemetry continue; VALID:0 remains unknown.
  STOP, zero CMD, PWM limits/slew, GPIO/PWM initialization checks, and
  the 500 ms MANUAL/RAW_PWM command-loss watchdog remain active.
  Standalone MODE AUTO is rejected while this profile is enabled.
  The ESP32 does not receive or validate LiDAR data: the Jetson owns
  obstacle decisions and must stop its command stream on perception faults.
  The Jetson's existing LiDAR clearance stops are NOT bypassed here.
  Restore the original firmware, or set the flag below to false and reflash,
  to restore the original ultrasonic MANUAL veto and MODE AUTO behavior.
  Serial output fix: queue whole records and transmit bounded chunks, so
  a diagnostic longer than the hardware TX space is not silently lost.
  Arduino-ESP32 core 3.x, ultrasonic sensing (front, left, right).
  Lead computer: Jetson over USB serial (115200). This firmware is the
  low-level layer: motors, encoders, sonar readings, short-range veto.

  Motor wiring:
    Left PWM/IN1/IN2  = GPIO 4/17/16
    Right PWM/IN1/IN2 = GPIO 5/8/7

  Encoder wiring:
    Left A/B  = GPIO 12/13
    Right A/B = GPIO 48/47

  Ultrasonic wiring (TRIG/ECHO):
    Front = GPIO 10/11
    Left  = GPIO 6/3
    Right = GPIO 38/39
    Back  = GPIO 41/42   (DISABLED in v4; set enabled=true to use it)

  IMPORTANT:
    - ESP32-S3 GPIO inputs are NOT 5V tolerant. Every ECHO line needs a
      voltage divider or level shifter (e.g. 1k series + 2k to ground).
    - Calibration and all stop-distance constants are provisional.

  SERIAL OUTPUT (compatible with the original Jetson parser)
    Every TELEMETRY_MS, one line per enabled sonar, exactly:
      US|ID:FRONT|T:<ms>|VALID:<0|1>|CM:<float>
    VALID:0 means no fresh echo (CM prints 400.0). The ESP32 never
    reports "no echo" as a real distance to the Jetson.
    Optional original lines (ODOM / ENC / STATE) are OFF by default, as in
    the original file; set EMIT_EXTRA_TELEMETRY = true to enable them.
    Lines starting with "DBG|" are diagnostics and are OFF by default.
    Send "DEBUG 1" to turn them on, "DEBUG 0" to turn them off.

  MODES
    IDLE    - boot default (AUTO_ON_BOOT = false). Motors off.
    MANUAL  - CMD v w from the Jetson. Expires after CMD_TIMEOUT_MS.
    RAW_PWM - PWM L R, wheels lifted only. Bypasses all checks.
    AUTO    - standalone sonar driving; disabled in LiDAR-only test profile.
              With the test flag false, start with "MODE AUTO".
              Set AUTO_ON_BOOT = true to start it by itself after boot.

  AUTO behavior
    - Front <= AUTO_TURN_CM: spin in place toward the more open side and
      keep spinning until front >= AUTO_TURN_CM + AUTO_TURN_HYST_CM.
    - Otherwise drive forward, steering toward the more open side.
    - A sonar with no fresh echo counts as clear (400 cm) in AUTO.
    - AUTO never reverses. AUTO spins ignore side distance (slow only).
    - AUTO wheel PWM is never below DRIVE_PWM_MIN / SPIN_PWM_MIN.

  Original safety veto (MANUAL and AUTO)
    MANUAL ultrasonic checks below are bypassed in the LiDAR-only test profile.
    Independent command timeout and explicit STOP remain active.
    - Forward: vetoed if a fresh front reading <= FRONT_STOP_CM + margin.
      No fresh front reading is allowed (REQUIRE_FORWARD_COVERAGE = false).
    - Reverse (MANUAL only): allowed, there is no back sensor
      (ALLOW_BLIND_REVERSE = true). The Jetson must check behind itself.
    - In-place spin (MANUAL only): vetoed if a fresh side reading
      <= ROTATE_SIDE_STOP_CM. Missing side reading is allowed.
    - Turning while moving: vetoed only toward a side <= SIDE_STOP_CM.
*/

#include <Arduino.h>
#include <esp_arduino_version.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>

#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <driver/gpio.h>

#if !defined(CONFIG_IDF_TARGET_ESP32S3)
#error "Select an ESP32-S3 board."
#endif

#if ESP_ARDUINO_VERSION_MAJOR < 3
#error "This firmware requires Arduino-ESP32 core 3.x."
#endif

// ============================================================
// CONFIGURATION
// ============================================================

namespace Config {

  // Motor driver pins
  constexpr int LEFT_PWM  = 4;
  constexpr int LEFT_IN1  = 17;
  constexpr int LEFT_IN2  = 16;

  constexpr int RIGHT_PWM = 5;
  constexpr int RIGHT_IN1 = 8;
  constexpr int RIGHT_IN2 = 7;

  // Encoder pins
  constexpr int LEFT_ENC_A  = 12;
  constexpr int LEFT_ENC_B  = 13;
  constexpr int RIGHT_ENC_A = 48;
  constexpr int RIGHT_ENC_B = 47;

  // Motor polarity
  constexpr int LEFT_MOTOR_SIGN  = 1;
  constexpr int RIGHT_MOTOR_SIGN = 1;

  // Encoder polarity (flip if a count decreases during forward travel)
  constexpr int LEFT_ENCODER_SIGN  = 1;
  constexpr int RIGHT_ENCODER_SIGN = -1;

  // Provisional calibration (A-rising edges per wheel revolution)
  constexpr float LEFT_COUNTS_PER_REV  = 15.0f;
  constexpr float RIGHT_COUNTS_PER_REV = 15.0f;

  constexpr float LEFT_WHEEL_DIAMETER_M  = 0.065f;
  constexpr float RIGHT_WHEEL_DIAMETER_M = 0.065f;

  constexpr float WHEELBASE_M = 0.15f;   // measure axle track

  // Open-loop speed estimate; calibrate on the real robot.
  constexpr float MAX_WHEEL_MPS = 0.60f;

  // PWM configuration
  constexpr uint32_t PWM_HZ = 20000;
  constexpr uint8_t PWM_BITS = 8;

  constexpr int PWM_LIMIT = 200;
  constexpr int PWM_BREAKAWAY = 60;
  constexpr int PWM_SLEW_PER_TICK = 8;

  // AUTO-only PWM floors (placeholders: tune on the real robot).
  // Lowest PWM that reliably starts the robot moving / spinning.
  constexpr int DRIVE_PWM_MIN = 90;
  constexpr int SPIN_PWM_MIN  = 100;

  // Timing
  constexpr uint32_t CONTROL_MS = 20;
  constexpr uint32_t CMD_TIMEOUT_MS = 500;
  constexpr uint32_t SENSOR_STALE_MS = 800;
  constexpr uint32_t TELEMETRY_MS = 100;
  constexpr uint32_t DEBUG_MS = 200;
  constexpr uint32_t AUTOSTART_DELAY_MS = 3000;

  constexpr uint32_t ULTRA_PING_SPACING_MS = 60;
  constexpr uint32_t ULTRA_TIMEOUT_US = 25000;

  // Ultrasonic measurement limits
  constexpr float ULTRA_MIN_CM = 2.0f;
  constexpr float ULTRA_MAX_CM = 400.0f;
  constexpr float NO_DISTANCE_CM = 400.0f;

  // ---- Temporary Jetson LiDAR-only test profile ----
  // true: bypass only the ultrasonic MANUAL movement veto; disable MODE AUTO.
  // false: restore the original normal firmware behavior after recompiling.
  // This firmware has no LiDAR subscriber and cannot check Jetson scan health.
  constexpr bool JETSON_LIDAR_ONLY_TEST = true;

  // ---- Behavior switches ----
  constexpr bool AUTO_ON_BOOT = false;              // true = standalone robot
  constexpr bool ALLOW_BLIND_REVERSE = true;        // MANUAL reverse, no back sonar
  constexpr bool REQUIRE_FORWARD_COVERAGE = false;  // forward needs fresh front?
  constexpr bool REQUIRE_SIDES_FOR_SPIN = false;    // MANUAL spin needs fresh sides?
  constexpr bool EMIT_EXTRA_TELEMETRY = false;      // original ODOM/ENC/STATE lines
  constexpr bool DEBUG_DEFAULT = false;             // DBG| lines at boot

  // ---- Stop thresholds (cm) ----
  constexpr float FRONT_STOP_CM = 40.0f;   // base; grows with speed
  constexpr float SIDE_STOP_CM  = 18.0f;   // sweeping toward a side while moving
  constexpr float ROTATE_SIDE_STOP_CM = 25.0f;  // MANUAL spin veto; AUTO slow-down

  // Stopping margin added to FRONT_STOP: COAST_CM + speed * latency.
  constexpr float COAST_CM = 3.0f;
  constexpr float STOP_LATENCY_S = 0.5f;

  // Motion classification
  constexpr float MIN_TRANSLATE_MPS = 0.02f;  // below this, w is an in-place spin
  constexpr float YAW_DEADBAND = 0.05f;       // |w| below this counts as straight

  // ---- Basic autonomous driving ----
  constexpr float AUTO_FORWARD_MPS = 0.15f;
  constexpr float AUTO_MIN_FORWARD_MPS = 0.03f;
  constexpr float AUTO_TURN_RADS = 0.65f;

  constexpr float AUTO_TURN_CM = 50.0f;       // start spinning at/below this front reading
  constexpr float AUTO_TURN_HYST_CM = 10.0f;  // keep spinning until front >= TURN + HYST
  constexpr float FRONT_SLOW_CM = 80.0f;      // full speed at/above this front reading

  // Spin-rate scaling when a side is close
  constexpr float SIDE_SLOW_CM = 45.0f;
  constexpr float TURN_MIN_SCALE = 0.3f;

  // Steering away from a close side while driving
  constexpr float SIDE_REPEL_CM = 35.0f;
  constexpr float SIDE_REPEL_GAIN = 0.02f;    // rad/s per cm inside REPEL range
  constexpr float SIDE_BALANCE_GAIN = 0.006f; // rad/s per cm of left-right difference
  constexpr float AUTO_MAX_STEER_RADS = 0.4f;
}

static_assert(!Config::JETSON_LIDAR_ONLY_TEST || !Config::AUTO_ON_BOOT,
              "LiDAR-only test requires AUTO_ON_BOOT=false");

static_assert(Config::WHEELBASE_M > 0 && Config::MAX_WHEEL_MPS > 0,
              "Invalid geometry");
static_assert(Config::LEFT_COUNTS_PER_REV > 0 &&
              Config::RIGHT_COUNTS_PER_REV > 0,
              "Counts per revolution must be positive");
static_assert(Config::PWM_LIMIT <= 255 &&
              Config::PWM_BREAKAWAY < Config::PWM_LIMIT,
              "Invalid 8-bit PWM limits");
static_assert(Config::DRIVE_PWM_MIN <= Config::PWM_LIMIT &&
              Config::SPIN_PWM_MIN <= Config::PWM_LIMIT,
              "AUTO PWM floors must not exceed PWM_LIMIT");
static_assert(Config::FRONT_STOP_CM < Config::AUTO_TURN_CM &&
              Config::AUTO_TURN_CM < Config::FRONT_SLOW_CM,
              "Front thresholds must satisfy STOP < TURN < SLOW");
static_assert(Config::SIDE_STOP_CM < Config::ROTATE_SIDE_STOP_CM &&
              Config::ROTATE_SIDE_STOP_CM < Config::SIDE_SLOW_CM,
              "Side thresholds must satisfy STOP < ROTATE < SLOW");
static_assert(Config::AUTO_MIN_FORWARD_MPS > Config::MIN_TRANSLATE_MPS &&
              Config::AUTO_MIN_FORWARD_MPS <= Config::AUTO_FORWARD_MPS,
              "AUTO forward speed must count as translation");

// ============================================================
// TYPES AND SHARED STATE
// ============================================================

enum Direction : uint8_t {
  FRONT = 0,
  LEFT = 1,
  RIGHT = 2,
  BACK = 3,
  DIRECTIONS = 4
};

enum class DriveMode : uint8_t {
  IDLE,
  MANUAL,
  RAW_PWM,
  AUTO
};

struct UltrasonicSpec {
  bool enabled;
  int trig;
  int echo;
};

// {enabled, TRIG GPIO, ECHO GPIO}
static const UltrasonicSpec ultrasonic[DIRECTIONS] = {
  {true,  10, 11},   // FRONT
  {true,   6,  3},   // LEFT
  {true,  38, 39},   // RIGHT
  {false, 41, 42}    // BACK (not used in v4)
};

struct DistanceSample {
  bool valid = false;
  uint32_t stamp = 0;
  float cm = Config::NO_DISTANCE_CM;
};

struct SensorState {
  DistanceSample us[DIRECTIONS];
};

struct Clearance {
  bool known = false;
  float cm = Config::NO_DISTANCE_CM;   // stays 400 when unknown
};

// Last three raw readings of one sonar, used for the median filter.
struct SonarFilter {
  float cm[3] = {Config::NO_DISTANCE_CM, Config::NO_DISTANCE_CM,
                 Config::NO_DISTANCE_CM};
  bool ok[3] = {false, false, false};
  uint8_t idx = 0;
  uint8_t count = 0;
};

static portMUX_TYPE encoderMux = portMUX_INITIALIZER_UNLOCKED;
static portMUX_TYPE sensorMux  = portMUX_INITIALIZER_UNLOCKED;

static SensorState sharedSensors;

static DriveMode driveMode = DriveMode::IDLE;

static bool hardwareOK = false;

static float vCommand = 0.0f;
static float wCommand = 0.0f;

static int rawLeft = 0;
static int rawRight = 0;

static int dutyLeft = 0;
static int dutyRight = 0;

static uint32_t lastCommandMs = 0;

// AUTO state (touched only from the control loop)
static bool autoEnabled = Config::AUTO_ON_BOOT;  // restart AUTO whenever idle
static bool autoTurning = false;
static float autoTurnSign = 1.0f;

// What the control loop decided this tick (for DBG lines)
static float moveV = 0.0f;
static float moveW = 0.0f;
static bool  moveBlocked = false;
static const char *autoReason = "";
static const char *vetoReason = "";

static bool debugOn = Config::DEBUG_DEFAULT;

static char rxLine[96];
static size_t rxUsed = 0;
static bool discardLine = false;

// ============================================================
// MOTOR DRIVER
// ============================================================

class Motor {
public:
  Motor(int pwm, int in1, int in2, int sign)
      : pwm_(pwm), in1_(in1), in2_(in2), sign_(sign) {}

  bool begin() {
    pinMode(in1_, OUTPUT);
    pinMode(in2_, OUTPUT);
    pinMode(pwm_, OUTPUT);

    digitalWrite(in1_, LOW);
    digitalWrite(in2_, LOW);
    digitalWrite(pwm_, LOW);

    ready_ = ledcAttach(pwm_, Config::PWM_HZ, Config::PWM_BITS);

    if (ready_) {
      ledcWrite(pwm_, 0);
    }

    return ready_;
  }

  void writeSigned(int pwm) {
    if (!ready_) return;

    pwm = constrain(pwm, -Config::PWM_LIMIT, Config::PWM_LIMIT);
    pwm *= sign_;

    // Remove drive before changing direction pins.
    ledcWrite(pwm_, 0);

    digitalWrite(in1_, pwm > 0 ? HIGH : LOW);
    digitalWrite(in2_, pwm < 0 ? HIGH : LOW);

    ledcWrite(pwm_, abs(pwm));
  }

  void stop() {
    writeSigned(0);
  }

private:
  int pwm_;
  int in1_;
  int in2_;
  int sign_;
  bool ready_ = false;
};

// ============================================================
// WHEEL ENCODER
// ============================================================

class Encoder {
public:
  Encoder(int a, int b, int sign)
      : a_(a), b_(b), sign_(sign) {}

  void begin() {
    pinMode(a_, INPUT_PULLUP);
    pinMode(b_, INPUT_PULLUP);

    attachInterruptArg(
        digitalPinToInterrupt(a_),
        interrupt,
        this,
        RISING
    );
  }

  // Caller must hold encoderMux.
  int64_t countUnlocked() const {
    return count_;
  }

private:
  static void IRAM_ATTR interrupt(void *arg);

  int a_;
  int b_;
  int sign_;

  volatile int64_t count_ = 0;
};

void IRAM_ATTR Encoder::interrupt(void *arg) {
  Encoder *self = static_cast<Encoder *>(arg);

  int step = gpio_get_level(
      static_cast<gpio_num_t>(self->b_)
  ) ? 1 : -1;

  portENTER_CRITICAL_ISR(&encoderMux);
  self->count_ += step * self->sign_;
  portEXIT_CRITICAL_ISR(&encoderMux);
}

// ============================================================
// ODOMETRY
// ============================================================

class Odometry {
public:
  double x = 0.0;
  double y = 0.0;
  double theta = 0.0;

  double v = 0.0;
  double w = 0.0;

  double path = 0.0;

  double leftDistance = 0.0;
  double rightDistance = 0.0;

  void begin(int64_t l, int64_t r, uint32_t now) {
    lastL_ = l;
    lastR_ = r;
    lastMs_ = now;
  }

  void reset(int64_t l, int64_t r, uint32_t now) {
    x = y = theta = 0.0;
    v = w = path = 0.0;
    leftDistance = rightDistance = 0.0;

    begin(l, r, now);
  }

  void update(int64_t l, int64_t r, uint32_t now) {
    uint32_t elapsed = now - lastMs_;

    if (elapsed == 0) return;

    const double dl =
        (l - lastL_) *
        (PI * Config::LEFT_WHEEL_DIAMETER_M) /
        Config::LEFT_COUNTS_PER_REV;

    const double dr =
        (r - lastR_) *
        (PI * Config::RIGHT_WHEEL_DIAMETER_M) /
        Config::RIGHT_COUNTS_PER_REV;

    const double ds = 0.5 * (dl + dr);

    const double dtheta = (dr - dl) / Config::WHEELBASE_M;

    // Exact constant-curvature integration.
    const double half = 0.5 * dtheta;

    const double sinc =
        fabs(half) < 1e-9 ? 1.0 : sin(half) / half;

    x += ds * sinc * cos(theta + half);
    y += ds * sinc * sin(theta + half);

    theta = atan2(sin(theta + dtheta), cos(theta + dtheta));

    v = ds * 1000.0 / elapsed;
    w = dtheta * 1000.0 / elapsed;

    // Center travel; an in-place pivot adds zero.
    path += fabs(ds);

    leftDistance += dl;
    rightDistance += dr;

    lastL_ = l;
    lastR_ = r;
    lastMs_ = now;
  }

private:
  int64_t lastL_ = 0;
  int64_t lastR_ = 0;

  uint32_t lastMs_ = 0;
};

// ============================================================
// HARDWARE OBJECTS
// ============================================================

static Motor leftMotor(
    Config::LEFT_PWM, Config::LEFT_IN1, Config::LEFT_IN2,
    Config::LEFT_MOTOR_SIGN
);

static Motor rightMotor(
    Config::RIGHT_PWM, Config::RIGHT_IN1, Config::RIGHT_IN2,
    Config::RIGHT_MOTOR_SIGN
);

static Encoder leftEnc(
    Config::LEFT_ENC_A, Config::LEFT_ENC_B, Config::LEFT_ENCODER_SIGN
);

static Encoder rightEnc(
    Config::RIGHT_ENC_A, Config::RIGHT_ENC_B, Config::RIGHT_ENCODER_SIGN
);

static Odometry odom;

// ============================================================
// FUNCTION DECLARATIONS
// ============================================================

static void readCounts(int64_t &l, int64_t &r);
static void copySensors(SensorState &state);
static bool fresh(const DistanceSample &sample, uint32_t now);
static Clearance clearance(const SensorState &state, Direction dir, uint32_t now);
static bool checkPinAssignments();
static DistanceSample readUltrasonic(const UltrasonicSpec &spec);
static DistanceSample filterSample(SonarFilter &filter, const DistanceSample &raw);
static void sensorTask(void *arg);
static int slew(int current, int target);
static int speedToPwm(float speed);
static void mixWheels(float v, float w, float &left, float &right);
static void resetAuto();
static void stopRobot();
static float stopExtraCm(float speed);
static float sideTurnScale(float sideCm);
static void runAuto(const SensorState &sensors, uint32_t now, float &v, float &w);
static bool proximityAllows(const SensorState &sensors, uint32_t now,
                            float v, float w, bool isAuto);
static void controlTick(uint32_t now);
static void processLine(char *line);
static void pollSerial();
static void emitLine(const char *line);
static const char *modeName();
static const char *describeMove();
static void publishTelemetry(uint32_t now);
static void publishDebug(uint32_t now);
static void checkStuck(uint32_t now);

// ============================================================
// ENCODER ACCESS
// ============================================================

static void readCounts(int64_t &l, int64_t &r) {
  portENTER_CRITICAL(&encoderMux);

  l = leftEnc.countUnlocked();
  r = rightEnc.countUnlocked();

  portEXIT_CRITICAL(&encoderMux);
}

// ============================================================
// SENSOR STATE ACCESS
// ============================================================

static void copySensors(SensorState &state) {
  portENTER_CRITICAL(&sensorMux);

  state = sharedSensors;

  portEXIT_CRITICAL(&sensorMux);
}

static bool fresh(const DistanceSample &sample, uint32_t now) {
  return sample.valid &&
         uint32_t(now - sample.stamp) <= Config::SENSOR_STALE_MS;
}

static Clearance clearance(const SensorState &state, Direction dir, uint32_t now) {
  Clearance out;

  const DistanceSample &sample = state.us[dir];

  if (fresh(sample, now)) {
    out.known = true;
    out.cm = sample.cm;
  }

  return out;
}

// ============================================================
// PIN VALIDATION
// ============================================================

static bool checkPinAssignments() {
  int pins[24];
  size_t n = 0;

  const int base[] = {
    Config::LEFT_PWM, Config::LEFT_IN1, Config::LEFT_IN2,
    Config::RIGHT_PWM, Config::RIGHT_IN1, Config::RIGHT_IN2,
    Config::LEFT_ENC_A, Config::LEFT_ENC_B,
    Config::RIGHT_ENC_A, Config::RIGHT_ENC_B
  };

  for (int pin : base) {
    pins[n++] = pin;
  }

  for (const auto &spec : ultrasonic) {
    if (!spec.enabled) continue;

    pins[n++] = spec.trig;
    pins[n++] = spec.echo;
  }

  for (size_t i = 0; i < n; ++i) {
    if (!GPIO_IS_VALID_GPIO(pins[i])) {
      return false;
    }

    for (size_t j = 0; j < i; ++j) {
      if (pins[i] == pins[j]) {
        return false;
      }
    }
  }

  const int outputs[] = {
    Config::LEFT_PWM, Config::LEFT_IN1, Config::LEFT_IN2,
    Config::RIGHT_PWM, Config::RIGHT_IN1, Config::RIGHT_IN2
  };

  for (int pin : outputs) {
    if (!GPIO_IS_VALID_OUTPUT_GPIO(pin)) {
      return false;
    }
  }

  for (const auto &spec : ultrasonic) {
    if (!spec.enabled) continue;

    if (!GPIO_IS_VALID_OUTPUT_GPIO(spec.trig)) {
      return false;
    }
  }

  return true;
}

// ============================================================
// ULTRASONIC SENSOR READING
// ============================================================

static DistanceSample readUltrasonic(const UltrasonicSpec &spec) {
  DistanceSample sample;

  digitalWrite(spec.trig, LOW);
  delayMicroseconds(2);

  digitalWrite(spec.trig, HIGH);
  delayMicroseconds(10);

  digitalWrite(spec.trig, LOW);

  const unsigned long duration =
      pulseIn(spec.echo, HIGH, Config::ULTRA_TIMEOUT_US);

  sample.stamp = millis();

  // No echo is reported to the Jetson as VALID:0, never as a distance.
  // (AUTO treats an unknown sensor as clear internally; see clearance().)
  if (duration == 0) {
    sample.valid = false;
    return sample;
  }

  const float cm = duration * 0.0343f * 0.5f;

  if (cm < Config::ULTRA_MIN_CM) {
    // Closer than the sensor's minimum range: a very close object.
    sample.valid = true;
    sample.cm = Config::ULTRA_MIN_CM;
  } else if (cm <= Config::ULTRA_MAX_CM) {
    sample.valid = true;
    sample.cm = cm;
  }

  return sample;
}

// Median of the last three readings. Needs at least two valid readings.
// With exactly two valid readings the smaller (closer) one is used.
static DistanceSample filterSample(SonarFilter &filter, const DistanceSample &raw) {
  filter.cm[filter.idx] = raw.cm;
  filter.ok[filter.idx] = raw.valid;
  filter.idx = (filter.idx + 1) % 3;

  if (filter.count < 3) {
    filter.count++;
  }

  float vals[3];
  int n = 0;

  for (uint8_t i = 0; i < filter.count; ++i) {
    if (filter.ok[i]) {
      vals[n++] = filter.cm[i];
    }
  }

  // Insertion sort, ascending.
  for (int i = 1; i < n; ++i) {
    float key = vals[i];
    int j = i - 1;

    while (j >= 0 && vals[j] > key) {
      vals[j + 1] = vals[j];
      --j;
    }

    vals[j + 1] = key;
  }

  DistanceSample out;

  out.stamp = raw.stamp;

  if (n >= 2) {
    out.valid = true;
    out.cm = (n == 3) ? vals[1] : vals[0];
  }

  return out;
}

// ============================================================
// SENSOR TASK
// ============================================================

static void sensorTask(void *) {
  // This task exclusively performs ultrasonic measurements.
  // No shared lock is held during pulseIn().

  SonarFilter filters[DIRECTIONS];

  uint32_t lastPing = millis() - Config::ULTRA_PING_SPACING_MS;

  size_t nextUS = 0;

  while (true) {
    uint32_t now = millis();

    if (uint32_t(now - lastPing) >= Config::ULTRA_PING_SPACING_MS) {

      for (size_t tries = 0; tries < DIRECTIONS; ++tries) {

        size_t i = nextUS;

        nextUS = (nextUS + 1) % DIRECTIONS;

        if (!ultrasonic[i].enabled) {
          continue;
        }

        lastPing = millis();

        DistanceSample raw = readUltrasonic(ultrasonic[i]);
        DistanceSample filtered = filterSample(filters[i], raw);

        portENTER_CRITICAL(&sensorMux);
        sharedSensors.us[i] = filtered;
        portEXIT_CRITICAL(&sensorMux);

        break;
      }
    }

    vTaskDelay(pdMS_TO_TICKS(2));
  }
}

// ============================================================
// MOTOR CONTROL HELPERS
// ============================================================

static int slew(int current, int target) {
  // Pass through zero before reversing direction.
  if ((current > 0 && target < 0) ||
      (current < 0 && target > 0)) {
    target = 0;
  }

  int delta = constrain(
      target - current,
      -Config::PWM_SLEW_PER_TICK,
      Config::PWM_SLEW_PER_TICK
  );

  return current + delta;
}

static int speedToPwm(float speed) {
  if (fabsf(speed) < 0.001f) {
    return 0;
  }

  float ratio = fminf(1.0f, fabsf(speed) / Config::MAX_WHEEL_MPS);

  int pwm = Config::PWM_BREAKAWAY +
      lroundf(ratio * (Config::PWM_LIMIT - Config::PWM_BREAKAWAY));

  return speed < 0 ? -pwm : pwm;
}

static void mixWheels(float v, float w, float &left, float &right) {
  // Positive angular velocity means a left turn.
  left = v - w * Config::WHEELBASE_M * 0.5f;
  right = v + w * Config::WHEELBASE_M * 0.5f;

  float peak = fmaxf(fabsf(left), fabsf(right));

  if (peak > Config::MAX_WHEEL_MPS) {
    float scale = Config::MAX_WHEEL_MPS / peak;

    left *= scale;
    right *= scale;
  }
}

static void resetAuto() {
  autoTurning = false;
  autoTurnSign = 1.0f;
  autoReason = "";
}

static void stopRobot() {
  driveMode = DriveMode::IDLE;

  vCommand = 0.0f;
  wCommand = 0.0f;

  rawLeft = 0;
  rawRight = 0;

  dutyLeft = 0;
  dutyRight = 0;

  resetAuto();

  leftMotor.stop();
  rightMotor.stop();
}

// ============================================================
// STOPPING MARGIN AND TURN SCALING
// ============================================================

// Extra distance to keep from an obstacle in the direction of travel:
// coast distance plus the distance covered during sensor latency.
static float stopExtraCm(float speed) {
  float s = fabsf(speed);

  if (s < 0.001f) {
    return 0.0f;
  }

  return Config::COAST_CM + s * 100.0f * Config::STOP_LATENCY_S;
}

// 1.0 with plenty of side room, falling to TURN_MIN_SCALE at the
// ROTATE_SIDE_STOP_CM distance. Slows the AUTO spin only; never blocks it.
static float sideTurnScale(float sideCm) {
  float s = (sideCm - Config::ROTATE_SIDE_STOP_CM) /
            (Config::SIDE_SLOW_CM - Config::ROTATE_SIDE_STOP_CM);

  return constrain(s, Config::TURN_MIN_SCALE, 1.0f);
}

// ============================================================
// AUTONOMOUS OBSTACLE AVOIDANCE
// ============================================================

// Unknown sensors read 400 cm (clear), so a missing reading never stops
// AUTO. Front blocked: spin in place toward the more open side until the
// front is clear. Front clear: drive forward and steer gently.
static void runAuto(const SensorState &sensors, uint32_t now, float &v, float &w) {
  v = 0.0f;
  w = 0.0f;

  Clearance f = clearance(sensors, FRONT, now);
  Clearance l = clearance(sensors, LEFT, now);
  Clearance r = clearance(sensors, RIGHT, now);

  // Keep spinning until the front is clearly open (hysteresis).
  if (autoTurning &&
      f.cm >= Config::AUTO_TURN_CM + Config::AUTO_TURN_HYST_CM) {
    autoTurning = false;
  }

  // Front blocked: pick a spin direction toward the more open side.
  if (!autoTurning && f.cm <= Config::AUTO_TURN_CM) {
    autoTurning = true;
    autoTurnSign = (l.cm >= r.cm) ? 1.0f : -1.0f;
    autoReason = "front blocked: start spin toward more open side";
  } else if (autoTurning) {
    autoReason = "spinning: holding turn until front is clear";
  }

  if (autoTurning) {
    // Slow the spin as either side gets closer.
    const float scale = fminf(sideTurnScale(l.cm), sideTurnScale(r.cm));

    w = autoTurnSign * Config::AUTO_TURN_RADS * scale;

    return;
  }

  autoReason = "front clear: drive, steer toward open side";

  // Front is clear: drive, slowing as the front obstacle approaches.
  const float frontScale = constrain(
      (f.cm - Config::AUTO_TURN_CM) /
      (Config::FRONT_SLOW_CM - Config::AUTO_TURN_CM),
      0.0f, 1.0f
  );

  v = fmaxf(Config::AUTO_FORWARD_MPS * frontScale,
            Config::AUTO_MIN_FORWARD_MPS);

  // Steer toward the more open side, and push away from a close side.
  // Positive w is a left turn, so a close left side pushes negative.
  float steer = (l.cm - r.cm) * Config::SIDE_BALANCE_GAIN;

  if (l.cm < Config::SIDE_REPEL_CM) {
    steer -= (Config::SIDE_REPEL_CM - l.cm) * Config::SIDE_REPEL_GAIN;
  }

  if (r.cm < Config::SIDE_REPEL_CM) {
    steer += (Config::SIDE_REPEL_CM - r.cm) * Config::SIDE_REPEL_GAIN;
  }

  w = constrain(steer, -Config::AUTO_MAX_STEER_RADS, Config::AUTO_MAX_STEER_RADS);

  // Never command a steer toward a side the proximity check would block.
  if (w > 0.0f && l.cm <= Config::SIDE_STOP_CM) {
    w = 0.0f;
  }

  if (w < 0.0f && r.cm <= Config::SIDE_STOP_CM) {
    w = 0.0f;
  }
}

// ============================================================
// PROXIMITY SAFETY CHECKS
// ============================================================

static bool proximityAllows(const SensorState &sensors, uint32_t now,
                            float v, float w, bool isAuto) {
  Clearance f = clearance(sensors, FRONT, now);
  Clearance l = clearance(sensors, LEFT, now);
  Clearance r = clearance(sensors, RIGHT, now);

  vetoReason = "";

  // Reverse: AUTO never reverses. MANUAL reverse is allowed without a
  // back sensor only when ALLOW_BLIND_REVERSE is set.
  if (v < 0.0f) {
    if (isAuto || !Config::ALLOW_BLIND_REVERSE) {
      vetoReason = "reverse not allowed";
      return false;
    }
  }

  // Test profile: obstacle decisions belong to the Jetson. Skip sonar
  // vetoes only for host MANUAL velocity commands. The reverse policy
  // above, and the watchdog/STOP/hardware checks outside this function,
  // remain in force. Unknown sonar readings still report VALID:0.
  if (Config::JETSON_LIDAR_ONLY_TEST && !isAuto) {
    return true;
  }

  // Forward movement: stop when a fresh front reading is too close.
  if (v > 0.0f) {
    if (f.known &&
        f.cm <= Config::FRONT_STOP_CM + stopExtraCm(v)) {
      vetoReason = "front too close";
      return false;
    }

    if (!f.known && Config::REQUIRE_FORWARD_COVERAGE) {
      vetoReason = "no fresh front reading";
      return false;
    }
  }

  if (fabsf(w) > Config::YAW_DEADBAND) {
    if (fabsf(v) < Config::MIN_TRANSLATE_MPS) {
      // In-place spin. AUTO spins are never vetoed (they only slow down).
      if (!isAuto) {
        const bool leftBad = l.known ? (l.cm <= Config::ROTATE_SIDE_STOP_CM)
                                     : Config::REQUIRE_SIDES_FOR_SPIN;
        const bool rightBad = r.known ? (r.cm <= Config::ROTATE_SIDE_STOP_CM)
                                      : Config::REQUIRE_SIDES_FOR_SPIN;

        if (leftBad || rightBad) {
          vetoReason = "spin: side too close";
          return false;
        }
      }
    } else {
      // Turning while moving: only the side being swept toward matters.
      // Forward, a left turn (w > 0) sweeps left. Reversing, it sweeps right.
      const bool sweepsLeft = (v > 0.0f) ? (w > 0.0f) : (w < 0.0f);

      if (sweepsLeft) {
        if (l.known && l.cm <= Config::SIDE_STOP_CM) {
          vetoReason = "left side too close";
          return false;
        }
      } else {
        if (r.known && r.cm <= Config::SIDE_STOP_CM) {
          vetoReason = "right side too close";
          return false;
        }
      }
    }
  }

  return true;
}

// ============================================================
// CONTROL LOOP TICK
// ============================================================

static void controlTick(uint32_t now) {
  int64_t l, r;

  readCounts(l, r);
  odom.update(l, r, now);

  moveV = 0.0f;
  moveW = 0.0f;
  moveBlocked = false;

  if (!hardwareOK) {
    stopRobot();
    return;
  }

  if (driveMode == DriveMode::IDLE) {
    return;
  }

  // Manual and raw PWM commands expire automatically.
  if ((driveMode == DriveMode::MANUAL ||
       driveMode == DriveMode::RAW_PWM) &&
      uint32_t(now - lastCommandMs) > Config::CMD_TIMEOUT_MS) {

    stopRobot();
    return;
  }

  int targetL = 0;
  int targetR = 0;

  if (driveMode == DriveMode::RAW_PWM) {
    // Raw PWM is for controlled, wheel-lifted calibration.
    // It intentionally bypasses proximity checks.
    targetL = rawLeft;
    targetR = rawRight;
  } else {
    SensorState sensors;

    copySensors(sensors);

    const bool isAuto = (driveMode == DriveMode::AUTO);

    float v = vCommand;
    float w = wCommand;

    if (isAuto) {
      runAuto(sensors, now, v, w);
    }

    moveV = v;
    moveW = w;

    if (!proximityAllows(sensors, now, v, w, isAuto)) {
      moveBlocked = (fabsf(v) > 0.0f || fabsf(w) > 0.0f);

      dutyLeft = 0;
      dutyRight = 0;

      leftMotor.stop();
      rightMotor.stop();

      return;
    }

    float vl, vr;

    mixWheels(v, w, vl, vr);

    targetL = speedToPwm(vl);
    targetR = speedToPwm(vr);

    // AUTO only: never command a PWM too low to move the robot.
    // MANUAL (Jetson) commands are passed through unchanged.
    if (isAuto) {
      const bool spinning = fabsf(v) < Config::MIN_TRANSLATE_MPS;
      const int floorPwm = spinning ? Config::SPIN_PWM_MIN
                                    : Config::DRIVE_PWM_MIN;

      if (targetL != 0) {
        targetL = (targetL > 0 ? 1 : -1) * max(abs(targetL), floorPwm);
      }

      if (targetR != 0) {
        targetR = (targetR > 0 ? 1 : -1) * max(abs(targetR), floorPwm);
      }
    }

    // AUTO stops immediately when no motion is selected.
    if (isAuto && targetL == 0 && targetR == 0) {

      dutyLeft = 0;
      dutyRight = 0;

      leftMotor.stop();
      rightMotor.stop();

      return;
    }
  }

  dutyLeft = slew(dutyLeft, targetL);
  dutyRight = slew(dutyRight, targetR);

  leftMotor.writeSigned(dutyLeft);
  rightMotor.writeSigned(dutyRight);
}

// ============================================================
// SERIAL OUTPUT
// ============================================================

// Main-loop-owned queue. Sensor task never writes serial output.
// Keep control replies separate from low-priority telemetry admission:
// a full telemetry budget still leaves 512 bytes for ACK/ERR/READY/PROFILE.
static constexpr size_t SERIAL_TX_QUEUE_SIZE = 2048;
static constexpr size_t SERIAL_TX_REPLY_RESERVE = 512;
static constexpr size_t SERIAL_TX_CHUNK_SIZE = 64;
static char serialTxQueue[SERIAL_TX_QUEUE_SIZE];
static size_t serialTxHead = 0;
static size_t serialTxTail = 0;
static size_t serialTxCount = 0;

static void emitLine(const char *line) {
  const size_t n = strlen(line);
  const bool telemetry = !strncmp(line, "US|", 3) ||
                         !strncmp(line, "DBG|", 4) ||
                         !strncmp(line, "ODOM ", 5) ||
                         !strncmp(line, "ENC ", 4) ||
                         !strncmp(line, "STATE ", 6);
  const size_t limit = telemetry
      ? SERIAL_TX_QUEUE_SIZE - SERIAL_TX_REPLY_RESERVE
      : SERIAL_TX_QUEUE_SIZE;

  // Drop only complete records if the software queue is saturated.
  // Never insert a partial line that could corrupt the next control reply.
  if (n > limit || serialTxCount > limit - n) return;

  for (size_t i = 0; i < n; ++i) {
    serialTxQueue[serialTxHead] = line[i];
    serialTxHead = (serialTxHead + 1) % SERIAL_TX_QUEUE_SIZE;
  }
  serialTxCount += n;
}

static void serviceSerialTx() {
  if (serialTxCount == 0) return;
  const int available = Serial.availableForWrite();
  if (available <= 0) return;

  size_t n = min(serialTxCount, SERIAL_TX_QUEUE_SIZE - serialTxTail);
  n = min(n, static_cast<size_t>(available));
  n = min(n, SERIAL_TX_CHUNK_SIZE);
  const size_t written = Serial.write(
      reinterpret_cast<const uint8_t *>(serialTxQueue + serialTxTail), n);
  const size_t consumed = min(written, n);
  serialTxTail = (serialTxTail + consumed) % SERIAL_TX_QUEUE_SIZE;
  serialTxCount -= consumed;
}

// ============================================================
// TELEMETRY (original Jetson-compatible format)
// ============================================================

static void publishTelemetry(uint32_t now) {
  char line[192];

  if (Config::EMIT_EXTRA_TELEMETRY) {
    snprintf(
        line, sizeof(line),
        "ODOM x %.4f y %.4f th %.4f v %.3f w %.3f\n",
        odom.x, odom.y, odom.theta, odom.v, odom.w
    );

    emitLine(line);

    int64_t l, r;

    readCounts(l, r);

    snprintf(line, sizeof(line), "ENC L %lld R %lld\n",
             (long long)l, (long long)r);

    emitLine(line);

    snprintf(
        line, sizeof(line),
        "STATE mode %u pwmL %d pwmR %d ok %d\n",
        static_cast<unsigned>(driveMode),
        dutyLeft, dutyRight, hardwareOK ? 1 : 0
    );

    emitLine(line);
  }

  SensorState sensors;

  copySensors(sensors);

  static const char *const names[] = {"FRONT", "LEFT", "RIGHT", "BACK"};

  for (size_t i = 0; i < DIRECTIONS; ++i) {
    if (!ultrasonic[i].enabled) {
      continue;
    }

    const DistanceSample &s = sensors.us[i];

    bool valid = fresh(s, now);

    snprintf(
        line, sizeof(line),
        "US|ID:%s|T:%lu|VALID:%d|CM:%.1f\n",
        names[i],
        (unsigned long)s.stamp,
        valid ? 1 : 0,
        valid ? s.cm : Config::NO_DISTANCE_CM
    );

    emitLine(line);
  }
}

// ============================================================
// DEBUG OUTPUT (only when DEBUG 1; every line starts with "DBG|")
// ============================================================

static const char *modeName() {
  switch (driveMode) {
    case DriveMode::IDLE:    return "IDLE";
    case DriveMode::MANUAL:  return "MANUAL";
    case DriveMode::RAW_PWM: return "RAW_PWM";
    case DriveMode::AUTO:    return "AUTO";
  }
  return "?";
}

static const char *describeMove() {
  if (!hardwareOK) return "HARDWARE ERROR";
  if (driveMode == DriveMode::IDLE) return "STOPPED (IDLE)";
  if (driveMode == DriveMode::RAW_PWM) return "RAW PWM (no checks)";
  if (moveBlocked) return "BLOCKED BY VETO";

  const bool fwd   = moveV >=  Config::MIN_TRANSLATE_MPS;
  const bool rev   = moveV <= -Config::MIN_TRANSLATE_MPS;
  const bool left  = moveW >  Config::YAW_DEADBAND;
  const bool right = moveW < -Config::YAW_DEADBAND;

  if (fwd)  return left ? "FORWARD, STEER LEFT"
                 : right ? "FORWARD, STEER RIGHT" : "FORWARD";
  if (rev)  return "REVERSE";
  if (left) return "SPIN LEFT";
  if (right) return "SPIN RIGHT";
  return "NO MOTION COMMANDED";
}

static void sonarText(char *out, size_t size, const DistanceSample &s, uint32_t now) {
  if (fresh(s, now)) {
    snprintf(out, size, "%.0f", s.cm);
  } else {
    snprintf(out, size, "noecho");
  }
}

static void publishDebug(uint32_t now) {
  SensorState sensors;
  copySensors(sensors);

  char f[10], l[10], r[10];

  sonarText(f, sizeof(f), sensors.us[FRONT], now);
  sonarText(l, sizeof(l), sensors.us[LEFT], now);
  sonarText(r, sizeof(r), sensors.us[RIGHT], now);

  int64_t el, er;
  readCounts(el, er);

  const char *why = "";

  if (driveMode == DriveMode::AUTO) {
    why = moveBlocked ? vetoReason : autoReason;
  } else if (driveMode == DriveMode::MANUAL) {
    why = moveBlocked ? vetoReason : "host command";
  }

  char line[320];

  snprintf(
      line, sizeof(line),
      "DBG|T:%lu|MODE:%s|DOING:%s|WHY:%s|F:%s|L:%s|R:%s|V:%.2f|W:%.2f|"
      "PWM:%d/%d|AUTOEN:%d|ENC:%lld/%lld|TX_QUEUE:1|LIDAR_ONLY:%d|SONAR_VETO:%d\n",
      (unsigned long)now, modeName(), describeMove(), why,
      f, l, r, moveV, moveW, dutyLeft, dutyRight,
      autoEnabled ? 1 : 0, (long long)el, (long long)er,
      Config::JETSON_LIDAR_ONLY_TEST ? 1 : 0,
      Config::JETSON_LIDAR_ONLY_TEST ? 0 : 1
  );

  emitLine(line);
}

// Prints one DBG line when AUTO has produced no wheel motion for 1 s.
static void checkStuck(uint32_t now) {
  static uint32_t winStart = 0;
  static uint32_t lastReport = 0;
  static int64_t winL = 0, winR = 0;

  int64_t l, r;
  readCounts(l, r);

  const bool moved =
      llabs((long long)(l - winL)) + llabs((long long)(r - winR)) >= 3;

  if (driveMode != DriveMode::AUTO || moved) {
    winStart = now;
    winL = l;
    winR = r;
    return;
  }

  if (uint32_t(now - winStart) < 1000 || uint32_t(now - lastReport) < 1000) {
    return;
  }

  lastReport = now;

  const char *why;

  if (dutyLeft == 0 && dutyRight == 0) {
    why = moveBlocked ? "VETO (duty 0)" : "NO MOTION CHOSEN (duty 0)";
  } else {
    why = "STALL (duty applied, wheels not turning)";
  }

  char line[160];

  snprintf(line, sizeof(line),
           "DBG|STUCK:%s|PWM:%d/%d|ENC:%lld/%lld\n",
           why, dutyLeft, dutyRight, (long long)l, (long long)r);

  emitLine(line);
}

// ============================================================
// SERIAL COMMAND PROCESSING
// ============================================================

static void processLine(char *line) {
  while (isspace(static_cast<unsigned char>(*line))) {
    ++line;
  }

  size_t len = strlen(line);

  while (len && isspace(static_cast<unsigned char>(line[len - 1]))) {
    line[--len] = '\0';
  }

  if (!len) {
    return;
  }

  // STOP (also disables AUTO auto-restart)
  if (!strcmp(line, "STOP") || !strcmp(line, "S")) {
    autoEnabled = false;
    stopRobot();
    emitLine("ACK STOP\n");
    return;
  }

  // ZERO odometry
  if (!strcmp(line, "ZERO")) {
    autoEnabled = false;
    stopRobot();

    int64_t l, r;

    readCounts(l, r);

    odom.reset(l, r, millis());

    emitLine("ACK ZERO\n");
    return;
  }

  // STATUS: advertise the compiled profile before sensor telemetry.
  if (!strcmp(line, "STATUS")) {
    emitLine(Config::JETSON_LIDAR_ONLY_TEST
        ? "PROFILE|LIDAR_ONLY:1|SONAR_VETO:0|CMD_TIMEOUT_MS:500|AUTO:DISABLED|TX_QUEUE:1\n"
        : "PROFILE|LIDAR_ONLY:0|SONAR_VETO:1|CMD_TIMEOUT_MS:500|AUTO:AVAILABLE|TX_QUEUE:1\n");
    publishTelemetry(millis());
    return;
  }

  // DEBUG 1 / DEBUG 0
  if (!strcmp(line, "DEBUG 1")) {
    debugOn = true;
    emitLine("ACK DEBUG 1\n");
    return;
  }

  if (!strcmp(line, "DEBUG 0")) {
    debugOn = false;
    emitLine("ACK DEBUG 0\n");
    return;
  }

  // Autonomous mode (stopRobot also clears the AUTO state)
  if (!strcmp(line, "MODE AUTO")) {
    if (Config::JETSON_LIDAR_ONLY_TEST) {
      autoEnabled = false;
      stopRobot();
      emitLine("ERR MODE AUTO disabled in LIDAR_ONLY test profile\n");
      return;
    }
    stopRobot();
    autoEnabled = true;
    driveMode = DriveMode::AUTO;

    emitLine("ACK AUTO\n");
    return;
  }

  // Manual velocity: CMD v <m/s> w <rad/s>
  float v = 0.0f;
  float w = 0.0f;
  char extra = 0;

  errno = 0;

  if (sscanf(line, "CMD v %f w %f %c", &v, &w, &extra) == 2 &&
      errno != ERANGE && isfinite(v) && isfinite(w)) {

    autoEnabled = false;

    if (v == 0.0f && w == 0.0f) {
      stopRobot();
      return;
    }

    const float maxYaw = 2.0f * Config::MAX_WHEEL_MPS / Config::WHEELBASE_M;

    vCommand = constrain(v, -Config::MAX_WHEEL_MPS, Config::MAX_WHEEL_MPS);
    wCommand = constrain(w, -maxYaw, maxYaw);

    driveMode = DriveMode::MANUAL;
    lastCommandMs = millis();

    return;
  }

  // Raw PWM calibration: PWM <left> <right>
  float rawL = 0.0f;
  float rawR = 0.0f;

  errno = 0;

  if (sscanf(line, "PWM %f %f %c", &rawL, &rawR, &extra) == 2 &&
      errno != ERANGE &&
      isfinite(rawL) && isfinite(rawR) &&
      fabsf(rawL) <= Config::PWM_LIMIT &&
      fabsf(rawR) <= Config::PWM_LIMIT &&
      truncf(rawL) == rawL && truncf(rawR) == rawR) {

    autoEnabled = false;

    if (rawL == 0.0f && rawR == 0.0f) {
      stopRobot();
      return;
    }

    rawLeft = static_cast<int>(rawL);
    rawRight = static_cast<int>(rawR);

    driveMode = DriveMode::RAW_PWM;
    lastCommandMs = millis();

    return;
  }

  // HELP
  if (!strcmp(line, "HELP")) {
    emitLine(
        "CMD v <m/s> w <rad/s> | "
        "PWM <L> <R> | STOP | ZERO | "
        "STATUS | MODE AUTO | DEBUG 0/1\n"
    );
    return;
  }

  emitLine("ERR invalid command\n");
}

// ============================================================
// SERIAL INPUT
// ============================================================

static void pollSerial() {
  // Bound input work per loop iteration.
  size_t budget = 128;

  while (budget-- && Serial.available()) {
    int value = Serial.read();

    if (value < 0) {
      break;
    }

    char c = static_cast<char>(value);

    if (c == '\n' || c == '\r') {
      if (!discardLine && rxUsed) {
        rxLine[rxUsed] = '\0';
        processLine(rxLine);
      }

      rxUsed = 0;
      discardLine = false;
    } else if (!discardLine) {
      if ((static_cast<unsigned char>(c) < 32 && c != '\t') ||
          static_cast<unsigned char>(c) > 126 ||
          rxUsed >= sizeof(rxLine) - 1) {

        // Reject the entire malformed or overlong line.
        rxUsed = 0;
        discardLine = true;
      } else {
        rxLine[rxUsed++] = c;
      }
    }
  }
}

// ============================================================
// SETUP
// ============================================================

void setup() {
  Serial.begin(115200);

  delay(200);

  if (!checkPinAssignments()) {
    emitLine("ERR invalid or overlapping GPIO configuration\n");
    return;
  }

  bool leftOK = leftMotor.begin();
  bool rightOK = rightMotor.begin();

  stopRobot();

  if (!leftOK || !rightOK) {
    emitLine("ERR PWM initialization failed\n");
    return;
  }

  leftEnc.begin();
  rightEnc.begin();

  int64_t l, r;

  readCounts(l, r);

  odom.begin(l, r, millis());

  // Initialize ultrasonic pins.
  for (const auto &spec : ultrasonic) {
    if (!spec.enabled) {
      continue;
    }

    pinMode(spec.trig, OUTPUT);
    digitalWrite(spec.trig, LOW);

    pinMode(spec.echo, INPUT);
  }

  // Keep potentially blocking ultrasonic reads in a separate task.
  BaseType_t taskOK = xTaskCreatePinnedToCore(
      sensorTask, "botSensors", 4096, nullptr, 1, nullptr, 0
  );

  hardwareOK = (taskOK == pdPASS);

  if (!hardwareOK) {
    emitLine("ERR sensor task creation failed\n");
  } else {
    emitLine(Config::JETSON_LIDAR_ONLY_TEST
        ? "READY stopped; LIDAR_ONLY=1 SONAR_VETO=0 TX_QUEUE=1; HELP lists commands\n"
        : "READY stopped; HELP lists commands\n");
  }
}

// ============================================================
// MAIN LOOP
// ============================================================

void loop() {
  pollSerial();
  serviceSerialTx();

  static uint32_t lastControl = 0;
  static uint32_t lastTelemetry = 0;
  static uint32_t lastDebug = 0;

  uint32_t now = millis();

  if (uint32_t(now - lastControl) >= Config::CONTROL_MS) {
    lastControl = now;

    // Standalone mode: start AUTO by itself whenever idle, unless the
    // Jetson or the user has taken control (STOP / CMD / PWM).
    if (autoEnabled && hardwareOK &&
        driveMode == DriveMode::IDLE &&
        now > Config::AUTOSTART_DELAY_MS) {
      resetAuto();
      driveMode = DriveMode::AUTO;
    }

    controlTick(now);
  }

  if (uint32_t(now - lastTelemetry) >= Config::TELEMETRY_MS) {
    lastTelemetry = now;
    publishTelemetry(now);
  }

  if (debugOn && uint32_t(now - lastDebug) >= Config::DEBUG_MS) {
    lastDebug = now;
    checkStuck(now);
    publishDebug(now);
  }

  serviceSerialTx();
  delay(1);
}
