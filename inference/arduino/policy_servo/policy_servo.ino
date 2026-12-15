// Servo receiver for the closed-loop policy (inference/webcam/snake_link.py).
// Arduino Mega 2560, 8 MG90S servos, all swinging side to side.
// Checked on the robot (snake_link.py --test): pin 2 is at the HEAD, pin 9 at the TAIL.
// Servo power from a separate 5-6 V / 3 A supply.
//
// The PC runs the camera, the policy and the CPG, and sends the 8 joint angles 50 times a
// second. This sketch only puts them on the servos. Angles arrive in SIMULATION order and
// sign: j01 (head) first, + = the module ahead of the joint turns left (counter-clockwise
// seen from above). PIN_OF / SIGN below map that onto the servos.
//
// Frame from the PC (19 bytes, little-endian):
//   0xA5 0x5A, 8 x int16 angle in 0.01 deg (j01 .. j08), 1 byte = sum of the 16 angle bytes & 0xFF
//
// Two more frames for system identification (sysid), which needs to know when
// each command arrived on the board's clock. The angles are handled exactly as above.
//   0xA5 0x5B, uint16 seq, 8 x int16 angle, 1 byte = sum of the 18 bytes after 0xA5 0x5B & 0xFF
//     (21 bytes) -> replies "K <seq> <micros() at receipt> <number of angles clamped>"
//   0xA5 0x50, uint16 seq, 1 byte = sum of the 2 seq bytes & 0xFF (5 bytes, ping)
//     -> replies "Q <seq> <micros()>"; the PC maps micros() onto its own clock with these
//
// Safety: every angle is clamped to +-LIMIT_DEG; a servo moves at most MAX_RATE deg/s;
// if no valid frame arrives for TIMEOUT_MS the body eases back to straight.
// Every second it prints "ok <frames> bad <bad frames>" (Serial Monitor 115200 to watch).

#include <Servo.h>

const int N = 8;
const int SERVO_PIN[N] = {2, 3, 4, 5, 6, 7, 8, 9};   // servo 1 (head) .. 8 (tail)
// j01 (head) drives servo 1 (pin 2), ..., j08 drives servo 8 (pin 9).
const int PIN_OF[N] = {0, 1, 2, 3, 4, 5, 6, 7};
// +1 if a positive command turns that servo's module LEFT (counter-clockwise from above).
// Check with:  python -m inference.webcam.snake_link COM3 --test
const int SIGN[N] = {1, 1, 1, 1, 1, 1, 1, 1};
// Centre trim per servo (deg), in case a horn is not mounted exactly straight.
const float TRIM_DEG[N] = {0, 0, 0, 0, 0, 0, 0, 0};

const float LIMIT_DEG = 55.0f;     // = simulation joint range (+-0.9599 rad)
const float US_PER_DEG = 2000.0f / 180.0f;   // 500..2500 us = 180 deg
const float MAX_RATE = 600.0f;     // deg/s, = the simulated servo (omega_max ~10.5 rad/s) and the MG90S no-load speed
const unsigned long TIMEOUT_MS = 250;
const float HOME_RATE = 30.0f;     // deg/s while easing back to straight after a timeout

Servo servo[N];
float target[N], now_deg[N];
unsigned long last_frame_ms = 0, last_tick_ms = 0, last_report_ms = 0;
unsigned long n_ok = 0, n_bad = 0;
uint8_t buf[21];
int fill = 0, need = 0;

void write_servo(int k, float deg) {
  float d = SIGN[k] * deg + TRIM_DEG[k];
  servo[k].writeMicroseconds(1500 + (int)(d * US_PER_DEG));
}

void read_frames() {
  while (Serial.available()) {
    uint8_t c = Serial.read();
    if (fill == 0 && c != 0xA5) continue;
    if (fill == 1) {
      need = (c == 0x5A) ? 19 : (c == 0x5B) ? 21 : (c == 0x50) ? 5 : 0;
      if (!need) { fill = (c == 0xA5) ? 1 : 0; continue; }
    }
    buf[fill++] = c;
    if (fill < 2 || fill < need) continue;
    fill = 0;
    unsigned long t_rx = micros();
    uint8_t sum = 0;
    for (int i = 2; i < need - 1; i++) sum += buf[i];
    if (sum != buf[need - 1]) { n_bad++; continue; }
    unsigned int seq = buf[2] | (buf[3] << 8);
    if (buf[1] == 0x50) {
      Serial.print("Q "); Serial.print(seq); Serial.print(' '); Serial.println(t_rx);
      continue;
    }
    const uint8_t* a = buf + (buf[1] == 0x5B ? 4 : 2);
    int clamped = 0;
    for (int j = 0; j < N; j++) {
      int16_t v = (int16_t)(a[2 * j] | (a[2 * j + 1] << 8));
      if (v * 0.01f > LIMIT_DEG || v * 0.01f < -LIMIT_DEG) clamped++;
      target[PIN_OF[j]] = constrain(v * 0.01f, -LIMIT_DEG, LIMIT_DEG);
    }
    n_ok++;
    last_frame_ms = millis();
    if (buf[1] == 0x5B) {
      Serial.print("K "); Serial.print(seq); Serial.print(' '); Serial.print(t_rx);
      Serial.print(' '); Serial.println(clamped);
    }
  }
}

void setup() {
  Serial.begin(115200);
  for (int k = 0; k < N; k++) {
    servo[k].attach(SERVO_PIN[k], 500, 2500);
    target[k] = now_deg[k] = 0;
    write_servo(k, 0);
  }
  Serial.println("policy_servo ready (waiting for angles)");
  last_tick_ms = millis();
}

void loop() {
  read_frames();
  unsigned long ms = millis();
  if (ms - last_tick_ms < 5) return;              // 200 Hz servo update
  float dt = (ms - last_tick_ms) * 1e-3f;
  last_tick_ms = ms;
  bool alive = last_frame_ms != 0 && ms - last_frame_ms < TIMEOUT_MS;
  float rate = alive ? MAX_RATE : HOME_RATE;
  for (int k = 0; k < N; k++) {
    float goal = alive ? target[k] : 0.0f;
    float step = rate * dt, d = goal - now_deg[k];
    now_deg[k] += (d > step) ? step : (d < -step) ? -step : d;
    write_servo(k, now_deg[k]);
  }
  if (ms - last_report_ms >= 1000) {
    last_report_ms = ms;
    Serial.print(alive ? "ok " : "idle "); Serial.print(n_ok);
    Serial.print(" bad "); Serial.println(n_bad);
  }
}
