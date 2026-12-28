// Moves the snake: runs the gait generator (CPG) and drives the eight servos.
// Arduino Mega 2560, 8 MG90S, servo power from a separate 5-6 V / 3 A supply.
//
// With every picture inference/run.py asks for the state of the CPG, and every second it sends
// the gait the policy chose. The wave itself runs here, so a slow computer cannot make it stutter.
//
// Messages, 115200 baud. Each is 0xA5, a letter, its data and a checksum byte (the sum
// of the data). Numbers are little-endian.
//   'S'                  -> answers 0xA5 'S', eleven floats, checksum:
//                           phase of joint 1..8 (rad), amplitude (deg), its rate (deg/s),
//                           steering (deg). The servo angles follow from these: cpg.h
//   'G' four floats         walk: frequency (Hz), amplitude, phase lag, steering (deg)
//   'X'                     stop: the wave fades out within a second
//   'A' eight int16         servo angles in 0.01 deg, for the scripts in scripts/sysid/
//
// Safety: no 'G' for 3 s stops the snake. No 'A' for 0.25 s, or standing still, eases
// it back to straight. Angles stay within +-55 deg and change by at most 600 deg/s.

#include <Servo.h>
#include "cpg.h"

// Joint 1 is at the head. Check all three with: python -m scripts.sysid.wiring --port COM3
const int SERVO_PIN[CPG::N] = {2, 3, 4, 5, 6, 7, 8, 9};
const int SIGN[CPG::N] = {1, 1, 1, 1, 1, 1, 1, 1};         // +1: a positive angle turns the part ahead LEFT
// Read from video on 2026-12-26: the joints stood this far from straight while crawling.
// With these the snake turned 27 deg in 6 s instead of 108. Not measured on the horns.
const float TRIM_DEG[CPG::N] = {0, -3, -8, -8, 0, 4.5, 3, 0};   // if a horn is not mounted exactly straight

const float LIMIT_DEG = 55.0f;               // joint range of the model
const float US_PER_DEG = 2000.0f / 180.0f;   // 500..2500 us = 180 deg
const float MAX_RATE = 600.0f;               // deg/s, the servo's top speed
const float HOME_RATE = 30.0f;               // deg/s, easing back to straight
const unsigned long STEP_US = 2000;          // CPG step
const int STEPS_PER_TICK = 10;               // a new servo angle every 20 ms, as in training
const unsigned long GAIT_TIMEOUT_MS = 3000, ANGLE_TIMEOUT_MS = 250, FADE_MS = 1000;

Servo servo[CPG::N];
CPG cpg;
enum { STILL, WALKING, STOPPING, ANGLES } mode = STILL;
float target[CPG::N], now_deg[CPG::N];
unsigned long last_step_us = 0, since_ms = 0;   // since the last 'G' or 'A', or since stopping
int steps = 0;

void stop_walking() {
  cpg.set(cpg.freq, 0, cpg.phase, 0);
  mode = STOPPING;
  since_ms = millis();
}

void stand_still() {
  mode = STILL;
  cpg.reset();
  for (int i = 0; i < CPG::N; i++) target[i] = 0;
}

void send_state() {
  float state[CPG::N + 3];
  for (int i = 0; i < CPG::N; i++) state[i] = cpg.phi[i];
  state[CPG::N] = cpg.r;
  state[CPG::N + 1] = cpg.r_dot;
  state[CPG::N + 2] = cpg.offset;
  const uint8_t* bytes = (const uint8_t*)state;
  uint8_t sum = 0;
  for (unsigned i = 0; i < sizeof state; i++) sum += bytes[i];
  Serial.write(0xA5);
  Serial.write('S');
  Serial.write(bytes, sizeof state);
  Serial.write(sum);
}

void handle(char letter, const uint8_t* data) {
  if (letter == 'S') send_state();
  if (letter == 'X' && mode == WALKING) stop_walking();
  if (letter == 'G') {
    float gait[4];
    memcpy(gait, data, sizeof gait);
    if (mode != WALKING && mode != STOPPING) { cpg.reset(); steps = 0; }
    cpg.set(gait[0], gait[1], gait[2], gait[3]);
    mode = WALKING;
    since_ms = millis();
  }
  if (letter == 'A') {
    int16_t angles[CPG::N];
    memcpy(angles, data, sizeof angles);
    for (int i = 0; i < CPG::N; i++) target[i] = angles[i] * 0.01f;
    mode = ANGLES;
    since_ms = millis();
  }
}

int data_size(char letter) {
  return letter == 'G' ? 16 : letter == 'A' ? 16 : letter == 'S' || letter == 'X' ? 0 : -1;
}

void read_messages() {
  static uint8_t message[19];   // 0xA5, letter, data, checksum
  static int length = 0;
  while (Serial.available()) {
    message[length++] = Serial.read();
    if (message[0] != 0xA5 || (length == 2 && data_size(message[1]) < 0)) { length = 0; continue; }
    if (length < 2 || length < data_size(message[1]) + 3) continue;
    uint8_t sum = 0;
    for (int i = 2; i < length - 1; i++) sum += message[i];
    if (sum == message[length - 1]) handle(message[1], message + 2);
    length = 0;
  }
}

void move_servos() {
  float step = (mode == STILL ? HOME_RATE : MAX_RATE) * (STEP_US * STEPS_PER_TICK * 1e-6f);
  for (int i = 0; i < CPG::N; i++) {
    float goal = mode == WALKING || mode == STOPPING ? cpg.angle(i) : target[i];
    goal = constrain(goal, -LIMIT_DEG, LIMIT_DEG);
    now_deg[i] += constrain(goal - now_deg[i], -step, step);
    servo[i].writeMicroseconds(1500 + (int)((SIGN[i] * now_deg[i] + TRIM_DEG[i]) * US_PER_DEG));
  }
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < CPG::N; i++) {
    servo[i].attach(SERVO_PIN[i], 500, 2500);
    now_deg[i] = 0;
  }
  stand_still();
  last_step_us = micros();
}

void loop() {
  read_messages();
  unsigned long quiet = millis() - since_ms;
  if (mode == WALKING && quiet > GAIT_TIMEOUT_MS) stop_walking();
  else if (mode == STOPPING && quiet > FADE_MS) stand_still();
  else if (mode == ANGLES && quiet > ANGLE_TIMEOUT_MS) stand_still();

  if (micros() - last_step_us < STEP_US) return;
  last_step_us += STEP_US;
  if (steps == 0) move_servos();
  steps = (steps + 1) % STEPS_PER_TICK;
  if (mode == WALKING || mode == STOPPING) cpg.step(STEP_US * 1e-6f);
}
