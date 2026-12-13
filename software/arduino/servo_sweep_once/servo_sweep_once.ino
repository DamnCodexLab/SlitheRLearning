// Servo on pin 9 sweeps once in setup(): 0 -> +A -> 0 -> -A -> 0, then holds 0.
// "0 deg" is the servo's centre (1500 us). Angles are relative to centre, so -A is reachable.
// Pulse range 500-2500 us = 180 deg, same as servo_test.ino.

#include <Servo.h>

const int   SERVO_PIN = 9;
const float A         = 30.0;   // sweep amplitude, deg
const int   STEP_MS   = 15;     // delay per 1-deg step (bigger = slower sweep)
const int   HOLD_MS   = 300;    // pause at each waypoint

Servo s;

// Relative angle (deg, 0 = centre) -> pulse width
int degToUs(float deg) {
  return 1500 + (int)(deg * 2000.0 / 180.0);
}

// Move from `from` to `to` in 1-deg steps
void moveTo(float from, float to) {
  int dir = (to > from) ? 1 : -1;
  for (float a = from; dir * (to - a) > 0; a += dir) {
    s.writeMicroseconds(degToUs(a));
    delay(STEP_MS);
  }
  s.writeMicroseconds(degToUs(to));
  delay(HOLD_MS);
}

void setup() {
  s.attach(SERVO_PIN, 500, 2500);
  s.writeMicroseconds(degToUs(0));
  delay(1000);                     // let the servo settle at 0

  moveTo(0,  A);                   // 0  -> +A
  moveTo(A,  0);                   // +A -> 0
  moveTo(0, -A);                   // 0  -> -A
  moveTo(-A, 0);                   // -A -> 0
}

void loop() {
  // sweep done; servo holds 0
}
