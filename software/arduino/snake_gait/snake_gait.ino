// Slitherbot open-loop gait, Arduino Mega 2560, 8 MG90S servos (VHVHVHVH, tail -> head).
// Signal j1..j8 -> pins 2..9. Servo power from a separate 5-6 V / 3 A supply, GND shared with the Mega.
//
// Every servo is limited to +-LIMIT_DEG (20). Servo 8 (outermost H) holds the head up by HEAD_LIFT_DEG.
// On power-up servos 1,3,5,7 (V) go -20, 0, +20, 0 deg (5 s each); servos 2,4,6 (H) stay straight.
// Serial Monitor 115200:  f = forward   b = backward   s = stop   v = print commanded angles on/off

#include <Servo.h>
#include "gait.h"

const char LAYOUT[] = "VHVHVHVH";
const int N = 8;
const int SERVO_PIN[N] = {2, 3, 4, 5, 6, 7, 8, 9};

Servo servo[N];
const float LIMIT_DEG = 20.0f;   // no servo ever goes beyond +-20 deg
const float HEAD_LIFT_DEG = 40.0f;  // j8 (outermost H): + lifts the head; use -20 if it goes down
Gait gait;                       // amplitude 20 deg, 0.1 Hz, phase lag 45 deg (see gait.h)
float target[N];
bool stream = false;
unsigned long last_ms = 0, last_print_ms = 0;

void write_all(const float* deg) {
  for (int k = 0; k < N; k++) {
    float d = constrain(deg[k], -LIMIT_DEG, LIMIT_DEG);
    servo[k].writeMicroseconds(1500 + (int)(d * 10));   // ~10 us per deg
  }
}

void setup() {
  Serial.begin(115200);
  for (int k = 0; k < N; k++) servo[k].attach(SERVO_PIN[k], 500, 2500);
  const float sweep[] = {-LIMIT_DEG, 0, LIMIT_DEG, 0};
  for (float a : sweep) {
    Serial.print("servos 1,3,5,7 (V) at "); Serial.println(a);
    for (int k = 0; k < N; k += 2) target[k] = a;   // H servos 2,4,6 stay at 0
    target[N - 1] = HEAD_LIFT_DEG;                  // head up from the start
    write_all(target);
    delay(5000);
  }
  Serial.println("ready: f = forward, b = backward, s = stop, v = angles");
  last_ms = millis();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    // switching f <-> b while moving fades out, flips the wave, fades back in (gait.h)
    if (c == 'f') { gait.set_direction(1);  gait.running = true; Serial.println("forward"); }
    if (c == 'b') { gait.set_direction(-1); gait.running = true; Serial.println("backward"); }
    if (c == 's') { gait.running = false; Serial.println("stop"); }
    if (c == 'v') stream = !stream;
  }
  if (millis() - last_ms < 20) return;            // 50 Hz
  float dt = (millis() - last_ms) * 1e-3f;
  last_ms = millis();
  gait.step(dt, LAYOUT, N, target);
  target[1] = HEAD_LIFT_DEG;                  // outermost H (j8) keeps the head up
  write_all(target);

  if (stream && millis() - last_print_ms >= 100) {  // commanded angles (MG90S has no feedback)
    last_print_ms = millis();
    for (int k = 0; k < N; k++) {
      Serial.print('j'); Serial.print(k + 1); Serial.print(':'); Serial.print(target[k], 1);
      Serial.print(k < N - 1 ? ',' : '\n');
    }
  }
}
