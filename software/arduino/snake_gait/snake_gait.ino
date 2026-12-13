// Slitherbot open-loop gait, Arduino Mega 2560, 8 MG90S servos, all swinging side to side (tail -> head).
// Signal j1..j8 -> pins 2..9. Servo power from a separate 5-6 V / 3 A supply, GND shared with the Mega.
//
// Every servo is limited to +-LIMIT_DEG (20). With 8 joints and a 45 deg phase lag the body holds one
// full sine wave. On power-up all 8 servos go -20, 0, +20, 0 deg (5 s each) so you can see they respond.
// Serial Monitor 115200:  f = forward   b = backward   s = stop   v = print commanded angles on/off

#include <Servo.h>
#include "gait.h"

// gait.h moves the joints marked 'V' (side to side) and holds the others straight.
// All 8 servos now swing side to side, so all 8 are 'V'.
const char LAYOUT[] = "VVVVVVVV";
const int N = 8;
const int SERVO_PIN[N] = {2, 3, 4, 5, 6, 7, 8, 9};

Servo servo[N];
const float LIMIT_DEG = 20.0f;   // no servo ever goes beyond +-20 deg
Gait gait;                       // amplitude 20 deg, 0.5 Hz, phase lag 45 deg (see gait.h)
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
    Serial.print("all servos at "); Serial.println(a);
    for (int k = 0; k < N; k++) target[k] = a;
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
  write_all(target);

  if (stream && millis() - last_print_ms >= 100) {  // commanded angles (MG90S has no feedback)
    last_print_ms = millis();
    for (int k = 0; k < N; k++) {
      Serial.print('j'); Serial.print(k + 1); Serial.print(':'); Serial.print(target[k], 1);
      Serial.print(k < N - 1 ? ',' : '\n');
    }
  }
}
