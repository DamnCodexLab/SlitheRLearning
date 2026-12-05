// Minimal servo test: no gait.h, no Serial input. Servos 1,3,5,7 (pins 2,4,6,8) swing +-30 deg
// in a 1 s sine wave forever; servos 2,4,6,8 (pins 3,5,7,9) hold 0. The on-board LED (pin 13)
// blinks once per cycle. Serial prints the time and the pulse sent to servo 1 every second.
// If the servos stop while the LED keeps blinking, the problem is in the servos / wiring, not the code.

#include <Servo.h>

const int PIN[8] = {2, 3, 4, 5, 6, 7, 8, 9};
Servo s[8];

void setup() {
  Serial.begin(115200);
  pinMode(LED_BUILTIN, OUTPUT);
  for (int k = 0; k < 8; k++) { s[k].attach(PIN[k], 500, 2500); s[k].writeMicroseconds(1500); }
}

void loop() {
  static unsigned long last_print = 0;
  float t = millis() * 1e-3f;
  int us = 1500 + (int)(300 * sin(2 * PI * t));          // +-30 deg at ~10 us/deg, 1 Hz
  for (int k = 0; k < 8; k += 2) s[k].writeMicroseconds(us);
  digitalWrite(LED_BUILTIN, fmod(t, 1.0f) < 0.5f);
  if (millis() - last_print >= 1000) {
    last_print = millis();
    Serial.print("t="); Serial.print(t, 1); Serial.print(" s  servo1 us="); Serial.println(us);
  }
  delay(20);
}
