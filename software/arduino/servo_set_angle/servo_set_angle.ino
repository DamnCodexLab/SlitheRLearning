// Serial-controlled servo on pin 9.
// Open Serial Monitor at 115200 baud (line ending: Newline), type an angle and press Enter:
//   30   -> turn to +30 deg
//   -45  -> turn to -45 deg
//   0    -> back to centre
// Angles are relative to the servo's centre (0 = 1500 us), range -90..+90.
// Pulse range 500-2500 us = 180 deg, same as servo_test.ino.

#include <Servo.h>

const int   SERVO_PIN = 9;
const float MAX_DEG   = 90.0;
const int   STEP_MS   = 10;   // delay per 1-deg step; 0 = jump straight to target

Servo s;
float cur = 0;                // current angle, deg

int degToUs(float deg) {
  return 1500 + (int)(deg * 2000.0 / 180.0);
}

void moveTo(float target) {
  if (STEP_MS > 0) {
    int dir = (target > cur) ? 1 : -1;
    for (float a = cur; dir * (target - a) > 0; a += dir) {
      s.writeMicroseconds(degToUs(a));
      delay(STEP_MS);
    }
  }
  s.writeMicroseconds(degToUs(target));
  cur = target;
}

void setup() {
  Serial.begin(115200);
  s.attach(SERVO_PIN, 500, 2500);
  s.writeMicroseconds(degToUs(0));
  Serial.println("Servo on pin 9 ready. Type an angle (-90..90) and press Enter.");
}

void loop() {
  if (!Serial.available()) return;

  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  char c = line.charAt(0);
  if (!(isDigit(c) || c == '-' || c == '+' || c == '.')) {
    Serial.print("Not a number: "); Serial.println(line);
    return;
  }
  float target = line.toFloat();
  if (target >  MAX_DEG) target =  MAX_DEG;
  if (target < -MAX_DEG) target = -MAX_DEG;

  moveTo(target);
  Serial.print("Angle = "); Serial.print(cur, 1);
  Serial.print(" deg  ("); Serial.print(degToUs(cur)); Serial.println(" us)");
}
