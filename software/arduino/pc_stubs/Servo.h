// PC stand-in for the Arduino Servo library: remembers the last pulse written to each servo.
#pragma once
#include "Arduino.h"

class Servo {
 public:
  static Servo* all[16];
  static int count;
  int pin = -1, min_us = 544, max_us = 2400, us = 1500;
  void attach(int p, int lo = 544, int hi = 2400) { pin = p; min_us = lo; max_us = hi; if (count < 16) all[count++] = this; }
  void writeMicroseconds(int v) { us = v < min_us ? min_us : (v > max_us ? max_us : v); }
  void write(int deg) { writeMicroseconds(min_us + (long)deg * (max_us - min_us) / 180); }
};
