// Minimal stand-ins for the Arduino core so a sketch can run on the PC (see run_serpentine.cpp).
// Time is virtual: delay() advances it and every 20 ms servo frame is logged.
#pragma once
#include <math.h>
#include <stdio.h>
#include <stdint.h>

#define HIGH 1
#define LOW 0
#define INPUT 0
#define OUTPUT 1
#define INPUT_PULLUP 2

namespace pc {
extern double t_us;                 // virtual time
extern double compute_us_per_delay; // MCU time spent between two delay() calls (maths + servo writes)
extern int (*digital_read)(int pin, double t_s);
void advance(double us);            // moves time on, logging servo frames
}

inline void delay(unsigned long ms) { pc::advance(pc::compute_us_per_delay + ms * 1000.0); }
inline unsigned long millis() { return (unsigned long)(pc::t_us / 1000.0); }
inline void pinMode(int, int) {}
inline int digitalRead(int pin) { return pc::digital_read(pin, pc::t_us * 1e-6); }

struct SerialStub {
  void begin(long) {}
  template <class T> void print(T) {}
  template <class T> void println(T) {}
  void println() {}
};
extern SerialStub Serial;
