// Open-loop serpenoid gait, the same law as software/sinusoidal/run_gait.py SerpenoidGait:
//
//     V joint i (0 = tail-most V):  theta = A * sin(phase + dir * i * phi) + bias
//     H joints:                     0 (straight)
//
// Plain C++ (no Arduino calls), so the PC test (test_gait.cpp) compiles the same code.
// Angles in degrees, time in seconds.
#pragma once
#include <math.h>

#define GAIT_MAX_JOINTS 17

struct Gait {
  // ---- settings (change with the serial commands)
  float amp = 20.0f;      // V amplitude, deg (joints swing between -20 and +20)
  float freq = 0.5f;      // Hz (one full wave every 2 s)
  float phi = 45.0f;      // phase lag between neighbouring V joints, deg
  float bias = 0.0f;      // V offset, deg: + turns left, - turns right
  int dir = 1;            // +1 forward (wave runs head -> tail), -1 backward
  float limit = 55.0f;    // never command more than this, deg (MG90S + rib clearance)
  float amp_rate = 20.0f; // how fast amplitude may change, deg/s (no jerks on start/stop)
  float bias_rate = 15.0f;// how fast bias may change, deg/s

  // ---- state
  bool running = false;   // false: amplitude fades to 0, body ends straight (plus bias 0)
  float amp_now = 0.0f, bias_now = 0.0f, phase = 0.0f;

  static float approach(float x, float target, float step) {
    if (x < target) return (target - x < step) ? target : x + step;
    return (x - target < step) ? target : x - step;
  }

  // Advance by dt and write joint targets (deg) for a layout like "VHVHVHVH".
  // Reversing flips the wave shape, so fade out, flip, fade back in instead of jumping.
  int dir_wanted = 1;
  void set_direction(int d) { dir_wanted = (d < 0) ? -1 : 1; }

  void step(float dt, const char* layout, int n, float* out) {
    if (dir_wanted != dir && amp_now == 0.0f) dir = dir_wanted;
    float amp_target = (running && dir_wanted == dir) ? amp : 0.0f;
    float bias_target = running ? bias : 0.0f;
    amp_now = approach(amp_now, amp_target, amp_rate * dt);
    bias_now = approach(bias_now, bias_target, bias_rate * dt);
    if (running || amp_now > 0.0f) {
      phase += 2.0f * (float)M_PI * freq * dt;
      if (phase > 2.0f * (float)M_PI) phase -= 2.0f * (float)M_PI;
    }
    const float d2r = (float)M_PI / 180.0f;
    int i = 0;
    for (int k = 0; k < n; k++) {
      float th = 0.0f;
      if (layout[k] == 'V') {
        th = amp_now * sinf(phase + dir * i * phi * d2r) + bias_now;
        i++;
      }
      if (th > limit) th = limit;
      if (th < -limit) th = -limit;
      out[k] = th;
    }
  }
};
