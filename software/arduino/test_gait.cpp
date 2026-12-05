// PC test of the sketch's gait code (snake_gait/gait.h): prints the joint targets the Mega would
// send, at 50 Hz, for a scripted command sequence. replay_in_sim.py checks them against the Python
// gait and runs them on the MuJoCo model.
//
//     g++ -O2 -o test_gait software/arduino/test_gait.cpp && ./test_gait > targets.csv
#include <stdio.h>
#include "snake_gait/gait.h"

int main() {
  const char layout[] = "VHVHVHVH";
  const int n = 8;
  const float dt = 0.02f;
  Gait g;
  float out[GAIT_MAX_JOINTS];
  // (time s, command) as typed in the Serial Monitor; defaults A20 F0.5 P45
  printf("t,cmd");
  for (int k = 0; k < n; k++) printf(",j%d", k + 1);
  printf("\n");
  for (int step = 0; step <= 50 * 44; step++) {
    float t = step * dt;
    const char* cmd = "";
    if (step == 0)    { g.running = true; cmd = "g"; }                 // forward
    if (step == 600)  { g.bias = 10; cmd = "l l"; }                    // 12 s: turn left
    if (step == 1000) { g.bias = -10; cmd = "B-10"; }                  // 20 s: turn right
    if (step == 1400) { g.bias = 0; g.set_direction(-1); cmd = "c b"; } // 28 s: backward
    if (step == 2000) { g.running = false; cmd = "s"; }                // 40 s: stop
    g.step(dt, layout, n, out);
    printf("%.2f,%s", t + dt, cmd);
    for (int k = 0; k < n; k++) printf(",%.4f", out[k]);
    printf("\n");
  }
  return 0;
}
