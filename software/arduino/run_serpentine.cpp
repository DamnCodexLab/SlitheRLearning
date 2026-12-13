// Run serpentine/serpentine.ino unchanged on the PC and print the pulse each servo gets in every
// 20 ms servo frame (the Servo library sends one pulse per servo every 20 ms).
//
//     g++ -O2 -I software/arduino/pc_stubs -o run_serpentine software/arduino/run_serpentine.cpp
//     ./run_serpentine SECONDS [COMPUTE_US] [BLOCK_FROM BLOCK_TO]
//
// COMPUTE_US: time the Mega spends per step outside delay() (8 cos() + float maths + 8 servo
// writes); default 1500 us. BLOCK_FROM/TO: seconds during which the IR sensor reports an obstacle.
#include <stdlib.h>
#include "Arduino.h"
#include "Servo.h"

Servo* Servo::all[16];
int Servo::count = 0;
SerialStub Serial;

namespace pc {
double t_us = 0, compute_us_per_delay = 1500, next_frame_us = 0, end_us = 0;
double block_from = -1, block_to = -1;
int ir_read(int, double t) { return (t >= block_from && t < block_to) ? LOW : HIGH; }
int (*digital_read)(int, double) = ir_read;
void advance(double us) {
  double t_end = t_us + us;
  while (next_frame_us <= t_end) {
    if (next_frame_us >= end_us) { fflush(stdout); exit(0); }
    printf("%.3f", next_frame_us * 1e-6);
    for (int i = 0; i < Servo::count; i++) printf(",%d", Servo::all[i]->us);
    printf(",%d\n", ir_read(0, next_frame_us * 1e-6) == LOW);
    next_frame_us += 20000;
  }
  t_us = t_end;
}
}

#include "serpentine/serpentine.ino"

int main(int argc, char** argv) {
  pc::end_us = (argc > 1 ? atof(argv[1]) : 30) * 1e6;
  if (argc > 2) pc::compute_us_per_delay = atof(argv[2]);
  if (argc > 4) { pc::block_from = atof(argv[3]); pc::block_to = atof(argv[4]); }
  setup();
  printf("# servos %d\n", Servo::count);
  for (;;) loop();
}
