// Replay Stage 6 seed 2 once on Mega 2560. Send r to run or x to stop.
// Use separate servo power and a common ground with the Mega.
#include <Servo.h>
#include "trajectory.h"

Servo motors[8];
int currentUs[8];
const unsigned int frames = sizeof(pulses) / sizeof(pulses[0]);
unsigned int frame = frames;
unsigned long nextTick;

void setup() {
  Serial.begin(115200);
  for (byte i = 0; i < 8; ++i) {
    motors[i].attach(2 + i, 500, 2500);
    currentUs[i] = 1500;
    motors[i].writeMicroseconds(1500);
  }
  nextTick = micros();
}

void loop() {
  while (Serial.available()) {
    char command = Serial.read();
    if (command == 'x') frame = frames;
    if (command == 'r' && frame == frames) {
      bool centered = true;
      for (byte i = 0; i < 8; ++i) {
        if (currentUs[i] != 1500) centered = false;
      }
      if (centered) frame = 0;
    }
  }

  if ((long)(micros() - nextTick) < 0) return;
  nextTick += 20000UL;
  bool playing = frame < frames;
  for (byte i = 0; i < 8; ++i) {
    int goal = playing ? pgm_read_word(&pulses[frame][i]) : 1500;
    // Same 600 deg/s motion limit and 30 deg/s return as the CPG sketch.
    int limit = playing ? 133 : 7;
    int delta = goal - currentUs[i];
    currentUs[i] += constrain(delta, -limit, limit);
    motors[i].writeMicroseconds(currentUs[i]);
  }
  if (playing) ++frame;
}
