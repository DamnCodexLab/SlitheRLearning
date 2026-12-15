// The gait generator of training/gait/cpg.py, for the board.
//
// Plain C++ without Arduino calls: inference/test_policy.py compiles it on the
// computer and compares every servo angle with training. Run that after a change.
#pragma once
#include <math.h>

struct CPG {
  static const int N = 8;
  // What the policy chooses: Hz, then degrees.
  float freq, amp, phase, bias;
  // State. Training keeps amplitude and steering per joint, but they are the same for all.
  float phi[N];                // rad, joint 1 (head) first
  float r, r_dot;              // amplitude, follows amp
  float offset, offset_dot;    // steering, follows bias

  // Straight and still, as at the start of a training episode.
  void reset() {
    set(0.5f, 30.0f, 45.0f, 0.0f);
    for (int i = 0; i < N; i++) phi[i] = -i * phase * RAD;
    r = r_dot = offset = offset_dot = 0.0f;
  }

  void set(float freq_, float amp_, float phase_, float bias_) {
    freq = freq_; amp = amp_; phase = phase_; bias = bias_;
  }

  void step(float dt) {
    const float MU = 10.0f, A = 10.0f;
    // Each pair of neighbours pulls itself towards the phase lag.
    float pull[N + 1] = {0};   // pull[i] acts between joints i-1 and i
    for (int i = 1; i < N; i++) pull[i] = MU * (phi[i - 1] - phi[i] - phase * RAD);
    for (int i = 0; i < N; i++) phi[i] += dt * (2 * PI_F * freq + pull[i] - pull[i + 1]);
    if (phi[0] > 2 * PI_F)     // keep the numbers small; only differences matter
      for (int i = 0; i < N; i++) phi[i] -= 2 * PI_F;

    float acc = A * (A / 4 * (amp - r) - r_dot);
    r += dt * r_dot;
    r_dot += dt * acc;
    acc = A * (A / 4 * (bias - offset) - offset_dot);
    offset += dt * offset_dot;
    offset_dot += dt * acc;
  }

  float angle(int i) const { return r * sinf(phi[i]) + offset; }   // deg

 private:
  static constexpr float PI_F = 3.14159265f, RAD = PI_F / 180.0f;
};
