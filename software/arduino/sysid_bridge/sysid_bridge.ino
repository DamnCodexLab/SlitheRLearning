// Serial bridge for system identification (software/sysid). Arduino Mega 2560, 8 servos on pins 2..9.
// Servo index k = 0..7 is pin 2 + k; k = 0 is the tail servo, k = 7 the head servo (same as snake_gait).
// The PC owns the angle mapping and the soft limits; this sketch only forwards pulse widths.
//
// Safety:
//   - After reset the servos are DETACHED (limp). Nothing moves until the PC sends 'A'.
//   - Every pulse is clamped to 1500 +- HARD_LIMIT_US.
//   - While armed, if no valid 'C' frame arrives for timeout_ms (default 300 ms) all servos detach.
//   - 'D' detaches all servos at once (emergency stop). Re-arming needs a new 'A'.
//
// Protocol, 115200 baud, one ASCII line per message ('\n' terminated):
//   PC -> Arduino
//     C <seq> <us0> ... <us7>   pulse widths for servo index 0..7; stored, and written when armed
//     A                         arm: write the stored pulses, then attach the servos
//     D                         disarm: detach every servo
//     P <seq>                   ping
//     L <0|1>                   built-in LED off / on (camera latency test)
//     T <ms>                    set the watchdog timeout, 50..2000 ms
//   Arduino -> PC
//     READY sysid_bridge 1 8
//     K <seq> <t_rx_us> <t_wr_us> <clamped>   after every C frame (micros() at receipt and after writing)
//     Q <seq> <t_us>                          ping reply
//     G <state> <t_us>                        LED changed
//     S <armed|disarmed> <t_us>
//     E <reason> <t_us>                       timeout, parse, length

#include <Servo.h>
#include <stdlib.h>

const int N = 8;
const int SERVO_PIN[N] = {2, 3, 4, 5, 6, 7, 8, 9};
const int CENTER_US = 1500;
const int HARD_LIMIT_US = 600;  // +-60 deg at 10 us/deg; the PC keeps the real limit
const int LED = LED_BUILTIN;

Servo servo[N];
int pulse[N];
bool armed = false;
unsigned long last_cmd_us = 0;
unsigned long timeout_us = 300000UL;
char line[96];
int len = 0;
bool overflow = false;

void reply(const char* tag, const char* text) {
  Serial.print(tag);
  Serial.print(' ');
  Serial.print(text);
  Serial.print(' ');
  Serial.println(micros());
}

void disarm(const char* reason) {
  for (int k = 0; k < N; k++) servo[k].detach();
  armed = false;
  if (reason) reply("E", reason);
  reply("S", "disarmed");
}

void arm() {
  for (int k = 0; k < N; k++) {
    servo[k].writeMicroseconds(pulse[k]);  // set the pulse before the first frame goes out
    servo[k].attach(SERVO_PIN[k], 500, 2500);
    servo[k].writeMicroseconds(pulse[k]);
  }
  armed = true;
  last_cmd_us = micros();
  reply("S", "armed");
}

void command(char* p, unsigned long t_rx) {
  char* end;
  long seq = strtol(p, &end, 10);
  if (end == p) { reply("E", "parse"); return; }
  int value[N];
  int clamped = 0;
  for (int k = 0; k < N; k++) {
    p = end;
    long v = strtol(p, &end, 10);
    if (end == p) { reply("E", "length"); return; }
    if (v > CENTER_US + HARD_LIMIT_US) { v = CENTER_US + HARD_LIMIT_US; clamped++; }
    if (v < CENTER_US - HARD_LIMIT_US) { v = CENTER_US - HARD_LIMIT_US; clamped++; }
    value[k] = (int)v;
  }
  for (int k = 0; k < N; k++) {
    pulse[k] = value[k];
    if (armed) servo[k].writeMicroseconds(pulse[k]);
  }
  unsigned long t_wr = micros();
  if (armed) last_cmd_us = t_rx;
  Serial.print("K ");
  Serial.print(seq);
  Serial.print(' ');
  Serial.print(t_rx);
  Serial.print(' ');
  Serial.print(t_wr);
  Serial.print(' ');
  Serial.println(clamped);
}

void handle(char* s, unsigned long t_rx) {
  char* end;
  switch (s[0]) {
    case 'C': command(s + 1, t_rx); break;
    case 'A': arm(); break;
    case 'D': disarm(0); break;
    case 'P': {
      long seq = strtol(s + 1, &end, 10);
      Serial.print("Q ");
      Serial.print(seq);
      Serial.print(' ');
      Serial.println(t_rx);
      break;
    }
    case 'L': {
      int on = strtol(s + 1, &end, 10) != 0;
      digitalWrite(LED, on ? HIGH : LOW);
      reply("G", on ? "1" : "0");
      break;
    }
    case 'T': {
      long ms = strtol(s + 1, &end, 10);
      if (ms < 50) ms = 50;
      if (ms > 2000) ms = 2000;
      timeout_us = (unsigned long)ms * 1000UL;
      reply("S", armed ? "armed" : "disarmed");
      break;
    }
    default: reply("E", "parse");
  }
}

void setup() {
  for (int k = 0; k < N; k++) pulse[k] = CENTER_US;
  pinMode(LED, OUTPUT);
  digitalWrite(LED, LOW);
  Serial.begin(115200);
  Serial.println("READY sysid_bridge 1 8");
}

void loop() {
  while (Serial.available()) {
    unsigned long t_rx = micros();
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      line[len] = 0;
      if (overflow) reply("E", "length");
      else if (len > 0) handle(line, t_rx);
      len = 0;
      overflow = false;
    } else if (len < (int)sizeof(line) - 1) {
      line[len++] = c;
    } else {
      overflow = true;
    }
  }
  if (armed && micros() - last_cmd_us > timeout_us) disarm("timeout");
}
