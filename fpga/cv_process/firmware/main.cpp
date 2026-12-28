// The loop on the FPGA, as inference/run.py on a computer: a picture, the joints, and every
// 2 s an observation for the policy. The policy circuit walks with the actions it finds.
#include "snake.hpp"

static volatile uint32_t *const reg = (volatile uint32_t *)0x80000000;
static volatile uint32_t *const planes = (volatile uint32_t *)0x90000000;
enum { ARRIVING = 1, COMPLETE = 2, BROKEN = 4, TO_POLICY = 8, TO_COMPUTER = 16, GO = 32, SWAP = 64 };
constexpr uint32_t SECOND = 1000000;
constexpr uint32_t ACTION = 2 * SECOND, LOST = 3 * SECOND;

Counted command(unsigned bits, unsigned point) {
    reg[1] = point;
    reg[0] = bits;
    while (reg[0]) {}
    uint32_t some = reg[4];
    return {(int)reg[1], (int)reg[2], (int)reg[3], (int)(some & 511), (int)(some >> 9)};
}
uint32_t cells(int plane, int y, int word) { return planes[plane << 13 | y << 4 | word]; }
static uint32_t now() { return reg[5]; }

// ---------------------------------------------------- the policy circuit, see fpga/dwc/usb/dwc_usb.sv
enum { EVALUATE = 0xA4, STOP = 0xA5, WALK = 0xA6 };
static Gait gait;
static float actions[4];

static bool ask(int what, const float *observation = nullptr) {
    uint8_t answer[59], sum = 0;
    auto send = [&](uint8_t b) { while (reg[6] & TO_POLICY) {} reg[4] = b; sum += b; };
    (void)reg[7];
    send(what);
    for (int i = 0; i < 256; i++) {              // a model with fewer values uses the last ones
        int q = 0;
        if (observation && i >= 256 - VALUES) {
            float v = observation[i - 256 + VALUES] / SCALE[i - 256 + VALUES];
            q = v > 32767 ? 32767 : v < -32767 ? -32767 : (int)lrintf(v);
        }
        send((q + 32768) & 255);
        send((q + 32768) >> 8);
    }
    send(-sum);
    sum = 0;
    uint32_t begin = now();
    for (int i = 0; i < 59;) {
        uint32_t r = reg[7];
        if (r & 256) { answer[i] = r; if (i < 58) sum += answer[i]; i++; }
        else if (now() - begin > SECOND / 20) {  // no answer: zeros until it waits for a command
            for (int k = 0; k < 514; k++) send(0);
            return false;
        }
    }
    if (sum != answer[58]) return false;
    auto number = [&](int at, int bytes) {
        uint32_t v = 0;
        for (int i = 0; i < bytes; i++) v |= (uint32_t)answer[at + i] << 8 * i;
        return (int32_t)(v << (32 - 8 * bytes)) >> (32 - 8 * bytes);
    };
    if (what == WALK) for (int i = 0; i < 4; i++) actions[i] = number(2 * i, 2) / 32767.f;
    // fpga/dwc/gait.py: STATE. Equal numbers at both ends: not changed while it was sent.
    int32_t state[12];
    for (int i = 0; i < 12; i++) state[i] = number(9 + 4 * i, 4) >> 7;
    if (state[0] != state[11]) return true;      // the state of a moment ago has to do
    for (int i = 0; i < 8; i++) gait.phase[i] = state[1 + i] * (2 * PI / (1 << 25));
    gait.amplitude = state[9] / 8192.f;
    gait.offset = state[10] / 8192.f;
    return true;
}

// ---------------------------------------------------- one line of text per picture
static void letter(char c) { while (reg[6] & TO_COMPUTER) {} reg[5] = c; }
static void number(int v) {
    char digits[12];
    int n = 0;
    letter(' ');
    if (v < 0) { letter('-'); v = -v; }
    do digits[n++] = '0' + v % 10; while (v /= 10);
    while (n) letter(digits[--n]);
}

static Tracker tracker;
static Policy policy;
static Way way;
static Vec goal;

int main() {
    bool running = false;
    uint32_t buttons = 0, next = 0, seen = 0, pictures = 0;
    float ahead = 0;
    for (;;) {
        reg[2] = 0;                              // take the next picture
        uint32_t waiting = now(), taken = 0, status;
        while (!((status = reg[6]) & (ARRIVING | COMPLETE | BROKEN)) && now() - waiting < SECOND / 10) {}
        taken = now();
        if (status & (ARRIVING | COMPLETE)) {
            ask(EVALUATE);                       // the gait while the picture arrives
            while (!((status = reg[6]) & (COMPLETE | BROKEN)) && now() - taken < SECOND / 10) {}
        }
        bool found = (status & COMPLETE) && tracker.look(taken, running);
        Vec joint[8];
        for (int i = 0; i < 8; i++) joint[i] = 0.01f * ground(tracker.joint[i]);

        uint32_t pressed = reg[6] & ~buttons;
        buttons = reg[6];
        if ((pressed & SWAP) && !running && tracker.known) tracker.turn_round();
        if (found) {
            ahead = policy.see(joint, gait, taken, now());
            seen = now();
        }
        // The goal and the way to it are taken anew with every picture until the snake sets off.
        if (!running && (status & COMPLETE) && !(found && tracker.disc(goal) && way.from(joint[0], joint[0] - joint[7], goal)))
            way.count = way.next = 0;
        bool stop = false, start = false;
        if (pressed & GO) { stop = running; start = !running && found && way.left(); }
        if (start) {                             // the policy knows nothing from before, as in training
            running = true;
            policy.reset();
            ahead = policy.see(joint, gait, taken, now());
            next = now();
        }
        if (running) {
            if (found && way.reached(joint[0])) stop = true;
            if (now() - seen > LOST) stop = true;
            if (!stop && (int32_t)(now() - next) >= 0) {
                next = now() - next < ACTION ? next + ACTION : now() + ACTION;
                static float observation[VALUES];
                policy.observe(now(), way.at(0), way.at(1), observation);
                if (ask(WALK, observation) || ask(WALK, observation)) policy.acted(actions);
                else stop = true;
            }
        }
        if (stop) {
            running = false;
            for (int i = 0; i < 3 && !ask(STOP); i++) {}
        }
        if (status & COMPLETE) pictures++;
        // LD8: pictures arrive, LD9: snake found, LD10: running, LD11: last picture was broken,
        // LD12-15: waypoints left
        reg[3] = (pictures >> 2 & 1) | found << 1 | running << 2 | !!(status & BROKEN) << 3 | (way.left() & 15) << 4;
        if (status & COMPLETE) {
            letter(found ? 'S' : 'N');           // then ms since the picture came, heading (mrad), mm
            number((now() - taken) / 1000);
            number((int)(ahead * 1000));
            for (Vec v : joint) { number((int)(v.x * 1000)); number((int)(v.y * 1000)); }
            number(way.left());                  // waypoints to the goal; 0: no disc or no way, and then
            number((int)(goal.x * 1000));        // the goal is that of an earlier picture
            number((int)(goal.y * 1000));
            letter('\r');
            letter('\n');
        }
    }
}
