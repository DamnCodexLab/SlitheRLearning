// The loop on the FPGA, as inference/run.py on a computer: a picture, the joints, and every
// second an observation for the policy. The policy circuit walks with the actions it finds.
#include "snake.hpp"

static volatile uint32_t *const reg = (volatile uint32_t *)0x80000000;
static volatile uint32_t *const planes = (volatile uint32_t *)0x90000000;
enum { ARRIVING = 1, COMPLETE = 2, BROKEN = 4, TO_POLICY = 8, TO_COMPUTER = 16, GO = 32, SWAP = 64 };
constexpr uint32_t SECOND = 1000000;
constexpr uint32_t ACTION = SECOND, LOST = 3 * SECOND;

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

// ---------------------------------------------------- the screen, see display.sv
// What inference/run.py draws on the camera's picture, here on the cells of the last picture:
// the joints, the heading from the middle and a circle for each waypoint left.
static volatile uint32_t *const screen = (volatile uint32_t *)0xA0000000;
enum { LIME = 2 << 27, MAGENTA = 5 << 27, YELLOW = 6 << 27, WHITE = 7 << 27, RING = 1 << 26 };
constexpr float POINTS = 1.5f / CELL;            // of the screen for a cm; the floor's window begins at 20, 60
static_assert(8 + NODE_COUNT + 1 + 4 <= 24 && sizeof(TAPES) / sizeof(TAPES[0]) < 8, "display.sv has no room");

// A place in cm as the camera shows it.
static uint32_t point(Vec p) {
    int x = 20 + (int)(POINTS * (p.x + MARGIN)), y = 60 + (int)(POINTS * (ARENA_Y * 100 + MARGIN - p.y));
    return (y < 0 ? 0 : y > 1023 ? 1023 : y) << 10 | (x < 0 ? 0 : x > 1023 ? 1023 : x);
}
static void mark(int i, unsigned how, float radius, Vec p) { screen[i] = how | (int)(POINTS * radius) << 20 | point(p); }

// The floor and its strips, which no picture shows: they come from the map. A strip is as wide
// as the policy takes it to be.
static void lay_out() {
    auto rectangle = [](int i, Vec a, Vec b, float more) {
        screen[32 + 2 * i] = point(100.f * Vec{fminf(a.x, b.x) - more, fmaxf(a.y, b.y) + more});
        screen[33 + 2 * i] = point(100.f * Vec{fmaxf(a.x, b.x) + more, fminf(a.y, b.y) - more});
    };
    rectangle(0, {0, 0}, {ARENA_X, ARENA_Y}, 0);
    int i = 1;
    for (const auto &tape : TAPES) rectangle(i++, tape[0], tape[1], LINE_WIDTH / 2);
}

static void show(bool found, float ahead) {
    Vec middle{0, 0}, step{cosf(ahead), sinf(ahead)};
    for (Vec v : tracker.joint) middle = middle + 0.125f * v;
    for (int i = 0; i < 8; i++) mark(i, found ? i ? WHITE : YELLOW : 0, i ? 1.2f : 2.f, tracker.joint[i]);
    for (int i = 0; i <= NODE_COUNT; i++) {
        if (i < way.left()) mark(8 + i, LIME | RING, 100 * (i < way.left() - 1 ? WAYPOINT_RADIUS : GOAL_RADIUS), 100.f * way.at(i));
        else screen[8 + i] = 0;
    }
    for (int i = 0; i < 4; i++)                  // 20 cm of heading, on top of all
        mark(9 + NODE_COUNT + i, found ? MAGENTA : 0, i < 3 ? 0.8f : 1.5f, middle + 5.f * (i + 1) * step);
}

int main() {
    bool running = false;
    uint32_t buttons = 0, next = 0, seen = 0, pictures = 0;
    float ahead = 0;
    lay_out();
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
            show(found, ahead);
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
