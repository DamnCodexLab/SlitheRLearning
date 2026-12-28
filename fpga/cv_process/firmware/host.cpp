// snake.hpp on a computer, for test_cv.py: planes.sv in C++, and what the tests call.
#include "snake.hpp"
#include <string.h>

struct Row { uint64_t w[8]; };
static Row plane[8][322];                // with an empty row above and below

Counted command(unsigned c, unsigned point) {
    static Row out[322], in[322];
    int into = c & 3, from = c >> 2 & 7, mask = c >> 5 & 7;
    Counted r{};
    for (int y = 1; y <= 320; y++) for (int i = 0; i < 8; i++) in[y].w[i] = plane[from][y].w[i] ^ (c & NOT_FROM ? ~0ull : 0);
    auto wide = [](const Row &a, int i) {
        return a.w[i] | a.w[i] << 1 | a.w[i] >> 1 | (i ? a.w[i - 1] >> 63 : 0) | (i < 7 ? a.w[i + 1] << 63 : 0);
    };
    for (int y = 0; y < 320; y++) {
        const Row *here = &in[y + 1];
        for (int i = 0; i < 8; i++) {
            uint64_t v = here->w[i];
            if (c & (NEAR4 | NEAR8)) v = wide(*here, i) | here[-1].w[i] | here[1].w[i];
            if (c & NEAR8) v |= wide(here[-1], i) | wide(here[1], i);
            if (c & NOT_GROWN) v = ~v;
            if (c & 1 << 8) v &= plane[mask][y + 1].w[i] ^ (c & 1 << 9 ? ~0ull : 0);
            if (c & POINT) v = (int)(point >> 9) == y && (int)(point >> 6 & 7) == i ? 1ull << (point & 63) : 0;
            out[y + 1].w[i] = v;
            if (c & POINT) continue;
            if (c & ONLY_NEW) v &= ~here->w[i];
            for (; v; v &= v - 1) {
                int x = 64 * i + __builtin_ctzll(v);
                if (!r.n || r.y != y) { r.x = x; r.y = y; }
                r.n++; r.sum_x += x; r.sum_y += y;
            }
        }
    }
    memcpy(plane[into], out, sizeof out);
    return r;
}
uint32_t cells(int p, int y, int word) { return plane[p][y + 1].w[word / 2] >> (word % 2 * 32); }

static Tracker tracker;
static Policy policy;
static Way way;
#define API extern "C" __declspec(dllexport)
API void reset() { tracker = Tracker(); policy.reset(); }
API void show(int p, const uint8_t *bits) { memcpy(&plane[p][1], bits, 320 * 64); }   // the leftmost cell in bit 0
API void get(int p, uint8_t *bits) { memcpy(bits, &plane[p][1], 320 * 64); }
API void run(unsigned c, unsigned point, int *out) { Counted r = command(c, point); memcpy(out, &r, sizeof r); }
API int look(unsigned now, int running, float *out) {
    int found = tracker.look(now, running);
    for (int i = 0; i < 8; i++) { Vec v = 0.01f * ground(tracker.joint[i]); out[2 * i] = v.x; out[2 * i + 1] = v.y; }
    return found;
}
API void policy_reset() { policy.reset(); }
API float see(const float *joint, const float *gait, unsigned taken, unsigned now) {
    return policy.see((const Vec *)joint, *(const Gait *)gait, taken, now);
}
API void observe(unsigned now, const float *w, float *out) { policy.observe(now, {w[0], w[1]}, {w[2], w[3]}, out); }
API void acted(const float *action) { policy.acted(action); }
API int route_from(const float *head, const float *ahead, const float *goal, float *out) {
    way.from({head[0], head[1]}, {ahead[0], ahead[1]}, {goal[0], goal[1]});
    for (int i = 0; i < way.left(); i++) { out[2 * i] = way.at(i).x; out[2 * i + 1] = way.at(i).y; }
    return way.left();
}
API int disc(float *out) {
    Vec middle{0, 0};
    int found = tracker.disc(middle);
    out[0] = middle.x;
    out[1] = middle.y;
    return found;
}
