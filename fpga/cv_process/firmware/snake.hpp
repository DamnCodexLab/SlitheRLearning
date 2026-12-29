// From the cells planes.sv holds to the V3 observation, optionally with seven distances.
//
// The first half does what inference/tracker.py does: one body out of the green, a line along
// its middle, the eight joints where the ribs of the model cover the green stripes. The work on
// cells is done by the circuit; here are only its commands and the arithmetic on the ~100
// points of the line. The second half is inference/policy.py. test_cv.py compares both.
//
// The same code runs on the FPGA (main.cpp) and on a computer (host.cpp).
// Lengths are in cm up to the joints and in m from Policy on, y goes up. A cell is 5 mm.
#pragma once
#include <initializer_list>
#include <math.h>
#include <stdint.h>
#include "config.hpp"   // written by export.py: the arena, its tape and ways, the camera

// ------------------------------------------------------------------ the circuit
enum Plane { A, B, C, GREEN, RED, DISC };
enum : unsigned { NEAR4 = 1 << 10, NEAR8 = 1 << 11, NOT_FROM = 1 << 12, NOT_GROWN = 1 << 13, ONLY_NEW = 1 << 14, POINT = 1 << 15 };
struct Counted { int n, sum_x, sum_y, x, y; };
Counted command(unsigned bits, unsigned point = 0);   // done when it returns
uint32_t cells(int plane, int y, int word);           // 32 cells of a row, the leftmost in bit 0

inline unsigned with(Plane p) { return 1 << 8 | p << 5; }
inline unsigned without(Plane p) { return 3 << 8 | p << 5; }
inline Counted make(Plane into, Plane from, unsigned how = 0) { return command(into | from << 2 | how); }
inline Counted one_cell(Plane into, int x, int y) { return command(into | POINT, y << 9 | x); }

constexpr int COLUMNS = 506, ROWS = 320, LINE = 512;
constexpr float CELL = 0.5f, MARGIN = 20.f, PI = 3.14159265f;
inline Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y}; }
inline Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y}; }
inline Vec operator*(float f, Vec a) { return {f * a.x, f * a.y}; }
inline float dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y; }
inline float norm(Vec a) { return sqrtf(dot(a, a)); }
inline Vec unit(Vec a) { float n = norm(a); return n < 1e-9f ? Vec{0, 0} : (1 / n) * a; }
inline Vec place(float x, float y) { return {(x + .5f) * CELL - MARGIN, ARENA_Y * 100 + MARGIN - (y + .5f) * CELL}; }
inline bool cell(int plane, Vec p) {
    int x = (int)floorf((p.x + MARGIN) / CELL), y = (int)floorf((ARENA_Y * 100 + MARGIN - p.y) / CELL);
    return x >= 0 && x < COLUMNS && y >= 0 && y < ROWS && cells(plane, y, x >> 5) >> (x & 31) & 1;
}

// ------------------------------------------------------------------ the snake, from its CAD
constexpr float RIB_TOP = 6.f, RIB_MIDDLE = 3.1f, RIB_HALF_WIDTH = 2.46f, RIB_AHEAD = 0.875f;
constexpr float PITCH = 4.875f, FRONT = 2.25f, LENGTH = 2.25f + 7 * 4.875f + 0.5f;
constexpr float MIN_RIBS = 0.15f;

// The floor is seen true to scale. What is higher appears further from the camera.
inline float raised(float height) { return CAMERA_HEIGHT / (CAMERA_HEIGHT - height); }
inline Vec ground(Vec p) { return CAMERA_FOOT + (1 / raised(RIB_MIDDLE)) * (p - CAMERA_FOOT); }

// Points along a line, a fixed step apart.
struct Path {
    Vec p[LINE];
    int n = 0;
    float step = 0;
    void add(Vec v) { if (n < LINE) p[n++] = v; }
    Vec at(float s) const {
        s = s / step;
        if (s <= 0) return p[0];
        if (s >= n - 1) return p[n - 1];
        int i = (int)s;
        return p[i] + (s - i) * (p[i + 1] - p[i]);
    }
    float length() const { return (n - 1) * step; }
    void reverse() { for (int i = 0; i < n / 2; i++) { Vec v = p[i]; p[i] = p[n - 1 - i]; p[n - 1 - i] = v; } }
};

// The same line with its points `step` apart.
inline void resample(const Vec *from, int n, float step, Path &to) {
    float total = 0;
    for (int i = 1; i < n; i++) total += norm(from[i] - from[i - 1]);
    int count = (int)(total / step) + 1;
    if (count < 3) count = 3;
    if (count > LINE) count = LINE;
    to.n = 0;
    to.step = total / (count - 1);
    float before = 0, length = norm(from[1] - from[0]);
    for (int i = 0, k = 1; i < count; i++) {
        float s = i * to.step;
        while (k < n - 1 && s > before + length) { before += length; k++; length = norm(from[k] - from[k - 1]); }
        float part = length > 0 ? (s - before) / length : 0;
        to.add(from[k - 1] + (part > 1 ? 1 : part) * (from[k] - from[k - 1]));
    }
}

struct Tracker {
    Vec joint[8];            // as the camera shows them, head first; the last picture's until found again
    bool known = false;
    bool turned_by_hand = false;
    uint32_t seen = 0;       // us
    // Work space; the processor has a small stack.
    Vec level[LINE];
    int size[LINE];
    Path path, line;

    // Grow from the cells in B inside the snake-coloured A, one step per command, until nothing
    // is added. Steps to 4 and to 8 neighbours take turns, which comes close to a true distance.
    int walk(bool keep, Counted &last) {
        int n = 0, idle = 0;
        for (int k = 0; idle < 2 && k < 2 * LINE; k++) {
            Counted c = make(B, B, (k & 1 ? NEAR8 : NEAR4) | with(A) | ONLY_NEW);
            idle = c.n ? 0 : idle + 1;
            if (!c.n) continue;
            last = c;
            if (keep && n < LINE) {
                size[n] = c.n;
                level[n] = place((float)c.sum_x / c.n, (float)c.sum_y / c.n);
            }
            n++;
        }
        return n < LINE ? n : LINE;
    }

    // The tip of the body beyond p: the furthest of its cells in a band along d.
    Vec run_out(Vec p, Vec d, float half) {
        d = unit(d);
        float far = 0;
        int x0 = (int)((p.x + MARGIN) / CELL), y0 = (int)((ARENA_Y * 100 + MARGIN - p.y) / CELL);
        for (int y = y0 - 24; y <= y0 + 24; y++)
            for (int x = x0 - 24; x <= x0 + 24; x++) {
                Vec v = place(x, y) - p;
                float along = dot(v, d);
                if (along > far && fabsf(v.y * d.x - v.x * d.y) <= half && cell(A, place(x, y))) far = along;
            }
        return p + far * d;
    }

    // A line along the middle of the body that holds this cell, from tip to tip.
    bool trace(int x, int y, int area) {
        Counted end{0, 0, 0, x, y};
        for (int pass = 0; pass < 2; pass++) {   // the cell furthest from any cell is a tip
            one_cell(B, end.x, end.y);
            size[0] = 1;
            walk(false, end);
        }
        // From tip to tip, all cells the same number of steps away form a cross section.
        one_cell(B, end.x, end.y);
        int n = walk(true, end);
        if (n < 12) return false;
        float half = area / (2.f * n);           // half the width of the body, in cells
        // Median size of a section, by counting.
        int below[64] = {}, median = 0;
        for (int i = 0; i < n; i++) below[size[i] < 63 ? size[i] : 63]++;
        for (int sum = 0; median < 63 && (sum += below[median]) * 2 < n;) median++;
        // The furthest cells are corners: the first sections lie slanted, the last are narrow.
        int from = 0, to = n;
        while (from < n && 2 * size[from] < median) from++;
        if (from < 2 * half) from = (int)ceilf(2 * half);
        while (to > 0 && 2 * size[to - 1] < median) to--;
        if (to - from < 4) return false;
        int back = (int)(2 * half);
        if (back < 2) back = 2;
        if (back > to - from - 1) back = to - from - 1;
        Vec first = run_out(level[from], level[from] - level[from + back], half * CELL);
        Vec last = run_out(level[to - 1], level[to - 1] - level[to - 1 - back], half * CELL);
        level[from - 1] = first;                 // from is at least 1
        if (to == LINE) to--;
        level[to] = last;
        resample(level + from - 1, to - from + 2, CELL, path);
        // Average over about a body width, twice: else the line zigzags between the ribs. The
        // ends are mirrored in the tips, so these stay where they are.
        int h = (int)(2.5f * half) / 2;
        if (h > (path.n - 1) / 2 - 1) h = (path.n - 1) / 2 - 1;
        if (h > 0) for (int round = 0; round < 2; round++) {
            Vec sum{0, 0};
            auto padded = [&](int i) {
                return i < 0 ? 2 * path.p[0] - path.p[-i]
                     : i >= path.n ? 2 * path.p[path.n - 1] - path.p[2 * (path.n - 1) - i] : path.p[i];
            };
            for (int i = -h; i <= h; i++) sum = sum + padded(i);
            for (int i = 0; i < path.n; i++) {
                line.p[i] = (1.f / (2 * h + 1)) * sum;
                sum = sum + padded(i + h + 1) - padded(i - h);
            }
            for (int i = 0; i < path.n; i++) path.p[i] = line.p[i];
        }
        for (int i = 0; i < path.n; i++) line.p[i] = path.p[i];
        resample(line.p, path.n, 0.25f, path);
        return true;
    }

    // Red cells within reach of a point, and their middle.
    int red_near(Vec p, float reach, Vec &middle) {
        int count = 0;
        Vec sum{0, 0};
        for (float y = -reach; y <= reach; y += CELL)
            for (float x = -reach; x <= reach; x += CELL)
                if (x * x + y * y <= reach * reach && cell(RED, {p.x + x, p.y + y})) { count++; sum = sum + Vec{p.x + x, p.y + y}; }
        if (count) middle = (1.f / count) * sum;
        return count;
    }

    // The joints where the 8 equally spaced ribs of the model cover the green stripes. `near`:
    // where the first joint is expected, or null; `further`: how far behind the first joint
    // along the line that point lies.
    bool from_ribs(const Vec *near, float further = 0) {
        const float pitch = PITCH * raised(RIB_MIDDLE), ahead = RIB_AHEAD * raised(RIB_MIDDLE);
        const float step = path.step;
        int k = (int)(pitch / 2 / step), more = (int)(1.5f * pitch / step);
        if (path.n <= k || path.n + 2 * more > LINE) return false;
        line.n = 0;
        line.step = step;
        Vec d = unit(path.p[0] - path.p[k]);
        for (int i = more; i > 0; i--) line.add(path.p[0] + (i * step) * d);
        for (int i = 0; i < path.n; i++) line.add(path.p[i]);
        d = unit(path.p[path.n - 1] - path.p[path.n - 1 - k]);
        for (int i = 1; i <= more; i++) line.add(path.p[path.n - 1] + (i * step) * d);
        // How much of what a rib would show there is green: its top, and the side that faces
        // the camera.
        static float green[LINE], smooth[LINE];
        int w = (int)(pitch / 4 / step);
        for (int i = 0; i < line.n; i++) {
            Vec t = unit(line.p[i + w < line.n ? i + w : line.n - 1] - line.p[i > w ? i - w : 0]);
            Vec normal{-t.y, t.x}, middle = ground(line.p[i]);
            float side = dot(CAMERA_FOOT - middle, normal) < 0 ? -1.f : 1.f;
            int hits = 0;
            for (int j = 0; j < 14; j++) {
                float across = j < 9 ? RIB_HALF_WIDTH * (j - 4) / 4 : RIB_HALF_WIDTH;
                float height = j < 9 ? RIB_TOP : 1 + (j - 9) * (RIB_TOP - 2) / 4;
                Vec p = middle + (side * across) * normal;
                hits += cell(GREEN, CAMERA_FOOT + raised(height) * (p - CAMERA_FOOT));
            }
            green[i] = hits / 14.f;
        }
        for (int i = 0; i < line.n; i++) {
            float sum = 0;
            for (int j = i - 2; j <= i + 2; j++) if (j >= 0 && j < line.n) sum += green[j];
            smooth[i] = sum / 5;
        }
        float expected = 0;
        if (near) {
            float best = 1e9f;
            for (int i = 0; i < line.n; i++) {
                float far = norm(line.p[i] - *near);
                if (far < best) { best = far; expected = i * step + further; }
            }
        }
        float best = -1e9f, found = 0, found_score = 0;
        for (float j1 = ahead + pitch / 2; j1 < line.length() - pitch * 7.5f; j1 += step) {
            float ribs = 0, gaps = 0;
            for (int i = 0; i < 8; i++) ribs += smooth[(int)((j1 - ahead + pitch * i) / step + .5f)];
            for (int i = 0; i < 9; i++) gaps += smooth[(int)((j1 - ahead + pitch * (i - .5f)) / step + .5f)];
            float score = ribs / 8 - gaps / 9, off = (j1 - expected) / pitch;
            float guess = near ? score - 0.3f * off * off : score;
            if (guess > best) { best = guess; found = j1; found_score = score; }
        }
        if (found_score < MIN_RIBS) return false;
        for (int i = 0; i < 8; i++) joint[i] = line.at(found + pitch * i);
        return true;
    }

    // Finds the snake in the picture the planes hold. running: head and tail stay as they were
    // when the snake set off, and a picture in which it has jumped is not used.
    bool look(uint32_t now, bool running) {
        // Join the ribs across the gaps, 3 cells to each side, then drop what is thinner than
        // the body: the tether cable.
        make(A, GREEN, NEAR8);
        make(A, A, NEAR4);
        make(A, A, NEAR8);
        for (int i = 0; i < 3; i++) make(A, A, (i == 1 ? NEAR4 : NEAR8) | NOT_FROM | NOT_GROWN);
        for (int i = 0; i < 2; i++) make(A, A, (i ? NEAR4 : NEAR8) | NOT_FROM | NOT_GROWN);
        for (int i = 0; i < 2; i++) make(A, A, i ? NEAR4 : NEAR8);

        // Take out one spot after the other. The snake shows about 220 cm2.
        float since = (now - seen) * 1e-6f, reach = known && since < 2 ? 17 + 24 * since : 1e9f;
        Vec centre{0, 0};
        if (known) { for (Vec v : joint) centre = centre + v; centre = 0.125f * centre; }
        Counted left = make(C, A);
        int x = 0, y = 0, area = 0;
        float least = 1e9f;
        for (int spot = 0; left.n && spot < 24; spot++) {
            one_cell(B, left.x, left.y);
            Counted last{};
            walk(false, last);
            Counted whole = make(B, B);
            int seed_x = left.x, seed_y = left.y;
            left = make(C, C, without(B));
            if (whole.n < 240 || whole.n > 1800) continue;
            float far = norm(place((float)whole.sum_x / whole.n, (float)whole.sum_y / whole.n) - centre);
            if (far > reach) continue;
            float cost = reach < 1e8f ? far : fabsf(logf(whole.n / 880.f));
            if (cost < least) { least = cost; x = seed_x; y = seed_y; area = whole.n; }
        }
        if (!area || !trace(x, y, area)) return false;
        float length = path.length(), width = area * CELL * CELL / length;
        if (length < (reach < 1e8f ? 0.4f : 0.7f) * LENGTH || length > 1.8f * LENGTH || width < 1.5f || width > 13)
            return false;

        // Head and tail as in the last picture. Before the start the red tape at the head decides,
        // unless a person has.
        Vec before[8];
        for (int i = 0; i < 8; i++) before[i] = joint[i];
        Vec a = path.p[0], b = path.p[path.n - 1];
        if (known && norm(a - joint[0]) + norm(b - joint[7]) > norm(b - joint[0]) + norm(a - joint[7])) path.reverse();
        if (!running && !turned_by_hand) {
            Vec middle;
            int head = red_near(path.p[0], 8.5f, middle), tail = red_near(path.p[path.n - 1], 8.5f, middle);
            if (tail >= 3 && tail >= 2 * head + 2) { path.reverse(); known = false; }
        }
        // The tape is on top of the first rib and tells which stripe that is, else the last
        // picture does.
        Vec tape;
        bool ribs;
        if (red_near(path.p[0], 8.5f, tape) >= 3) {
            tape = CAMERA_FOOT + (raised(RIB_MIDDLE) / raised(RIB_TOP)) * (tape - CAMERA_FOOT);
            ribs = from_ribs(&tape, RIB_AHEAD * raised(RIB_MIDDLE));
        } else ribs = from_ribs(known ? &before[0] : nullptr);
        if (!ribs) {
            // No clear stripes: spread them along the green.
            float over = length - LENGTH, front = over / 2 < -3 ? -3 : over / 2 > 1 ? 1 : over / 2;
            for (int i = 0; i < 8; i++) joint[i] = over >= -6 && over <= 12
                ? path.at(FRONT + front + PITCH * i) : path.at(length * (FRONT + PITCH * i) / LENGTH);
        }
        if (running && known) {
            float far = 0;
            for (int i = 0; i < 8; i++) far += norm(joint[i] - before[i]) / 8;
            if (far > 17 + 20 * since) {
                for (int i = 0; i < 8; i++) joint[i] = before[i];
                return false;
            }
        }
        known = true;
        seen = now;
        return true;
    }

    void turn_round() {
        for (int i = 0; i < 4; i++) { Vec v = joint[i]; joint[i] = joint[7 - i]; joint[7 - i] = v; }
        turned_by_hand = true;
    }

    // The goal: the middle of the disc cut from an envelope, in m. Of the spots of its colour
    // the largest, once 1 cm is taken off every rim, which leaves no cable; a disc of 40 cm2
    // keeps 80 cells. inference/vision.py takes the same: Vision.goal. Uses planes A to C.
    bool disc(Vec &middle) {
        make(A, DISC);
        for (int i = 0; i < 2; i++) make(A, A, (i ? NEAR4 : NEAR8) | NOT_FROM | NOT_GROWN);
        Counted left = make(C, A);
        int most = 0;
        for (int spot = 0; left.n && spot < 24; spot++) {
            one_cell(B, left.x, left.y);
            Counted last{};
            walk(false, last);
            Counted whole = make(B, B);
            left = make(C, C, without(B));
            if (whole.n <= most) continue;
            most = whole.n;
            middle = 0.01f * place((float)whole.sum_x / whole.n, (float)whole.sum_y / whole.n);
        }
        return most >= 80;
    }
};

// ------------------------------------------------------------------ inference/policy.py
constexpr int SAMPLES = 10, ACTIONS = 3, VALUES = sizeof(SCALE) / sizeof(SCALE[0]);
static_assert(VALUES == 80 || VALUES == 87, "Unexpected V3 observation size");
constexpr uint32_t MOTION_US = 1000000;
constexpr float SAMPLE_SECONDS = 0.3f, WINDOW = 2.f, SMOOTH = 0.5f, GAIN = 0.625f, LINE_SCALE = 0.3f;
constexpr float JOINT_LIMIT = 55.f, WAYPOINT_RADIUS = 0.10f, GOAL_RADIUS = 0.05f, LINE_WIDTH = 0.02f;

struct Gait { float phase[8], amplitude, offset; };   // rad, deg, deg

struct Policy {
    struct Fit { uint32_t taken; float direction, phase; Vec centre; } fit[128];
    struct Picture { uint32_t now; float ahead, metres; Vec towards; } pictures[256];
    int fits = 0, seen = 0;                            // written so far; the last 128 and 256 are there
    int first_fit = 0, first_picture = 0;
    float action[ACTIONS][4] = {};                     // oldest first

    void reset() { fits = seen = first_fit = first_picture = 0; for (auto &a : action) for (float &v : a) v = 0; }
    Fit &fitted(int i) { return fit[i & 127]; }
    Picture &picture(int i) { return pictures[i & 255]; }

    // Which way the body lies: the shape the gait commands, turned until it lies on the joints.
    static float body_direction(const Vec *joint, const Gait &gait) {
        float link[7], mean = 0;
        link[6] = 0;
        for (int i = 5; i >= 0; i--) {
            float angle = gait.amplitude * sinf(gait.phase[i + 1]) + gait.offset;
            angle = angle > JOINT_LIMIT ? JOINT_LIMIT : angle < -JOINT_LIMIT ? -JOINT_LIMIT : angle;
            link[i] = link[i + 1] + GAIN * angle * PI / 180;
        }
        Vec shape[8], p{0, 0}, o{0, 0};
        shape[7] = {0, 0};
        for (int i = 6; i >= 0; i--) { shape[i] = shape[i + 1] + Vec{cosf(link[i]), sinf(link[i])}; mean += link[i] / 7; }
        for (int i = 0; i < 8; i++) { p = p + 0.125f * shape[i]; o = o + 0.125f * joint[i]; }
        float cross = 0, along = 0;
        for (int i = 0; i < 8; i++) {
            Vec s = shape[i] - p, j = joint[i] - o;
            cross += s.x * j.y - s.y * j.x;
            along += dot(s, j);
        }
        return atan2f(cross, along) + mean;
    }

    // The direction over the last WINDOW seconds without the part that swings with the gait.
    float heading() {
        const Fit &last = fitted(fits - 1);
        float m[4][5] = {};
        for (int i = first_fit; i < fits; i++) {
            const Fit &f = fitted(i);
            float row[5] = {1, -(float)(last.taken - f.taken) * 1e-6f, sinf(f.phase), cosf(f.phase), f.direction - last.direction};
            for (int r = 0; r < 4; r++) for (int c = 0; c < 5; c++) m[r][c] += row[r] * row[c];
        }
        for (int r = 1; r < 4; r++) m[r][r] += SMOOTH;
        for (int k = 3; k > 0; k--)                    // eliminate from below; only the first is needed
            for (int r = 0; r < k; r++) {
                float f = m[r][k] / m[k][k];
                for (int c = 0; c < 5; c++) m[r][c] -= f * m[k][c];
            }
        return last.direction + m[0][4] / m[0][0];
    }

    static Vec turned(Vec v, float angle) {
        float c = cosf(angle), s = sinf(angle);
        return {c * v.x + s * v.y, c * v.y - s * v.x};
    }

    // Metres to the border or to the edge of a tape, whichever is closer, and the way there.
    static float nearest(Vec p, Vec &towards) {
        float best = p.x;
        towards = {-1, 0};
        if (ARENA_X - p.x < best) { best = ARENA_X - p.x; towards = {1, 0}; }
        if (p.y < best) { best = p.y; towards = {0, -1}; }
        if (ARENA_Y - p.y < best) { best = ARENA_Y - p.y; towards = {0, 1}; }
        for (const auto &tape : TAPES) {
            Vec along = tape[1] - tape[0];
            float t = dot(p - tape[0], along) / dot(along, along);
            Vec reach = tape[0] + (t < 0 ? 0 : t > 1 ? 1 : t) * along - p;
            float far = norm(reach);
            if (far > 0 && far - LINE_WIDTH / 2 < best) { best = far - LINE_WIDTH / 2; towards = (1 / far) * reach; }
        }
        return best;
    }

    // First hit on a wall, a long tape side or a rounded end, as in inference/policy.py.
    static float ray(Vec p, Vec u) {
        constexpr float range = 0.60f, radius = LINE_WIDTH / 2;
        if (p.x <= 0 || p.x >= ARENA_X || p.y <= 0 || p.y >= ARENA_Y) return 0;
        float d = range;
        if (u.x != 0) d = fminf(d, ((u.x > 0 ? ARENA_X : 0.f) - p.x) / u.x);
        if (u.y != 0) d = fminf(d, ((u.y > 0 ? ARENA_Y : 0.f) - p.y) / u.y);
        for (const auto &tape : TAPES) {
            Vec v = tape[1] - tape[0];
            float length = norm(v);
            Vec along = (1 / length) * v, normal{-along.y, along.x};
            float x = dot(p - tape[0], along), y = dot(p - tape[0], normal);
            float over = x < 0 ? x : x > length ? x - length : 0.f;
            if (over*over + y*y <= radius*radius) return 0;
            float dy = dot(u, normal);
            if (fabsf(y) > radius && dy != 0) {
                float t = (copysignf(radius, y) - y) / dy, at = x + t * dot(u, along);
                if (t >= 0 && at >= 0 && at <= length && t < d) d = t;
            }
            for (Vec end : tape) {
                Vec offset = end - p;
                float side = u.x * offset.y - u.y * offset.x;
                float chord = radius * radius - side * side;
                if (chord < 0) continue;
                float t = dot(offset, u) - sqrtf(chord);
                if (t >= 0 && t < d) d = t;
            }
        }
        return d / range;
    }

    // Take in a picture. joint: on the floor, m. taken, now: when it arrived and when it was understood.
    float see(const Vec *joint, const Gait &gait, uint32_t taken, uint32_t now) {
        float direction = body_direction(joint, gait);
        if (fits) direction += 2 * PI * roundf((fitted(fits - 1).direction - direction) / (2 * PI));
        Vec centre{0, 0};
        for (int i = 0; i < 8; i++) centre = centre + 0.125f * joint[i];
        fitted(fits++) = {taken, direction, gait.phase[0], centre};
        if (fits - first_fit > 128) first_fit = fits - 128;
        while (taken - fitted(first_fit).taken > WINDOW * 1e6f) first_fit++;
        Vec towards;
        float ahead = heading(), metres = nearest(centre, towards);
        picture(seen++) = {now, ahead, metres, turned(towards, ahead)};
        if (seen - first_picture > 256) first_picture = seen - 256;
        while (seen - first_picture > 1 && now - picture(first_picture + 1).now >= SAMPLES * SAMPLE_SECONDS * 1e6f) first_picture++;
        return ahead;
    }

    // What the policy sees now, after at least one picture. a, b: the waypoint ahead and the one after it.
    void observe(uint32_t now, Vec a, Vec b, float *out) {
        float ahead = picture(seen - 1).ahead;
        for (int i = 0; i < SAMPLES; i++) {
            int at = seen - 1;
            while (at > first_picture && now - picture(at).now < (uint32_t)(i * 300000)) at--;
            const Picture &p = picture(at);
            float back = p.ahead - ahead;
            *out++ = cosf(back);
            *out++ = sinf(back);
            *out++ = p.metres / LINE_SCALE;
            *out++ = p.towards.x;
            *out++ = p.towards.y;
            *out++ = (now - p.now) * 1e-6f / (SAMPLES * SAMPLE_SECONDS);
        }
        for (auto &row : action) for (float v : row) *out++ = v;
        const Fit &last = fitted(fits - 1);
        Vec centre = last.centre;
        for (Vec v : {turned(a - centre, ahead), turned(b - centre, ahead)}) { *out++ = v.x; *out++ = v.y; }
        *out++ = sinf(last.phase);
        *out++ = cosf(last.phase);
        // A gap can put the previous centre outside the two seconds used to fit the heading.
        int at = fits - 1;
        while (at > 0 && fits - at < 128 && last.taken - fitted(at).taken < MOTION_US) at--;
        Vec moved = turned(centre - fitted(at).centre, ahead);
        *out++ = moved.x;
        *out++ = moved.y;
        if (VALUES == 87) for (int i = -3; i <= 3; i++) {
            float angle = ahead + i * PI / 6;
            *out++ = ray(centre, {cosf(angle), sinf(angle)});
        }
    }

    void acted(const float *latest) {
        for (int i = 0; i < ACTIONS; i++) for (int j = 0; j < 4; j++) action[i][j] = i < ACTIONS - 1 ? action[i + 1][j] : latest[j];
    }
};

// The waypoints from a snake to a goal, both anywhere in the maze: along the ways, onward from
// the one the snake lies on and faces along, never back, the shortest such. As
// inference/policy.py finds them: route_from. test_cv.py compares the two.
struct Way {
    Vec point[NODE_COUNT + 1];
    int count = 0, next = 0;           // no waypoints: no way was found
    int left() const { return count - next; }
    Vec at(int i) const { return point[next + i < count ? next + i : count - 1]; }

    // How far p lies from a way.
    static float off(Vec p, int way) {
        Vec start = NODES[WAYS[way][0]], leg = NODES[WAYS[way][1]] - start, along = unit(leg);
        float s = dot(p - start, along), length = norm(leg);
        return norm(start + (s < 0 ? 0 : s > length ? length : s) * along - p);
    }

    int path[NODE_COUNT + 2], best[NODE_COUNT + 1], best_count;
    float shortest;
    void walk(int n, float metres, int end_a, int end_b, Vec goal) {
        if (metres >= shortest) return;
        int here = path[n - 1], before = path[n - 2];
        if ((here == end_a || here == end_b) && before != end_a && before != end_b) {   // there: along the last way to the goal
            metres += norm(goal - NODES[here]);
            if (metres < shortest - 1e-4f) {
                shortest = metres;
                best_count = n - 1;
                for (int i = 0; i < best_count; i++) best[i] = path[i + 1];
            }
            return;
        }
        for (int way = 0; way < WAY_COUNT; way++) {
            int a = WAYS[way][0], b = WAYS[way][1];
            if ((a != here && b != here) || a == before || b == before) continue;
            int to = a == here ? b : a;
            bool been = false;
            for (int i = 1; i < n; i++) been |= path[i] == to;
            if (been) continue;
            path[n] = to;
            walk(n + 1, metres + norm(NODES[to] - NODES[here]), end_a, end_b, goal);
        }
    }

    bool from(Vec head, Vec ahead, Vec goal) {
        ahead = unit(ahead);
        count = next = 0;
        // The way the snake lies on: of those within WAYPOINT_RADIUS of the nearest, the one, and
        // the direction along it, that points most the way the snake does; of two such the nearer.
        float nearest = 1e9f, least = 0;
        for (int way = 0; way < WAY_COUNT; way++) if (off(head, way) < nearest) nearest = off(head, way);
        int a = 0, b = 0;
        long most = -2000;
        for (int way = 0; way < WAY_COUNT; way++) {
            float far = off(head, way);
            if (far > nearest + WAYPOINT_RADIUS) continue;
            for (int turn = 0; turn < 2; turn++) {
                int start = WAYS[way][turn], end = WAYS[way][!turn];
                long fits = lroundf(1000 * dot(unit(NODES[end] - NODES[start]), ahead));
                if (fits > most || (fits == most && far < least)) { most = fits; least = far; a = start; b = end; }
            }
        }
        // The way the goal lies on. Beyond a corner two are as near: the first.
        int last = 0;
        nearest = 1e9f;
        for (int way = 0; way < WAY_COUNT; way++) if (off(goal, way) < nearest) nearest = off(goal, way);
        while (off(goal, last) > nearest + 1e-4f) last++;
        int end_a = WAYS[last][0], end_b = WAYS[last][1];
        if (((a == end_a && b == end_b) || (a == end_b && b == end_a)) && dot(goal - head, NODES[b] - NODES[a]) > 0) {
            point[count++] = goal;
            return true;
        }
        shortest = 1e9f;
        best_count = 0;
        path[0] = a;
        path[1] = b;
        walk(2, norm(NODES[b] - head), end_a, end_b, goal);
        if (!best_count) return false;
        for (int i = 0; i < best_count; i++) point[count++] = NODES[best[i]];
        point[count++] = goal;
        return true;
    }

    // Goes on when the head has reached a waypoint. True at the goal.
    bool reached(Vec head) {
        if (left() > 1 && norm(head - at(0)) <= WAYPOINT_RADIUS) next++;
        return left() == 1 && norm(head - at(0)) <= GOAL_RADIUS;
    }
};
