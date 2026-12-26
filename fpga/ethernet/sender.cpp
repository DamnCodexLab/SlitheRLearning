// Send 640x360 RGB over a dedicated 100BASE-T link. Half-row packets
// keep each payload below the MTU so the FPGA can stream pixels directly.
#include "../camera.hpp"
#include <net/if.h>
#include <netpacket/packet.h>
#include <arpa/inet.h>
#include <thread>
#include <memory>
#include <future>
#include <algorithm>

constexpr int rows = 360, half = 320;
static unsigned char image[2][H][W][4];

void packet(unsigned char *p, unsigned frame, int n, bool pattern) {
    p[0] = frame >> 8;
    p[1] = frame;
    p[2] = n >> 8;
    p[3] = n;
    p += 4;
    int y = n / 2;
    for (int i = 0; i < half; ++i) {
        int x = (n % 2) * half + i;
        if (pattern) {
            *p++ = x;
            *p++ = y;
            *p++ = x ^ y;
        } else {
            // Sample the center of each 3x3 block. Camera memory is BGRX.
            auto pixel = image[frame%2][3*y+1][3*x+1];
            *p++ = pixel[2];
            *p++ = pixel[1];
            *p++ = pixel[0];
        }
    }
}

int main(int argc, char **argv) {
    bool pattern = argc == 3 && !strcmp(argv[1], "pattern");
    if (!pattern && !((argc == 3 || argc == 4) && !strcmp(argv[1], "camera"))) {
        fprintf(stderr, "Usage: sender pattern IFACE | sender camera IFACE [/dev/video0]\n");
        return 2;
    }
    sockaddr_ll dest{};
    dest.sll_family = AF_PACKET;
    dest.sll_protocol = htons(0x88b5);
    dest.sll_ifindex = if_nametoindex(argv[2]);
    if (!dest.sll_ifindex) { perror(argv[2]); return 1; }
    dest.sll_halen = 6;
    dest.sll_addr[0] = 2;
    dest.sll_addr[5] = 1;
    int fd = socket(AF_PACKET, SOCK_DGRAM, 0);
    check(fd, "AF_PACKET (requires CAP_NET_RAW)");
    std::unique_ptr<Camera> camera;
    if (!pattern) camera = std::make_unique<Camera>(argc == 4 ? argv[3] : "/dev/video0");

    using namespace std::chrono;
    // Decode into the other buffer while the previous image is on the wire.
    auto transmit = [&](unsigned frame) {
        auto first = steady_clock::now();
        for (int n = 0; n < 2*rows; ++n) {
            unsigned char p[4+half*3];
            packet(p, frame, n, pattern);
            if (n % 16 == 0) std::this_thread::sleep_until(first + microseconds(81*n));
            check(sendto(fd, p, sizeof p, 0, reinterpret_cast<sockaddr *>(&dest),
                         sizeof dest), "sendto");
        }
    };
    auto start = steady_clock::now();
    auto next = start;
    std::future<void> sending;
    unsigned frame = 0;
    while (true) {
        if (camera && !camera->capture(&image[frame%2][0][0][0], W*4)) continue;
        if (sending.valid()) sending.get();
        std::this_thread::sleep_until(next);
        sending = std::async(std::launch::async, transmit, frame);
        auto now = steady_clock::now();
        next = std::max(next + nanoseconds(1000000000/15), now + milliseconds(58));
        if (++frame % 75 == 0) {
            fprintf(stderr, "%.2f frames/s scheduled\n", 75 / duration<double>(next-start).count());
            start = next;
        }
    }
}
