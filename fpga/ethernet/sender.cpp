// Send the JPEG pictures of the camera over a dedicated 100BASE-T link. The FPGA decodes
// them, so this side only removes what the FPGA does not need: the headers and the zero
// stuffed behind each 0xFF. With a file name it also keeps every picture it sends, whole and
// one behind the other: what the FPGA saw, to look at afterwards.
#include "../camera.hpp"
#include <net/if.h>
#include <netpacket/packet.h>
#include <arpa/inet.h>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>

constexpr size_t chunk = 1024;

// The two quantization tables and the entropy coded data, or nothing if the FPGA cannot
// decode the picture. It has the standard Huffman tables built in, as the camera uses them.
std::vector<unsigned char> strip(tjhandle jpeg, const unsigned char *p, size_t size) {
    int width, height, subsampling, color;
    if (tjDecompressHeader3(jpeg, p, size, &width, &height, &subsampling, &color) ||
        width != W || height != H || subsampling != TJSAMP_422) return {};
    std::vector<unsigned char> out(128);
    out.reserve(size + 2*chunk);
    const unsigned char *end = p + size;
    p += 2;
    while (p + 4 <= end && p[1] != 0xda) {
        const unsigned char *next = p + 2 + (p[2] << 8 | p[3]);
        if (p[1] == 0xdb)
            for (p += 4; p + 65 <= next; p += 65) memcpy(&out[p[0] ? 64 : 0], p + 1, 64);
        p = next;
    }
    if (p + 4 > end) return {};
    p += 2 + (p[2] << 8 | p[3]);
    while (auto ff = static_cast<const unsigned char *>(memchr(p, 0xff, end - p))) {
        if (ff + 1 >= end || ff[1]) { end = ff; break; }
        out.insert(out.end(), p, ff + 1);
        p = ff + 2;
    }
    out.insert(out.end(), p, end);
    // The decoder looks up to 27 bits ahead. Only whole packets.
    out.resize((out.size() + 8 + chunk - 1) / chunk * chunk);
    return out;
}

// Red grows to the right, green downwards, blue is a chessboard of 120 pixels.
std::vector<unsigned char> pattern_jpeg() {
    std::vector<unsigned char> rgb;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int v : {x * 255 / (W-1), y * 255 / (H-1), (x/120 + y/120) % 2 * 255})
                rgb.push_back(v);
    unsigned char *data = nullptr;
    unsigned long size = 0;
    if (tjCompress2(tjInitCompress(), rgb.data(), W, 0, H, TJPF_RGB, &data, &size,
                    TJSAMP_422, 80, 0)) { fprintf(stderr, "%s\n", tjGetErrorStr()); exit(1); }
    return {data, data + size};
}

int main(int argc, char **argv) {
    bool pattern = argc == 3 && !strcmp(argv[1], "pattern");
    if (!pattern && !(argc >= 3 && argc <= 5 && !strcmp(argv[1], "camera"))) {
        fprintf(stderr, "Usage: sender pattern IFACE | sender camera IFACE [/dev/video0 [FILE.mjpeg]]\n");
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
    std::vector<unsigned char> data;
    if (pattern) {
        auto jpeg = pattern_jpeg();
        data = strip(tjInitDecompress(), jpeg.data(), jpeg.size());
    } else camera = std::make_unique<Camera>(argc >= 4 ? argv[3] : "/dev/video0");
    int record = argc == 5 ? open(argv[4], O_WRONLY | O_CREAT | O_TRUNC, 0644) : -1;
    if (argc == 5) check(record, argv[4]);

    using namespace std::chrono;
    auto start = steady_clock::now();
    size_t bytes = 0;
    for (unsigned frame = 0; ; ) {
        if (camera) {
            v4l2_buffer latest{};
            if (!camera->next(latest)) continue;
            data.clear();
            if (!(latest.flags & V4L2_BUF_FLAG_ERROR))
                data = strip(camera->jpeg, camera->images[latest.index], latest.bytesused);
            if (record >= 0 && !data.empty() &&
                write(record, camera->images[latest.index], latest.bytesused) < 0) {
                perror(argv[4]);                     // a full card must not stop the snake
                record = -1;
            }
            check(ioctl(camera->fd, VIDIOC_QBUF, &latest), "requeue latest");
            if (data.empty()) { fprintf(stderr, "Not a 1080p 4:2:2 JPEG\n"); continue; }
        } else std::this_thread::sleep_for(milliseconds(33));
        for (size_t n = 0; n < data.size() / chunk; ++n) {
            unsigned char p[4 + chunk] = {static_cast<unsigned char>(frame >> 8),
                static_cast<unsigned char>(frame), static_cast<unsigned char>(n >> 8),
                static_cast<unsigned char>(n)};
            memcpy(p + 4, &data[n * chunk], chunk);
            check(sendto(fd, p, sizeof p, 0, reinterpret_cast<sockaddr *>(&dest), sizeof dest),
                  "sendto");
        }
        bytes += data.size();
        if (++frame % 150 == 0) {
            auto now = steady_clock::now();
            fprintf(stderr, "%.2f frames/s, %zu KB each\n",
                    150 / duration<double>(now - start).count(), bytes / 150 / 1024);
            start = now;
            bytes = 0;
        }
    }
}
