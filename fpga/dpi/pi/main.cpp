// Send a test pattern or the latest USB camera image to the FPGA via DPI.
// Direct scanout keeps desktop composition and stale frames out of the path.
// Goal: one unscaled 1920x1080 RGB image per display refresh.
#include <xf86drm.h>
#include <xf86drmMode.h>
#include "../../camera.hpp"
struct Buffer {
    uint32_t id, pitch;
    unsigned char *data;

    void create(int fd) {
        drm_mode_create_dumb b{};
        b.width = W;
        b.height = H;
        b.bpp = 32;
        check(ioctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &b), "create buffer");
        pitch = b.pitch;
        check(drmModeAddFB(fd, W, H, 24, 32, pitch, b.handle, &id), "add XRGB8888");
        drm_mode_map_dumb m{};
        m.handle = b.handle;
        check(ioctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &m), "map buffer");
        data = static_cast<unsigned char *>(mmap(nullptr, b.size, PROT_READ | PROT_WRITE,
                                                  MAP_SHARED, fd, m.offset));
        if (data == MAP_FAILED) { perror("DRM mmap"); exit(1); }
        memset(data, 0, b.size);
    }

    void pattern() {
        for (int y = 0; y < H; ++y) {
            auto row = reinterpret_cast<uint32_t *>(data + y * pitch);
            for (int x = 0; x < W; ++x)
                row[x] = ((x & 255) << 16) | ((y & 255) << 8) | ((x ^ y) & 255);
        }
    }
};

struct Display {
    int fd;
    uint32_t crtc;
    Buffer buffers[2];
    int back = 1;

    Display() {
        for (int i = 0; i < 16; ++i) {
            char path[32];
            snprintf(path, sizeof path, "/dev/dri/card%d", i);
            fd = open(path, O_RDWR);
            if (fd < 0) continue;
            auto res = drmModeGetResources(fd);
            if (!res) { close(fd); continue; }
            for (int j = 0; j < res->count_connectors; ++j) {
                auto c = drmModeGetConnector(fd, res->connectors[j]);
                if (!c) continue;
                if (c->connector_type == DRM_MODE_CONNECTOR_DPI) {
                    for (int k = 0; k < c->count_modes; ++k) {
                        auto &m = c->modes[k];
                        fprintf(stderr, "%s DPI %dx%d clock %d kHz total %dx%d\n",
                                path, m.hdisplay, m.vdisplay, m.clock, m.htotal, m.vtotal);
                        if (m.hdisplay != W || m.vdisplay != H || m.htotal != 2200 ||
                            m.vtotal != 1125 || m.clock != 37125) continue;
                        uint32_t mask = 0;
                        for (int e = 0; e < c->count_encoders; ++e) {
                            auto enc = drmModeGetEncoder(fd, c->encoders[e]);
                            if (enc) { mask |= enc->possible_crtcs; drmModeFreeEncoder(enc); }
                        }
                        if (!mask) continue;
                        crtc = res->crtcs[__builtin_ctz(mask)];
                        check(drmSetMaster(fd), "DRM master (stop display manager)");
                        for (auto &b : buffers) b.create(fd);
                        check(drmModeSetCrtc(fd, crtc, buffers[0].id, 0, 0,
                                             &c->connector_id, 1, &m), "DPI mode");
                        drmModeFreeConnector(c);
                        drmModeFreeResources(res);
                        return;
                    }
                }
                drmModeFreeConnector(c);
            }
            drmModeFreeResources(res);
            close(fd);
        }
        fprintf(stderr, "No accessible DPI 1080p15 mode. Check KMS overlay and permissions.\n");
        exit(1);
    }

    void flip() {
        check(drmModePageFlip(fd, crtc, buffers[back].id, DRM_MODE_PAGE_FLIP_EVENT,
                              nullptr), "flip");
        pollfd p{fd, POLLIN, 0};
        int ready = poll(&p, 1, 1000);
        check(ready, "DRM poll");
        if (!ready) { fprintf(stderr, "DPI flip timeout\n"); exit(1); }
        drmEventContext events{};
        events.version = 2;
        check(drmHandleEvent(fd, &events), "flip event");
        back ^= 1;
    }
};

int main(int argc, char **argv) {
    bool pattern = argc == 2 && !strcmp(argv[1], "pattern");
    if (!pattern && !((argc == 2 || argc == 3) && !strcmp(argv[1], "camera"))) {
        fprintf(stderr, "Usage: dpi pattern | dpi camera [/dev/video0]\n");
        return 2;
    }
    Display display;
    if (pattern) {
        display.buffers[display.back].pattern();
        display.flip();
        for (;;) pause();
    }
    Camera camera(argc == 3 ? argv[2] : "/dev/video0");
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    int frames = 0;
    for (;;) {
        if (!camera.capture(display.buffers[display.back].data, display.buffers[display.back].pitch)) continue;
        display.flip();
        ++frames;
        auto now = Clock::now();
        double seconds = std::chrono::duration<double>(now - start).count();
        if (seconds >= 5) {
            fprintf(stderr, "%.2f camera frames/s displayed\n", frames / seconds);
            frames = 0;
            start = now;
        }
    }
}
