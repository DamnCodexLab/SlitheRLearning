// Send a test pattern or the latest USB camera image to the FPGA via DPI.
// Direct scanout keeps desktop composition and stale frames out of the path.
// Goal: one unscaled 1920x1080 RGB image per display refresh.
#include <xf86drm.h>
#include <xf86drmMode.h>
#include <linux/videodev2.h>
#include <turbojpeg.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>

constexpr int W = 1920, H = 1080;

void check(int result, const char *what) {
    if (result < 0) {
        perror(what);
        exit(1);
    }
}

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

struct Camera {
    int fd;
    unsigned char *images[4];
    tjhandle jpeg = tjInitDecompress();

    Camera(const char *device) {
        fd = open(device, O_RDWR | O_NONBLOCK);
        check(fd, device);
        v4l2_format f{};
        f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        auto &pix = f.fmt.pix;
        pix.width = W;
        pix.height = H;
        pix.pixelformat = V4L2_PIX_FMT_MJPEG;
        check(ioctl(fd, VIDIOC_S_FMT, &f), "set MJPEG");
        if (pix.width != W || pix.height != H || pix.pixelformat != V4L2_PIX_FMT_MJPEG) {
            fprintf(stderr, "Camera must support 1920x1080 MJPEG\n");
            exit(1);
        }
        v4l2_requestbuffers req{};
        req.type = f.type;
        req.memory = V4L2_MEMORY_MMAP;
        req.count = 4;
        check(ioctl(fd, VIDIOC_REQBUFS, &req), "camera buffers");
        for (unsigned i = 0; i < req.count && i < 4; ++i) {
            v4l2_buffer b{};
            b.type = req.type;
            b.memory = req.memory;
            b.index = i;
            check(ioctl(fd, VIDIOC_QUERYBUF, &b), "query buffer");
            images[i] = static_cast<unsigned char *>(mmap(nullptr, b.length, PROT_READ | PROT_WRITE,
                                                           MAP_SHARED, fd, b.m.offset));
            if (images[i] == MAP_FAILED) { perror("camera mmap"); exit(1); }
            check(ioctl(fd, VIDIOC_QBUF, &b), "queue");
        }
        check(ioctl(fd, VIDIOC_STREAMON, &f.type), "stream on");
    }

    bool capture(Buffer &out) {
        pollfd p{fd, POLLIN, 0};
        int ready = poll(&p, 1, 2000);
        check(ready, "camera poll");
        if (!ready) { fprintf(stderr, "Camera timeout\n"); exit(1); }
        v4l2_buffer latest{};
        int count = 0;
        while (count < 4) {
            v4l2_buffer b{};
            b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            b.memory = V4L2_MEMORY_MMAP;
            if (ioctl(fd, VIDIOC_DQBUF, &b) < 0) {
                if (errno == EAGAIN) break;
                check(-1, "dequeue");
            }
            if (count++) check(ioctl(fd, VIDIOC_QBUF, &latest), "requeue");
            latest = b;
        }
        if (!count) return false;
        int width, height, subsampling, color;
        if ((latest.flags & V4L2_BUF_FLAG_ERROR) ||
            tjDecompressHeader3(jpeg, images[latest.index], latest.bytesused,
                                &width, &height, &subsampling, &color) ||
            width != W || height != H) {
            check(ioctl(fd, VIDIOC_QBUF, &latest), "return invalid frame");
            fprintf(stderr, "Invalid 1080p JPEG frame\n");
            return false;
        }
        int status = tjDecompress2(jpeg, images[latest.index], latest.bytesused, out.data,
                                   W, out.pitch, H, TJPF_BGRX, TJFLAG_FASTDCT);
        check(ioctl(fd, VIDIOC_QBUF, &latest), "requeue latest");
        if (status) fprintf(stderr, "JPEG: %s\n", tjGetErrorStr2(jpeg));
        return !status;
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
        if (!camera.capture(display.buffers[display.back])) continue;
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
