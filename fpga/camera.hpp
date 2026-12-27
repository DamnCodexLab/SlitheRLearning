#pragma once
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

inline void check(int result, const char *what) {
    if (result < 0) {
        perror(what);
        exit(1);
    }
}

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

    // The newest picture, still as JPEG in images[latest.index]. Queue it again after use.
    bool next(v4l2_buffer &latest) {
        pollfd p{fd, POLLIN, 0};
        int ready = poll(&p, 1, 2000);
        check(ready, "camera poll");
        if (!ready) { fprintf(stderr, "Camera timeout\n"); exit(1); }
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
        return count;
    }

    bool capture(unsigned char *data, int pitch) {
        v4l2_buffer latest{};
        if (!next(latest)) return false;
        int width, height, subsampling, color;
        if ((latest.flags & V4L2_BUF_FLAG_ERROR) ||
            tjDecompressHeader3(jpeg, images[latest.index], latest.bytesused,
                                &width, &height, &subsampling, &color) ||
            width != W || height != H) {
            check(ioctl(fd, VIDIOC_QBUF, &latest), "return invalid frame");
            fprintf(stderr, "Invalid 1080p JPEG frame\n");
            return false;
        }
        int status = tjDecompress2(jpeg, images[latest.index], latest.bytesused, data,
                                   W, pitch, H, TJPF_BGRX, TJFLAG_FASTDCT);
        check(ioctl(fd, VIDIOC_QBUF, &latest), "requeue latest");
        if (status) fprintf(stderr, "JPEG: %s\n", tjGetErrorStr2(jpeg));
        return !status;
    }
};
