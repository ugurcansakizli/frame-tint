// ftgrab: streams live long-exposure grayscale frames from one of the Steam Frame's tracking cameras.
//
//   ./ftgrab <camera index> <frame count (0 = stream)> <output folder> [every Nth]
//
// When <frame count> is 0, every long-exposure frame is written to stdout as a 24-byte header
// ("FTG1", uint32 w, uint32 h, uint32 seq, double timestamp) followed by w*h uint8 gray bytes. The timestamp is the
// camera's own capture time (CLOCK_MONOTONIC), so it does not depend on how late this program or its reader woke up.
//
// Buffer access (no root required):
//   - XRService captures tracking cameras into V4L2 dma-buf buffers.
//   - driver_frametint (inside vrserver, XRService's parent) duplicates those dma-buf fds via pidfd_getfd
//     and lends them to this installed binary over /run/user/<uid>/frametint/cameras.sock (SCM_RIGHTS).
//   - Buffers are mapped PROT_READ only; nothing is ever written to the cameras or XRService.
//   - Adapted from Passthrough PiP for Steam Frame (MIT, Copyright (c) 2026 Sippbox).
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/videodev2.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "fd_protocol_c.h"

#define MAXBUF 16

static char **g_argv;
static int g_stream = 0;

// When streaming, camera pauses/restarts are normal (headset taken off). Wait 1 s and re-exec cleanly.
static int problem(const char *msg) {
  int again = getenv("FTG_RETRY") != NULL;
  if (!g_stream || !again) fprintf(stderr, "%s%s\n", g_stream ? "WAITING: " : "PROBLEM: ", msg);
  if (!g_stream) return 1;
  setenv("FTG_RETRY", "1", 1);
  sleep(1);
  execv("/proc/self/exe", g_argv);
  return 1;
}

static double now_s(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec / 1e9;
}

// The kernel's capture time if it is on our clock and believable, otherwise the time we noticed the frame.
static double frame_time(uint32_t flags, double captured, double noticed) {
  const int mono = (flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC;
  return mono && captured <= noticed && noticed - captured < 0.5 ? captured : noticed;
}

static int query_buf(int vfd, int i, struct v4l2_buffer *b, struct v4l2_plane *pl) {
  memset(b, 0, sizeof *b);
  memset(pl, 0, sizeof(struct v4l2_plane) * VIDEO_MAX_PLANES);
  b->type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
  b->index = (uint32_t)i;
  b->m.planes = pl;
  b->length = VIDEO_MAX_PLANES;
  return ioctl(vfd, VIDIOC_QUERYBUF, b) == 0;
}

static void cpu_access(int fd, int begin) {
  struct dma_buf_sync s = {0};
  s.flags = DMA_BUF_SYNC_READ | (begin ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END);
  ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}

static float mean_brightness(const uint8_t *p, int w, int h, int pitch) {
  uint64_t sum = 0, cnt = 0;
  int dy = h / 32 > 0 ? h / 32 : 1;
  int dx = w / 32 > 0 ? w / 32 : 1;
  for (int y = dy / 2; y < h; y += dy)
    for (int x = dx / 2; x < w; x += dx) {
      sum += p[(size_t)y * pitch + x];
      cnt++;
    }
  return cnt ? (float)sum / cnt : 0.f;
}

static const char *ask_driver(int index, char *node, size_t cap, int *xr, int *nbuf, int *xrfd, int *ourfd) {
  int s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  if (s < 0) return "socket failed";
  struct sockaddr_un a;
  memset(&a, 0, sizeof a);
  a.sun_family = AF_UNIX;
  snprintf(a.sun_path, sizeof a.sun_path, "/run/user/%d/frametint/cameras.sock", (int)getuid());
  if (connect(s, (struct sockaddr *)&a, sizeof a)) {
    close(s);
    return "the Frame Tint camera driver is not loaded (restart SteamVR; was it installed?)";
  }
  struct FT_Req req = {FT_MAGIC, FT_VERSION, 1u << index};
  if (send(s, &req, sizeof req, MSG_NOSIGNAL) != (ssize_t)sizeof req) {
    close(s);
    return "could not talk to the camera driver";
  }
  struct FT_Reply rep;
  memset(&rep, 0, sizeof rep);
  struct iovec io = {&rep, sizeof rep};
  union {
    struct cmsghdr h;
    char b[CMSG_SPACE(sizeof(int) * 64)];
  } ctl;
  struct msghdr m;
  memset(&m, 0, sizeof m);
  m.msg_iov = &io;
  m.msg_iovlen = 1;
  m.msg_control = ctl.b;
  m.msg_controllen = sizeof ctl.b;
  struct timeval tv = {3, 0};
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  ssize_t n = recvmsg(s, &m, MSG_CMSG_CLOEXEC);
  close(s);
  if (n != (ssize_t)sizeof rep) return "the camera driver gave no answer";
  if (rep.status != 0) {
    switch (rep.status) {
      case 1: return "the camera driver did not understand the request";
      case 2: return "the camera driver refused this program (must be the installed ftgrab)";
      case 3: return "XRService has not logged its camera nodes yet (headset idle?)";
      case 4: return "the cameras have no capture buffers right now (headset idle?)";
      case 5: return "the camera driver could not copy XRService's buffers";
      default: return "the camera driver reported a problem";
    }
  }
  if (rep.cameraCount != 1) return "unexpected answer from the camera driver";
  int got = 0, fds[64];
  for (struct cmsghdr *c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c)) {
    if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
      got = (int)((c->cmsg_len - CMSG_LEN(0)) / sizeof(int));
      if (got > 64) got = 64;
      memcpy(fds, CMSG_DATA(c), sizeof(int) * (size_t)got);
    }
  }
  int bc = rep.cams[0].bufferCount;
  if (got != bc || bc <= 0 || bc > MAXBUF) {
    for (int i = 0; i < got; i++) close(fds[i]);
    return "the camera driver sent the wrong number of buffers";
  }
  *xr = rep.xrPid;
  *nbuf = bc;
  snprintf(node, cap, "%s", rep.cams[0].node);
  for (int i = 0; i < bc; i++) {
    xrfd[i] = rep.cams[0].xrFds[i];
    ourfd[i] = fds[i];
  }
  return NULL;
}

int main(int argc, char **argv) {
  int index = argc > 1 ? atoi(argv[1]) : 0;
  int want = argc > 2 ? atoi(argv[2]) : 5;
  const char *outdir = argc > 3 ? argv[3] : ".";
  int every = argc > 4 ? atoi(argv[4]) : 10;
  if (every < 1) every = 1;
  int stream = want == 0;
  g_argv = argv;
  g_stream = stream;

  int quiet = getenv("FTG_RETRY") != NULL;
  FILE *info = stream ? stderr : stdout;
  FILE *devnull = NULL;
  if (quiet) {
    devnull = fopen("/dev/null", "w");
    if (devnull) info = devnull;
  }

  char node[64] = "";
  int xr = 0, nbuf = 0, xrfd[MAXBUF], ourfd[MAXBUF];
  const char *err = ask_driver(index, node, sizeof node, &xr, &nbuf, xrfd, ourfd);
  if (err) return problem(err);
  fprintf(info, "XRService pid %d; camera %d is %s\n", xr, index, node);

  int vfd = open(node, O_RDWR | O_NONBLOCK | O_CLOEXEC);
  if (vfd < 0) {
    fprintf(stderr, "PROBLEM: can't open %s: %s\n", node, strerror(errno));
    return 1;
  }
  struct v4l2_format fmt;
  memset(&fmt, 0, sizeof fmt);
  fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
  if (ioctl(vfd, VIDIOC_G_FMT, &fmt)) {
    fprintf(stderr, "PROBLEM: %s: VIDIOC_G_FMT: %s\n", node, strerror(errno));
    return 1;
  }
  int w = (int)fmt.fmt.pix_mp.width;
  int h = (int)fmt.fmt.pix_mp.height;
  int reported = (int)fmt.fmt.pix_mp.plane_fmt[0].bytesperline;
  fprintf(info, "picture size %dx%d, reported row pitch %d bytes\n", w, h, reported);
  if (w <= 0 || h <= 0 || w > 4096 || h > 4096) {
    fprintf(stderr, "PROBLEM: unexpected picture size\n");
    return 1;
  }

  size_t len[MAXBUF];
  uint8_t *map[MAXBUF];
  double newest = 0;
  struct v4l2_buffer b;
  struct v4l2_plane pl[VIDEO_MAX_PLANES];
  size_t smallest = (size_t)-1;
  for (int i = 0; i < nbuf; i++) {
    if (!query_buf(vfd, i, &b, pl) || b.memory != V4L2_MEMORY_DMABUF || pl[0].m.fd != xrfd[i])
      return problem("camera buffers do not match what the driver copied (the cameras restarted)");
    double bt = b.timestamp.tv_sec + b.timestamp.tv_usec * 1e-6;
    len[i] = pl[0].length;
    if (bt > newest) newest = bt;
    map[i] = mmap(NULL, len[i], PROT_READ, MAP_SHARED, ourfd[i], 0);
    if (map[i] == MAP_FAILED) {
      fprintf(stderr, "PROBLEM: mmap: %s\n", strerror(errno));
      return 1;
    }
    if (len[i] < smallest) smallest = len[i];
  }
  fprintf(info, "%d shared buffers of %zu bytes each\n", nbuf, len[0]);

  // Auto-detect actual row stride (not always equal to reported bytesperline).
  int cand[64], ncand = 0;
  int widest = (int)(smallest / (size_t)h);
  if (widest > w + 512) widest = w + 512;
  if (widest < w) {
    fprintf(stderr, "PROBLEM: buffers too small\n");
    return 1;
  }
  cand[ncand++] = w;
  if (reported > w && reported <= widest) cand[ncand++] = reported;
  for (int p = (w + 31) / 32 * 32; p <= widest && ncand < 64; p += 32) {
    int dup = 0;
    for (int k = 0; k < ncand; k++) dup |= (cand[k] == p);
    if (!dup) cand[ncand++] = p;
  }
  double score[64] = {0};
  int pitch = (ncand == 1) ? cand[0] : 0;
  int pitch_frames = 0;

  if (!stream) mkdir(outdir, 0755);
  uint8_t *copy = malloc((size_t)w * (size_t)h);
  if (!copy) {
    fprintf(stderr, "PROBLEM: out of memory\n");
    return 1;
  }

  double last_ts = newest;
  double period = 0, next_due = 0;  // seconds between exposures, and when the next one should show up
  uint32_t prev_seq = 0;
  float prev_mean = -1.f, recent_long = 0.f;
  int long_parity = -1, dim_run = 0;
  int saved = 0, longs = 0, paused = 0;
  double started = now_s(), last_frame = started;

  while (stream || saved < want) {
    double t = now_s();
    if (!stream && t - last_frame > 10.0)
      return problem("no new camera frames for 10 seconds (headset idle or taken off?)");
    if (stream && t - last_frame > 1.5 && !paused) {
      paused = 1;
      fprintf(stderr, "camera paused (headset not worn); waiting...\n");
    }

    int best = -1;
    uint32_t best_seq = 0, best_flags = 0;
    double best_ts = 0;
    for (int i = 0; i < nbuf; i++) {
      if (!query_buf(vfd, i, &b, pl) || pl[0].m.fd != xrfd[i])
        return problem("camera buffers changed (the cameras restarted)");
      double bt = b.timestamp.tv_sec + b.timestamp.tv_usec * 1e-6;
      if (!(b.flags & V4L2_BUF_FLAG_QUEUED) && bt > last_ts && (best < 0 || bt < best_ts)) {
        best = i;
        best_seq = b.sequence;
        best_ts = bt;
        best_flags = b.flags;
      }
    }
    if (best < 0) {
      // Sleep until just before the next exposure is due instead of asking the kernel about every buffer each millisecond.
      double wait = next_due - 0.002 - now_s();
      if (paused) usleep(20000);
      else if (wait > 0.001) usleep((useconds_t)((wait < 0.02 ? wait : 0.02) * 1e6));
      else usleep(1000);
      continue;
    }
    if (paused) {
      paused = 0;
      fprintf(stderr, "camera live again\n");
    }
    if (prev_seq && best_seq > prev_seq && best_seq - prev_seq < 4) {
      double gap = (best_ts - last_ts) / (best_seq - prev_seq);
      if (gap > 0.004 && gap < 0.1) period = period > 0 ? period + (gap - period) * 0.1 : gap;
    }
    next_due = period > 0 ? t + period : 0;
    last_ts = best_ts;
    last_frame = t;

    cpu_access(ourfd[best], 1);
    float mean = mean_brightness(map[best], w, h, pitch ? pitch : cand[0]);
    int follows = (prev_mean >= 0.f && best_seq == prev_seq + 1);
    float before = prev_mean;
    prev_seq = best_seq;
    prev_mean = mean;

    int is_long;
    if (follows && mean >= before * 1.5f + 2.f) {
      is_long = 1;
      long_parity = (int)(best_seq & 1u);
    } else if (follows && before >= mean * 1.5f + 2.f) {
      is_long = 0;
      long_parity = (int)(~best_seq & 1u);
    } else if (long_parity >= 0) {
      is_long = ((int)(best_seq & 1u) == long_parity);
    } else {
      is_long = 0;
    }
    if (is_long && recent_long > 0.f && mean < 0.5f * recent_long && ++dim_run < 3) is_long = 0;
    if (!is_long) {
      cpu_access(ourfd[best], 0);
      continue;
    }
    dim_run = 0;
    recent_long = recent_long > 0.f ? recent_long + (mean - recent_long) * 0.2f : mean;

    if (!pitch) {
      int rows = (int)((size_t)w * (size_t)h / (size_t)cand[ncand - 1]) - 1;
      double s[64], lo = 1e30, lo2 = 1e30;
      for (int k = 0; k < ncand; k++) {
        uint64_t diff = 0, cnt = 0;
        for (int y = 0; y + 1 < rows; y += 3)
          for (int x = 0; x < w; x += 3, cnt++)
            diff += (uint64_t)abs((int)map[best][(size_t)y * cand[k] + x] - (int)map[best][(size_t)(y + 1) * cand[k] + x]);
        s[k] = cnt ? (double)diff / (double)cnt : 0.0;
        if (s[k] < lo) { lo2 = lo; lo = s[k]; }
        else if (s[k] < lo2) { lo2 = s[k]; }
      }
      cpu_access(ourfd[best], 0);
      if (ncand > 1 && !(lo2 > lo * 1.25 && lo2 - lo > 1.5)) continue;
      for (int k = 0; k < ncand; k++) score[k] += s[k];
      if (++pitch_frames < 4) continue;
      int bk = 0;
      for (int k = 1; k < ncand; k++)
        if (score[k] < score[bk]) bk = k;
      pitch = cand[bk];
      fprintf(info, "detected camera row pitch: %d bytes\n", pitch);
      continue;
    }

    for (int y = 0; y < h; y++) memcpy(copy + (size_t)y * (size_t)w, map[best] + (size_t)y * (size_t)pitch, (size_t)w);
    cpu_access(ourfd[best], 0);
    // Tear check: skip if XRService re-queued this buffer while we copied.
    if (!query_buf(vfd, best, &b, pl) || (b.flags & V4L2_BUF_FLAG_QUEUED) || b.sequence != best_seq) continue;
    if (longs++ % every) continue;

    if (stream) {
      struct {
        char magic[4];
        uint32_t w, h, seq;
        double ts;
      } hd = {{'F', 'T', 'G', '1'}, (uint32_t)w, (uint32_t)h, best_seq, frame_time(best_flags, best_ts, t)};
      if (fwrite(&hd, sizeof hd, 1, stdout) != 1 || fwrite(copy, 1, (size_t)w * (size_t)h, stdout) != (size_t)w * (size_t)h ||
          fflush(stdout)) {
        free(copy);
        if (devnull) fclose(devnull);
        return 0;
      }
      continue;
    }

    char path[700];
    snprintf(path, sizeof path, "%s/live_%02d.pgm", outdir, saved);
    FILE *f = fopen(path, "wb");
    if (!f) {
      fprintf(stderr, "PROBLEM: can't write %s: %s\n", path, strerror(errno));
      free(copy);
      return 1;
    }
    fprintf(f, "P5\n%d %d\n255\n", w, h);
    fwrite(copy, 1, (size_t)w * (size_t)h, f);
    fclose(f);
    printf("saved %s (seq %u, brightness %.0f, %.1f s)\n", path, best_seq, mean, now_s() - started);
    saved++;
  }
  free(copy);
  if (devnull) fclose(devnull);
  printf("DONE: %d live frames saved in %s\n", saved, outdir);
  return 0;
}
