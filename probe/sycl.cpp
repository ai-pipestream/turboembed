// What the SYCL runtime's start does to a process's files.
// sycl plain|guard [victims]
#include <atomic>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <map>
#include <string>
#include <sycl/sycl.hpp>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <level_zero/ze_api.h>

static int threads() {
    int n = 0;
    DIR *d = opendir("/proc/self/task");
    while (dirent *e = readdir(d)) n += e->d_name[0] != '.';
    closedir(d);
    return n;
}
static std::map<int, std::string> files() {
    std::map<int, std::string> out;
    DIR *d = opendir("/proc/self/fd");
    int own = dirfd(d);
    while (dirent *e = readdir(d)) {
        int fd = atoi(e->d_name);
        if (e->d_name[0] == '.' || fd == own) continue;
        char path[64], to[512] = {};
        snprintf(path, sizeof path, "/proc/self/fd/%d", fd);
        if (readlink(path, to, sizeof to - 1) < 0) strcpy(to, "?");
        out[fd] = to;
    }
    closedir(d);
    return out;
}
static bool keep_open() {
    sock_filter code[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_close, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    sock_fprog prog = {4, code};
    return prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 && prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) == 0;
}
int main(int argc, char **argv) {
    bool guard = !strcmp(argv[1], "guard"), victims = argc > 2;
    void *ze = dlopen("libze_loader.so.1", RTLD_NOW);
    auto init_drivers = (decltype(&zeInitDrivers))dlsym(ze, "zeInitDrivers");
    ze_init_driver_type_desc_t desc = {ZE_STRUCTURE_TYPE_INIT_DRIVER_TYPE_DESC, nullptr, ZE_INIT_DRIVER_TYPE_FLAG_GPU};
    uint32_t n = 0;
    init_drivers(&n, nullptr, &desc);
    if (!victims) fprintf(stderr, "%u drivers\n", n);
    std::atomic<bool> stop{false};
    std::thread victim;
    std::atomic<long> opened{0}, lost{0};
    if (victims) victim = std::thread([&] {
        // Holds the last 64 files it opened. The numbers a process frees
        // are handed out lowest first, so a number the driver has closed is
        // one of these a moment later.
        char name[] = "/tmp/victimXXXXXX";
        int keep = mkstemp(name);
        struct stat mine, now;
        fstat(keep, &mine);
        std::vector<int> ring(64, -1);
        for (size_t i = 0; !stop; i = (i + 1) % ring.size()) {
            if (ring[i] >= 0) {
                if (fstat(ring[i], &now) == 0 && now.st_ino == mine.st_ino && now.st_dev == mine.st_dev) close(ring[i]);
                else lost++;
            }
            ring[i] = open(name, O_RDONLY);
            opened++;
        }
        unlink(name);
    });
    auto before = files();
    if (!victims) fprintf(stderr, "threads before %d\n", threads());
    auto t0 = std::chrono::steady_clock::now();
    if (guard) {
        auto zes = (int (*)(unsigned))dlsym(ze, "zesInit");
        std::thread([&] {
            bool on = keep_open();
            int rc = zes(0);
            if (!victims) fprintf(stderr, "guard on: %d, zesInit %d\n", on, rc);
        }).join();
    }
    auto t1 = std::chrono::steady_clock::now();
    if (!victims) {
        int more = 0;
        for (auto &[fd, to] : files()) if (!before.count(fd)) { more++; fprintf(stderr, "  left open %d %s\n", fd, to.c_str()); }
        fprintf(stderr, "left open by zesInit: %d, threads now %d\n", more, threads());
        before = files();
    }
    size_t platforms = sycl::platform::get_platforms().size();
    auto t2 = std::chrono::steady_clock::now();
    stop = true;
    if (victims) {
        victim.join();
        printf("%s: %ld lost\n", argv[1], lost.load());
    } else {
        auto ms = [](auto a, auto b) { return (long)std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count(); };
        int more = 0;
        for (auto &[fd, to] : files()) if (!before.count(fd)) { more++; fprintf(stderr, "  sycl left open %d %s\n", fd, to.c_str()); }
        fprintf(stderr, "%s: %zu platforms, guard %ld ms, sycl %ld ms\n", argv[1], platforms, ms(t0, t1), ms(t1, t2));
    }
    fflush(stdout);
    _exit(0);
}
