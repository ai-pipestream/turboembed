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
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <level_zero/ze_api.h>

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
    auto init_drivers = (ze_pfnInitDrivers_t)dlsym(ze, "zeInitDrivers");
    ze_init_driver_type_desc_t desc = {ZE_STRUCTURE_TYPE_INIT_DRIVER_TYPE_DESC, nullptr, ZE_INIT_DRIVER_TYPE_FLAG_GPU};
    uint32_t n = 0;
    init_drivers(&n, nullptr, &desc);
    if (!victims) fprintf(stderr, "%u drivers\n", n);
    std::atomic<bool> stop{false};
    std::vector<int> held;
    std::thread victim;
    if (victims) victim = std::thread([&] {
        // takes every number that comes free, and keeps it
        while (!stop && held.size() < 800) {
            int fd = open("/dev/null", O_RDONLY);
            if (fd >= 0) held.push_back(fd);
            std::this_thread::yield();
        }
    });
    auto before = files();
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
        fprintf(stderr, "left open by zesInit: %d\n", more);
        before = files();
    }
    size_t platforms = sycl::platform::get_platforms().size();
    auto t2 = std::chrono::steady_clock::now();
    stop = true;
    if (victims) {
        victim.join();
        int lost = 0;
        for (int fd : held) if (fcntl(fd, F_GETFD) < 0) lost++;
        printf("%s: %zu held, %d lost\n", argv[1], held.size(), lost);
    } else {
        auto ms = [](auto a, auto b) { return (long)std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count(); };
        int more = 0;
        for (auto &[fd, to] : files()) if (!before.count(fd)) { more++; fprintf(stderr, "  sycl left open %d %s\n", fd, to.c_str()); }
        fprintf(stderr, "%s: %zu platforms, guard %ld ms, sycl %ld ms\n", argv[1], platforms, ms(t0, t1), ms(t1, t2));
    }
    fflush(stdout);
    _exit(0);
}
