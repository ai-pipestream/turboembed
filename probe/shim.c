// LD_PRELOAD: says which code closes a descriptor that is not open.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <stdio.h>
#include <unistd.h>
static int (*real_close)(int);
static __thread int inside;
int close(int fd) {
    if (!real_close) real_close = (int (*)(int))dlsym(RTLD_NEXT, "close");
    int r = real_close(fd);
    if (r < 0 && errno == EBADF && fd >= 0 && !inside) {
        inside = 1;
        void *b[24];
        int n = backtrace(b, 24);
        char line[64];
        int k = snprintf(line, sizeof line, "STRAY close(%d) = EBADF\n", fd);
        if (write(2, line, k) < 0) {}
        backtrace_symbols_fd(b, n, 2);
        inside = 0;
        errno = EBADF;
    }
    return r;
}
