/* Exercise the unpacked x86_64 archive on a runner with no accelerator driver. */
#include <stdio.h>
#include <string.h>
#include <turbo/turbo.h>

static void log_message(void *user, uint32_t level, turbo_text message) {
    /* Enumeration can succeed after logging a warning and skipping a broken backend. */
    if (level <= 1) {
        *(int *)user = 1;
        fprintf(stderr, "runtime log level %u: ", (unsigned)level);
        fwrite(message.ptr, 1, (size_t)message.len, stderr);
        fputc('\n', stderr);
    }
}

static int check_devices(turbo_runtime *runtime, turbo_error *err) {
    uint32_t count = 0;
    turbo_device_info device = {0};
    device.struct_size = (uint32_t)sizeof(device);
    if (turbo_runtime_device_count(runtime, &count, err) != TURBO_OK) {
        fprintf(stderr, "turbo_runtime_device_count: %s\n", err->message);
        return 1;
    }
    if (count != 1) {
        fprintf(stderr, "expected one CPU device, found %u devices\n", (unsigned)count);
        return 1;
    }
    if (turbo_runtime_device_info(runtime, 0, &device, err) != TURBO_OK) {
        fprintf(stderr, "turbo_runtime_device_info: %s\n", err->message);
        return 1;
    }
    printf("device 0: %s (kind %u, backend %s)\n", device.name, (unsigned)device.kind, device.backend);
    if (device.kind != TURBO_DEVICE_CPU || strcmp(device.backend, "cpu") != 0) {
        fputs("expected device 0 to have CPU kind and backend cpu\n", stderr);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *version = turbo_version();
    const char *backends = strchr(version, ' ');
    printf("turbo_version: %s\n", version);
    if (argc != 2 || backends == NULL || strcmp(backends + 1, argv[1]) != 0) {
        fprintf(stderr, "expected linked backends: %s\n", argc == 2 ? argv[1] : "(missing argument)");
        return 1;
    }
    int warned = 0;
    turbo_runtime_desc desc = {0};
    desc.struct_size = (uint32_t)sizeof(desc);
    desc.log = log_message;
    desc.log_user_data = &warned;
    turbo_error err = {0};
    err.struct_size = (uint32_t)sizeof(err);
    turbo_runtime *runtime = NULL;
    if (turbo_runtime_create(&desc, &runtime, &err) != TURBO_OK) {
        fprintf(stderr, "turbo_runtime_create: %s\n", err.message);
        return 1;
    }
    int failed = check_devices(runtime, &err);
    turbo_runtime_release(runtime);
    return failed || warned;
}
