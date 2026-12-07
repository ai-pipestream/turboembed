/* SPDX-License-Identifier: Apache-2.0 */
#ifndef TURBO_HAILO_CALLBACK_IMAGE_H
#define TURBO_HAILO_CALLBACK_IMAGE_H

#include <dlfcn.h>
#include <link.h>

namespace turbo_hailo {
namespace {

// The SDK owns copies of a std::function whose invoker and manager live in
// the submitting ELF image. A completed job need not be the last such copy.
bool keep_callback_image(const void *anchor) {
    Dl_info owner{};
    if (!dladdr(anchor, &owner)) return false;
    const auto matches = [&](void *handle) {
        link_map *mapping = nullptr;
        Dl_info image{};
        return handle && dlinfo(handle, RTLD_DI_LINKMAP, &mapping) == 0 && mapping &&
               dladdr(mapping->l_ld, &image) && image.dli_fbase == owner.dli_fbase;
    };
    void *program = dlopen(nullptr, RTLD_LAZY);
    const bool is_program = matches(program);
    if (program) dlclose(program);
    if (is_program) return true; // Includes an rlib linked directly into the executable.

    // Keep one loader reference for this image's lifetime. Never load a new
    // object or rely on the name alone: the rlib may live in another DSO.
    void *self = dlopen(owner.dli_fname, RTLD_NOLOAD | RTLD_LAZY);
    if (matches(self)) return true;
    if (self) dlclose(self);
    return false;
}

} // namespace
} // namespace turbo_hailo
#endif
