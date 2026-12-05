/* SPDX-License-Identifier: Apache-2.0 */
#include "callback_image.h"
#include <cassert>

static char anchor;

#ifdef TEST_DSO
extern "C" bool prepare() {
    static const bool resident = turbo_hailo::keep_callback_image(&anchor);
    return resident;
}
#else
int main(int argc, char **argv) {
    assert(argc == 2 && turbo_hailo::keep_callback_image(&anchor));
    // This inert DSO has no jobs. First prove it normally unloads here.
    void *library = dlopen(argv[1], RTLD_NOW);
    assert(library && dlclose(library) == 0);
    assert(!dlopen(argv[1], RTLD_NOLOAD | RTLD_NOW));

    library = dlopen(argv[1], RTLD_NOW);
    assert(library);
    auto prepare = reinterpret_cast<bool (*)()>(dlsym(library, "prepare"));
    assert(prepare && prepare() && dlclose(library) == 0);
    void *reopened = dlopen(argv[1], RTLD_NOLOAD | RTLD_NOW);
    assert(reopened);
    auto again = reinterpret_cast<bool (*)()>(dlsym(reopened, "prepare"));
    assert(again && again() && dlclose(reopened) == 0);
}
#endif
