/* SPDX-License-Identifier: Apache-2.0
 *
 * One element of a frame, to and from the float it stands for, by the
 * stream's quantization (embed.h's Stream). Inline, so the loops that
 * fill a frame and pool one compile around them.
 */

#ifndef TURBO_HAILO_QUANTIZE_H
#define TURBO_HAILO_QUANTIZE_H

#include "embed.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace turbo_hailo {

/* x in the stream's integer type, rounded to nearest and held to its range. */
inline uint16_t quantize(const Stream &s, float x) {
    const float hi = s.element_bytes == 2 ? 65535.f : 255.f;
    return static_cast<uint16_t>(std::fmin(hi, std::fmax(0.f, std::nearbyint(x / s.scale + s.zero_point))));
}

inline void put(const Stream &s, uint8_t *frame, size_t i, float x) {
    const uint16_t v = quantize(s, x);
    if (s.element_bytes == 2) {
        std::memcpy(frame + 2 * i, &v, 2);
    } else {
        frame[i] = (uint8_t)v;
    }
}

inline float get(const Stream &s, const uint8_t *frame, size_t i) {
    float q;
    if (s.element_bytes == 2) {
        uint16_t u;
        std::memcpy(&u, frame + 2 * i, 2);
        q = u;
    } else {
        q = frame[i];
    }
    return (q - s.zero_point) * s.scale;
}

} // namespace turbo_hailo

#endif
