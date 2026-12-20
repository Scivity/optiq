// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include "optiq-stage.h"

namespace optiq_reference {
inline uint16_t bf16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) return uint16_t((bits >> 16) | 0x40u);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return uint16_t(bits >> 16);
}

// A stored BF16 reference represents a rounding cell, not an exact FP32 value.
// When the actual input lies in that cell, do not invent a pull towards its
// centre. Comparing rounded encodings handles binade boundaries/subnormals too.
inline float within_reference_precision(float actual, uint16_t reference) {
    if ((reference & 0x7f80u) != 0x7f80u && bf16(actual) == reference) return actual;
    const uint32_t bits = uint32_t(reference) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Consume one FP32 reference snapshot before its pinned capture slot is reused.
// Subtract in FP32 before compression. Positional pairs can discard the reference;
// routed groups retain it to reconstruct outputs with the original routing.
// `parallel` runs fn(begin, end) over count.
template<class Parallel>
inline void append(optiq_dump & ref, const optiq_dump * quant, const float * values,
                   size_t offset, size_t count, size_t reserve, Parallel && parallel) {
    if (count > SIZE_MAX - offset) throw std::length_error("reference capture size overflow");
    const bool paired = quant && !quant->half && ref.C > 0 && quant->C >= ref.C &&
                        offset % ref.C == 0 && count % ref.C == 0 &&
                        offset / ref.C <= quant->X.size() / quant->C &&
                        count / ref.C <= quant->X.size() / quant->C - offset / ref.C && ref.delta.size() == offset;
    if (ref.delta_only && !paired) throw std::runtime_error("incomplete delta-only reference pairing");
    uint16_t * out = nullptr;
    if (!ref.delta_only) {
        if (ref.segmented_reference) {
            if (ref.C <= 0 || offset != ref.reference_values || offset % ref.C || count % ref.C || size_t(ref.C) > SIZE_MAX / ref.reference_segment_rows)
                throw std::length_error("segmented reference geometry");
            const size_t block = ref.reference_segment_rows * size_t(ref.C);
            const size_t end = offset + count;
            while (ref.reference_segments.size() < end / block + (end % block != 0)) {
                ref.reference_segments.emplace_back();
                ref.reference_segments.back().resize_uninitialized(block);
            }
            for (size_t i = 0; i < count;) {
                const size_t pos = offset + i, len = std::min(count - i, block - pos % block);
                uint16_t * dst = ref.reference_segments[pos / block].data() + pos % block;
                parallel(len, [&](size_t b, size_t e) { for (size_t j = b; j < e; ++j) dst[j] = bf16(values[i+j]); });
                i += len;
            }
            ref.reference_values = end;
        } else {
        ref.Xh.reserve(reserve);
        ref.Xh.resize_uninitialized(offset + count);
        out = ref.Xh.data() + offset;
        }
    }
    uint16_t * delta = nullptr;
    const float * q = nullptr;
    if (paired) {
        if (!offset) ref.delta.reserve(reserve);
        ref.delta.resize_uninitialized(offset + count);
        delta = ref.delta.data() + offset;
        q = quant->X.data() + (offset / ref.C) * quant->C;
    }
    parallel(count, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
            if (delta) {
                const size_t qi = quant->C == ref.C ? i : (i / ref.C) * quant->C + i % ref.C;
                delta[i] = bf16(q[qi] - values[i]);
            }
            if (out) out[i] = bf16(values[i]);
        }
    });
}
} // namespace optiq_reference
