// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include "ggml.h"
#include <cstring>
#include <stdexcept>
#include <vector>

// Canonical input rows are token-major, matrix-group-minor. For a batched
// MUL_MAT, dimensions 2/3 select weight groups and their broadcast repetitions;
// a routed MUL_MAT_ID keeps its separately captured expert ids.
struct optiq_capture_layout {
    int64_t ne[4], groups2, groups3;
    size_t nb[4];
    ggml_type type;
    bool direct;
    optiq_capture_layout(const ggml_tensor & a, int64_t g2 = 1, int64_t g3 = 1) : groups2(g2), groups3(g3), type(a.type), direct(g2 == 1 && g3 == 1 && a.type == GGML_TYPE_F32 && ggml_is_contiguous(&a)) {
        for (int i = 0; i < 4; ++i) { ne[i] = a.ne[i]; nb[i] = a.nb[i]; }
        if (g2 <= 0 || g3 <= 0 || ne[0] <= 0 || ne[1] <= 0 || ne[2] % g2 || ne[3] % g3 ||
            (type != GGML_TYPE_F32 && !ggml_get_type_traits(type)->to_float))
            throw std::runtime_error("unsupported matmul input layout");
    }
    int64_t groups() const { return groups2 * groups3; }
    int64_t rows() const { return ne[1] * ne[2] * ne[3]; }
    int64_t tokens() const { return rows() / groups(); }
    size_t elements() const { return (size_t) rows() * ne[0]; }
    void pack(float * out, const void * raw, size_t begin, size_t end) const {
        const int64_t repeat2 = ne[2] / groups2, repeat3 = ne[3] / groups3;
        const int64_t block = ggml_blck_size(type);
        const size_t bytes = ggml_type_size(type), row_bytes = ggml_row_size(type, ne[0]);
        std::vector<uint8_t> scratch(nb[0] == bytes ? 0 : row_bytes);
        for (size_t row = begin; row < end; ++row) {
            const int64_t token = row / groups(), group = row % groups();
            const int64_t i1 = token % ne[1], rest = token / ne[1];
            const int64_t i2 = (group % groups2) * repeat2 + rest % repeat2;
            const int64_t i3 = (group / groups2) * repeat3 + rest / repeat2;
            const uint8_t * src = static_cast<const uint8_t *>(raw) + i1 * nb[1] + i2 * nb[2] + i3 * nb[3];
            if (!scratch.empty()) {
                for (int64_t j = 0; j < ne[0] / block; ++j) std::memcpy(scratch.data() + j * bytes, src + j * nb[0], bytes);
                src = scratch.data();
            }
            float * dst = out + row * ne[0];
            if (type == GGML_TYPE_F32) std::memcpy(dst, src, row_bytes);
            else ggml_get_type_traits(type)->to_float(src, dst, ne[0]);
        }
    }
};
