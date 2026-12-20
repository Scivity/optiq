// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include <cstdint>

namespace optiq_residual {
// Minimize sum_s (d_s + wq_s D + (wq_s-wv_s)y)^2 over D.
struct scatter {
    const float * weights;
    int64_t streams;
    double inv = 0, mismatch = 0;
    scatter(const float * quant, const float * reference, int64_t count) : weights(quant), streams(count) {
        double norm = 0;
        for (int64_t s = 0; s < count; ++s) {
            norm += double(quant[s]) * quant[s];
            mismatch += double(quant[s]) * (double(quant[s]) - reference[s]);
        }
        if (norm > 0) inv = 1.0 / norm;
    }
    template<class Get> float correction(Get && drift, float output) const {
        double acc = mismatch * output;
        for (int64_t s = 0; s < streams; ++s) acc += double(weights[s]) * drift(s);
        return (float) (acc * inv);
    }
};
} // namespace optiq_residual
