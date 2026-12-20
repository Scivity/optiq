// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include <cmath>
#include "optiq-stage.h"
#include "../arch/arch.h"

// Build geometry only when the tensor shape agrees with the declared graph layout.
// Every group is complete; groups that feed a gate or an unnormalized V retain the
// ordinary output target. Metadata is per weight, never per shared activation dump.
inline optiq_pull_geometry optiq_normalized_geometry(optiq_norm_layout layout, int64_t rows,
                                                       int64_t head, int64_t nq, int64_t nkv, float eps) {
    if (rows <= 0 || head <= 0 || head > INT_MAX || rows % head ||
        (layout != optiq_norm_layout::channels && (nq <= 0 || nkv <= 0)) ||
        !std::isfinite(eps) || eps < 0) return {};
    const int64_t groups = rows / head;
    bool query_gate = false, qk_only = false;
    switch (layout) {
        case optiq_norm_layout::channels: if (groups != 1) return {}; break;
        case optiq_norm_layout::headwise: break;
        case optiq_norm_layout::query: if (groups != nq) return {}; break;
        case optiq_norm_layout::query_gate:
            if (groups == 2 * nq) query_gate = true;
            else if (groups != nq) return {};
            break;
        case optiq_norm_layout::key:
        case optiq_norm_layout::value: if (groups != nkv) return {}; break;
        case optiq_norm_layout::qkv_qk:
        case optiq_norm_layout::qkv_all:
            if (groups != nq + 2 * nkv) return {};
            qk_only = layout == optiq_norm_layout::qkv_qk;
            break;
    }
    optiq_pull_geometry result{(int) head, eps, {}};
    if (query_gate || qk_only) {
        result.groups.resize((size_t) groups);
        for (int64_t i = 0; i < groups; ++i) result.groups[i] = query_gate ? i % 2 == 0 : i < nq + nkv;
    }
    return result;
}
