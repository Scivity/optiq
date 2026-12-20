// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <numeric>
#include <ostream>
#include <vector>

namespace optiq_drift {
struct sample {
    float relative = 0, radial = 0, perpendicular = 0, normalized = 0;
};

// sd=|q-v|^2, sx=|v|^2, sq=|q|^2, dot=v.(q-v), accumulated in FP64.
// The normalized diagnostic uses unit-gamma RMSNorm over the token's full stream width.
inline sample measure(double sd, double sx, double sq, double dot, size_t width, double eps) {
    if (sd == 0) return {};
    if (!(sx > 0)) {
        const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
        return sd > 0 ? sample{inf, nan, inf, inf} : sample{};
    }
    const double rel2 = sd / sx, radial = dot / sx;
    double norm2 = 1;
    if (sq > 0) {
        const double cosine = std::max(-1.0, std::min(1.0, (sx + dot) / std::sqrt(sx * sq)));
        const double amp = std::sqrt((sq / (sq / width + eps)) / (sx / (sx / width + eps)));
        norm2 = (amp - 1) * (amp - 1) + 2 * amp * (1 - cosine);
    }
    return {(float) std::sqrt(rel2), (float) radial, (float) std::sqrt(std::max(0.0, rel2 - radial * radial)),
            (float) std::sqrt(std::max(0.0, norm2))};
}

inline double quantile(std::vector<float> & v, double p) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    const size_t k = std::min(v.size() - 1, (size_t) (v.size() * p));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}
struct metric {
    size_t count = 0, first_count = 0, tail_count = 0, tail_first = 0, nonfinite = 0;
    double all999 = 0, all50 = 0, mean = 0, nonfirst999 = 0, first50 = 0, first95 = 0, firstmax = 0;
};

template<class Get>
inline metric summarize(const std::vector<sample> & values, size_t seq, Get get) {
    metric m;
    std::vector<size_t> order;
    std::vector<float> first, rest;
    order.reserve(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        const float x = get(values[i]);
        if (!std::isfinite(x)) ++m.nonfinite;
        if (std::isnan(x)) continue;
        order.push_back(i); m.mean += x;
        if (seq && i % seq == 0) first.push_back(x); else rest.push_back(x);
    }
    m.count = order.size(); m.first_count = first.size();
    if (!order.empty()) {
        const size_t k = std::min(order.size() - 1, (size_t) (order.size() * 0.999));
        std::nth_element(order.begin(), order.begin() + k, order.end(), [&](size_t a, size_t b) {
            const float x = get(values[a]), y = get(values[b]);
            return x == y ? a < b : x < y; // deterministic membership when the quantile boundary has ties
        });
        m.all999 = get(values[order[k]]); m.tail_count = order.size() - k;
        for (size_t i = k; i < order.size(); ++i) m.tail_first += seq && order[i] % seq == 0;
        m.mean /= order.size();
        const size_t mid = order.size() / 2;
        std::nth_element(order.begin(), order.begin() + mid, order.end(), [&](size_t a, size_t b) { return get(values[a]) < get(values[b]); });
        m.all50 = get(values[order[mid]]);
    }
    m.nonfirst999 = quantile(rest, 0.999);
    m.first50 = quantile(first, 0.5); m.first95 = quantile(first, 0.95); m.firstmax = quantile(first, 1);
    return m;
}
inline double tail_share(const metric & m) { return m.tail_count ? double(m.tail_first) / m.tail_count : 0; }
inline void number(std::ostream & out, double x) { if (std::isfinite(x)) out << x; else out << "null"; }
inline void write(std::ostream & out, const metric & m) {
    out << "{\"count\":" << m.count << ",\"first_count\":" << m.first_count << ",\"nonfinite\":" << m.nonfinite << ",\"p999_all\":";
    number(out, m.all999); out << ",\"p50_all\":"; number(out, m.all50); out << ",\"mean\":"; number(out, m.mean);
    out << ",\"p999_nonfirst\":"; number(out, m.nonfirst999);
    out << ",\"first_p50\":"; number(out, m.first50); out << ",\"first_p95\":"; number(out, m.first95);
    out << ",\"first_max\":"; number(out, m.firstmax);
    out << ",\"tail_count\":" << m.tail_count << ",\"tail_first_count\":" << m.tail_first << ",\"tail_first_share\":" << tail_share(m) << '}';
}
} // namespace optiq_drift
