// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <limits>
#include <vector>
#include "optiq-storage.h"

// BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K).
// A writer whose output reaches the residual through a causal convolution with a residual tap,
//   y_t = (x_t + sum_k h_k x_{t-k}) / sqrt(K + 1)   (zero state before the sequence),
// so the error of the stream after the block is r = d + H e, and the writer is fitted to take back d in its own
// units: S = diag(H^T H)^-1 H^T d (the off-diagonal of H^T H, the pairs of taps that share an input, is dropped).
// H^T d at s is sum_k a_k d_{s+k}, a forward-looking window: it is the ggml convolution itself, run on the drift
// padded with K - 1 zeros before (what ggml_ssm_conv takes as the state) and after (so the window of the last tokens
// stays inside) every sequence, with the taps read as ggml reads them: c[i] multiplies the oldest element of the window.
// In the tensor of the model {K, channels} c[0] is the weight of x_{t-K+1} and c[K-1] that of x_t; a_k is the weight of
// x_{t-k} with the residual tap added at k = 0, so the kernel of the adjoint is reverse(c) with 1 added at its first
// element, all over sqrt(K + 1). The energy of column s is sum_k a_k^2 over the k < min(K, n_t - s): it shrinks at the
// END of a sequence, not at its start (a zero initial state makes the first outputs read fewer inputs, but the error of
// input s reaches every later output). One graph per writer, on whatever backend runs it.
// END mathematical exposition.
namespace optiq_conv {
struct fold {
    ggml_backend_t backend;
    size_t budget = size_t(256) << 20;   // the bytes one group of sequences may take on a side (host and device alike)
    // drift: [T][R] bf16, token rows (T a multiple of seq); taps: [R][K] as the model holds them (c[0] the oldest tap);
    // out: [T][R] bf16. Returns false when the shapes do not agree or the backend fails.
    // The sequences do not depend on each other: the fold runs a group of whole sequences at a time, and the graph and its
    // buffers are made for one group (a few buffers of seq * R floats each, on the host and on the device, whatever the
    // size of the sample set)
    bool operator()(const uint16_t * drift, const float * taps, int64_t R, int64_t K, int64_t seq, int64_t T, uint16_t * out) const {
        if (!backend || R <= 0 || K <= 0 || seq <= 0 || T <= 0 || T % seq) return false;
        const int64_t nseq = T / seq;
        // Device tensors: sx (seq+2*(K-1)), conv (seq+K-1), div (seq),
        // plus shared kernel and energy. Views do not allocate data.
        const size_t fixed = size_t(R) * (size_t(K) + size_t(seq)) * sizeof(float);
        const size_t per_seq = size_t(R) * (3 * size_t(seq) + 3 * size_t(K - 1)) * sizeof(float);
        const size_t room = budget > fixed ? budget - fixed : 0;
        if (room < per_seq) return false;
        int64_t group = std::min<int64_t>(nseq, int64_t(room / per_seq));
        // Reserve all host payloads together. Keep the claim pending across OS samples:
        // windows and contexts are allocated and freed repeatedly, not materialized at admission.
        const size_t context_bytes = 6 * ggml_tensor_overhead() + ggml_graph_overhead();
        const size_t window_per_seq = size_t(R) * (size_t(seq) + 2 * size_t(K - 1)) * sizeof(float);
        struct reservation {
            size_t bytes = 0;
            ~reservation() noexcept { if (bytes) optiq_storage_detail::finish_claim(bytes, false); }
        } host;
        while (group > 0) {
            const size_t bytes = fixed + context_bytes + size_t(group) * window_per_seq;
            if (optiq_storage_detail::claim_evicting(bytes)) {
                host.bytes = bytes;
                break;
            }
            group /= 2;
        }
        if (!group) return false;
        // the kernel of the adjoint, per channel: a_k = (h_k + [k = 0]) / sqrt(K + 1), h_k the weight of x_{t-k} = c[K-1-k]
        std::vector<float> kernel((size_t) (K * R)), energy((size_t) (R * seq));   // energy[r + t * R]: the [R, seq, 1] tensor
        const double scale = 1.0 / std::sqrt(double(K) + 1.0);
        double min_energy = std::numeric_limits<double>::infinity();
        double max_gain = 0;
        for (int64_t r = 0; r < R; ++r) {
            for (int64_t k = 0; k < K; ++k) kernel[k + r * K] = float(scale * (double(taps[r * K + (K - 1 - k)]) + (k == 0 ? 1.0 : 0.0)));
            for (int64_t t = 0; t < seq; ++t) {                 // energy of column t: the outputs t .. min(seq, t+K)-1
                double en = 0;
                for (int64_t k = 0; k < K && t + k < seq; ++k) { const double a = kernel[k + r * K]; en += a * a; }
                if (!std::isfinite(en) || (en > 0 && float(en) == 0)) return false;
                if (en > 0) { min_energy = std::min(min_energy, en); max_gain = std::max(max_gain, 1.0 / std::sqrt(en)); }
                energy[r + t * R] = float(en > 0 ? en : 1.0);   // a column with no energy (none: K >= 1) would divide by zero
            }
        }
        std::fprintf(stderr, "conv fold: min positive column energy %.6g, max column gain %.6g\n", min_energy, max_gain);
        for (int64_t g0 = 0; g0 < nseq; g0 += group) {
            const int64_t ns = std::min(group, nseq - g0), n = seq + 2 * (K - 1);
            // the window of every sequence of the group: K - 1 zeros, the drift widened from bf16, K - 1 zeros; the
            // convolution reads row t of its output from d_{t-K+1 .. t}, so the row K-1+t of the raw output is the adjoint at t
            std::vector<float> window((size_t) (n * R * ns), 0.0f);   // [n, R, ns]: element (i, r, s) at i + r * n + s * n * R
            for (int64_t s = 0; s < ns; ++s) for (int64_t t = 0; t < seq; ++t) for (int64_t r = 0; r < R; ++r)
                window[(size_t) (K - 1 + t) + r * n + s * n * R] = bf16_to_f32(drift[((size_t) (g0 + s) * seq + t) * R + r]);

            ggml_init_params ip{context_bytes, nullptr, true}; // metadata only; covered by host reservation
            ggml_context * ctx = ggml_init(ip);
            if (!ctx) return false;
            struct guard { ggml_context * c; ~guard() { ggml_free(c); } } g{ctx};
            auto * sx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, R, ns);
            auto * c  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, R);
            auto * e  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, R, seq, 1);    // the energy of column t of channel r, broadcast over the sequences
            auto * conv = ggml_ssm_conv(ctx, sx, c);                          // [R, seq + K - 1, ns]
            auto * adj = ggml_view_3d(ctx, conv, R, seq, ns, conv->nb[1], conv->nb[2], (K - 1) * conv->nb[1]);   // skip the K-1 rows that read the leading zeros
            auto * div = ggml_div(ctx, adj, e);
            auto * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, div);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);   // every tensor of the context, on the backend
            if (!buf) return false;
            struct buf_guard { ggml_backend_buffer_t b; ~buf_guard() { ggml_backend_buffer_free(b); } } bg{buf};
            ggml_backend_tensor_set(sx, window.data(), 0, window.size() * sizeof(float));
            ggml_backend_tensor_set(c, kernel.data(), 0, kernel.size() * sizeof(float));
            ggml_backend_tensor_set(e, energy.data(), 0, energy.size() * sizeof(float));
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
            // sx has already been uploaded; reuse its host staging allocation for div.
            window.resize((size_t) (R * seq * ns));
            ggml_backend_tensor_get(div, window.data(), 0, window.size() * sizeof(float));
            for (int64_t s = 0; s < ns; ++s) for (int64_t t = 0; t < seq; ++t) for (int64_t r = 0; r < R; ++r)
                { const float value = window[(size_t) r + t * R + s * R * seq];
                  if (!std::isfinite(value)) return false;
                  const uint16_t h = f32_to_bf16(value);
                  if (!std::isfinite(bf16_to_f32(h))) return false;
                  out[((size_t) (g0 + s) * seq + t) * R + r] = h; }
        }
        return true;
    }
    static float bf16_to_f32(uint16_t h) { const uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }
    static uint16_t f32_to_bf16(float f) {
        uint32_t bits; std::memcpy(&bits, &f, sizeof(bits));
        if ((bits & 0x7fffffffu) > 0x7f800000u) return uint16_t((bits >> 16) | 0x40u);
        bits += 0x7fffu + ((bits >> 16) & 1u);
        return uint16_t(bits >> 16);
    }
};
} // namespace optiq_conv
