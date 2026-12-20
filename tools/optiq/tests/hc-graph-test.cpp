// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "models/optiq-cut.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

static void check(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }

static void run(int64_t hc, bool mixing, bool fused, bool active) {
    ggml_context * ctx = ggml_init({size_t(4) << 20, nullptr, false});
    check(ctx != nullptr, "context allocation failed");
    struct cleanup { ggml_context * p; ~cleanup() { ggml_free(p); } } guard{ctx};
    constexpr int64_t width = 2, tokens = 3;
    auto * graph = ggml_new_graph(ctx);
    auto * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, width);
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
    auto * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, hc, tokens);
    auto * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, tokens);
    auto * comb = mixing ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, tokens) : nullptr;
    for (int i = 0; i < width * width; ++i) ((float *) weight->data)[i] = 0.1f * (i + 1);
    for (int i = 0; i < width * tokens; ++i) ((float *) input->data)[i] = float(i - 2);
    for (int i = 0; i < width * hc * tokens; ++i) ((float *) residual->data)[i] = float(i + 1);
    for (int i = 0; i < hc * tokens; ++i) ((float *) post->data)[i] = 0.15f * (i + 1);
    if (comb) for (int i = 0; i < hc * hc * tokens; ++i) ((float *) comb->data)[i] = 0.03f * (i + 1);
    auto * writer = ggml_mul_mat(ctx, weight, input);
    ggml_set_name(writer, "writer");
    ggml_tensor * base = nullptr, * snapshot = nullptr;
    optiq_cut cut; cut.last = active ? 0 : -1;
    auto * output = cut.observe_hc(ctx, graph, writer, residual, comb, 0,
        [&](ggml_tensor * tensor, const char * name, int il) {
            check(il == 0, "wrong observer layer");
            if (!std::strcmp(name, "hc_residual")) base = tensor;
            else if (!std::strcmp(name, "hc_block_out")) snapshot = tensor;
            else check(false, "unexpected observer node");
            ggml_set_name(tensor, name);
        });
    check(!std::strcmp(writer->name, "writer") && writer->op == GGML_OP_MUL_MAT, "observer renamed/replaced writer matmul");
    check(active ? output != writer && snapshot == output && base : output == writer && !snapshot && !base, "inactive graph changed or active observation missing");
    if (fused) {
        output = ggml_dsv4_hc_post(ctx, output, residual, post, comb);
    }
    ggml_build_forward_expand(graph, output);
    check(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS, "CPU graph failed");
    if (!active) return;
    for (int64_t t = 0; t < tokens; ++t) for (int64_t dst = 0; dst < hc; ++dst) for (int64_t r = 0; r < width; ++r) {
        float expected = ((float *) residual->data)[r + width * (dst + hc * t)];
        if (comb) {
            expected = 0;
            for (int64_t src = 0; src < hc; ++src)
                expected += ((float *) residual->data)[r + width * (src + hc * t)] * ((float *) comb->data)[dst + hc * (src + hc * t)];
        }
        const int64_t i = r + width * (dst + hc * t);
        check(std::fabs(((float *) base->data)[i] - expected) < 1e-4f, "residual combination layout/transpose error");
        if (fused) {
            expected += ((float *) snapshot->data)[r + width * t] * ((float *) post->data)[dst + hc * t];
            check(std::fabs(((float *) output->data)[i] - expected) < 2e-4f, "observed base does not match fused HC residual");
        }
    }
}

int main() {
    try {
        for (int64_t hc : {int64_t(1), int64_t(3)})
            for (bool mixing : {false, true}) for (bool fused : {false, true}) for (bool active : {false, true}) run(hc, mixing, fused, active);
        puts("HC graphs: identity/mHC bases, asymmetric comb, fused scatter, one/multiple streams, writer identity and inactive graphs OK");
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}