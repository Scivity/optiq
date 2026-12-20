// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

// Layer range of the OptiQ tools. QS_START / QS_STOP cut the graph to the layers [first, last]: the layers below `first`
// are not built, the stream that enters `first` is a node named "optiq_in" that the tool overwrites from its eval callback,
// and the graph ends with the output of layer `last` (no output norm, no head). With the variables unset nothing changes.
//
// in a graph builder:
//
//     const optiq_cut cut = optiq_cut::from_env();
//     inpL = cut.enter(ctx0, inpL);                         // after the embedding
//     for (int il = cut.first; il < cut.end(n_layer); ++il) { ... }
//     if (cut.leave(gf, res, inpL)) { return; }             // after the loop

#include "ggml.h"
#include "llama-graph.h"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

struct optiq_cut {
    int first = 0;
    int last  = -1;           // < 0: the whole graph

    static optiq_cut from_env() {
        optiq_cut c;
        const char * a = getenv("QS_START");
        const char * b = getenv("QS_STOP");
        c.first = a ? atoi(a) : 0;
        c.last  = b ? atoi(b) : -1;
        return c;
    }

    bool active() const { return last >= 0; }

    // the cache slot of a layer whose weights are those of layer `il_weights` (a slot of a later loop pass has the weights of its
    // physical layer) is one the cut builds: the cache of a cut context holds those only (no cut: every one)
    bool builds(int il_weights) const { return !active() || (il_weights >= first && il_weights <= last); }

    // Observe the actual residual contribution before scatter. For mHC this
    // is comb*residual, not the layer-entry stream. Keep this diagnostic
    // branch separate so observing it never renames a writer matmul.
    template<class Callback>
    ggml_tensor * observe_hc(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * output,
                            ggml_tensor * residual, ggml_tensor * comb, int il, Callback && cb) const {
        if (!active() || il < 0) return output;
        output = ggml_scale(ctx, output, 1.0f);
        cb(output, "hc_block_out", il);
        ggml_tensor * base = nullptr;
        if (comb) {
            const int64_t width = residual->ne[0], hc = residual->ne[1], tokens = residual->ne[2];
            for (int64_t dst = 0; dst < hc; ++dst) {
                ggml_tensor * mixed = nullptr;
                for (int64_t src = 0; src < hc; ++src) {
                    auto * stream = ggml_view_2d(ctx, residual, width, tokens, residual->nb[2], src * residual->nb[1]);
                    auto * weight = ggml_view_2d(ctx, comb, 1, tokens, comb->nb[2], dst * comb->nb[0] + src * comb->nb[1]);
                    auto * term = ggml_mul(ctx, stream, weight);
                    mixed = mixed ? ggml_add(ctx, mixed, term) : term;
                }
                mixed = ggml_reshape_3d(ctx, mixed, width, 1, tokens);
                base = base ? ggml_concat(ctx, base, mixed, 1) : mixed;
            }
        } else base = ggml_scale(ctx, residual, 1.0f);
        cb(base, "hc_residual", il);
        ggml_build_forward_expand(graph, base);
        return output;
    }

    int end(int n_layer) const { return last >= 0 ? std::min(n_layer, last + 1) : n_layer; }

    // the stream entering layer `first`: a node of its own for the tool to write into (or, at layer 0, to read the embeddings from)
    ggml_tensor * enter(ggml_context * ctx, ggml_tensor * cur) const {
        if (first <= 0 && !active()) {
            return cur;
        }
        cur = ggml_scale(ctx, cur, 1.0f);
        ggml_set_name(cur, "optiq_in");
        return cur;
    }

    // models whose state between layers is a stream and the inputs of the block starts (attention residuals over blocks):
    // `blocks` gets the input of layer 0 (the embedding, `emb`) and, as nodes named "optiq_blk<j>" for the tool to overwrite,
    // the inputs of layers j * block_size < first; call it with the embedding before enter()
    void enter_blocks(ggml_context * ctx, ggml_tensor * emb, std::vector<ggml_tensor *> & blocks, int block_size) const {
        if (first <= 0 || block_size <= 0) {
            return;
        }
        blocks.push_back(emb);
        for (int j = 1; j * block_size < first; ++j) {
            ggml_tensor * b = ggml_scale(ctx, emb, 1.0f);
            ggml_set_name(b, ("optiq_blk" + std::to_string(j)).c_str());
            blocks.push_back(b);
        }
    }

    // ends the graph at the output of the last built layer; true when it did
    bool leave(ggml_cgraph * gf, llm_graph_result * res, ggml_tensor * cur) const {
        if (!active()) {
            return false;
        }
        ggml_build_forward_expand(gf, cur);
        res->t_embd   = nullptr;
        res->t_logits = nullptr;
        return true;
    }
};
