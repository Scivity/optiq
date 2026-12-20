// OptiQ fork modifications by Ivan K, copyright 2026.
// Ivan K's modifications are licensed under LicenseRef-MITNC-1.0.
// Upstream material retains its existing license. See the repository LICENSING.md.

#include "models.h"
#include "optiq-cut.h"

int llama_model_inkling2_loop::layer_phys(int il) const {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !gate_rank || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block || core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                core_start, core_end, block, n_passes, gate_rank, n_phys));
    }
    const size_t n_slot = n_phys + (size_t) (n_passes - 1)*(core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, TENSOR_NO_SCALE);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }
}

void llama_model_inkling2_loop::post_arch_tensors(llama_model_loader &) {
    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama_model_inkling2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;
    const optiq_cut cut = optiq_cut::from_env();
    cut_first = cut.first; cut_last = cut.last;

    auto * cur = build_inputs();
    std::vector<ggml_tensor *> blocks;
    cut.enter_blocks(ctx0, cur, blocks, (int) hparams.attn_res_block_size);
    cur = cut.enter(ctx0, cur);

    // DSpark target features are indexed by layer visit, not by cache slot
    int visit = 0;

    // OptiQ cuts the graph in one of three ways, by the physical layer QS_START names (QS_STOP):
    //  - a prelude layer or a suffix layer: that layer, as in the plain Inkling2 graph (for a suffix layer the prelude and
    //    the core are not built: the stream the tool injects is the output of the core, the block starts are injected);
    //  - a core layer: the layers below the core are not built, the stream that enters it (the prelude output) is injected,
    //    every pass is built, and the graph ends after the last pass (the output of its last visit, not of the first
    //    appearance of the last layer). The bank of a pass is a node of this graph: the tool injects nothing between passes.
    // The execution visit indexes t_layer_inp, the cache slot the KV and conv state: they are not the same index.
    const bool tool = cut.active();
    const bool core = tool && cut.first >= start && cut.first < end;
    const bool suffix = tool && cut.first >= end;
    // the prelude layers a cut builds: from its first to its last (none when the cut starts at or above the core)
    const int prelude_from = tool ? std::min(cut.first, start) : 0;
    const int prelude_to = tool ? std::min(cut.last, start - 1) : start - 1;
    if (core || suffix) {
        // the visits of the layers not built exist in the result: their inputs are the injected stream. Below a suffix layer
        // they are the prelude and every pass of the core, so the layers after the core keep their visit index
        const int skipped = core ? start : n_layer - (m.n_phys - end);
        for (int v = 0; v < skipped; ++v) res->t_layer_inp[visit++] = cur;
    }
    for (int il = prelude_from; il <= prelude_to; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }
    if (tool && cut.last < start && cut.leave(gf, res, cur)) {
        return;                                               // a prelude layer alone: nothing of the core is built
    }

    // every pass starts from the prelude output
    auto * prelude = cur;
    const auto prelude_blocks = blocks;
    // a suffix layer: the block starts below the cut (those of the core's last pass too) are the tool's further inputs,
    // optiq_blk<j>, which enter_blocks made
    for (uint32_t pass = 0; !suffix && pass < m.n_passes; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
            res->t_layer_inp[visit++] = cur;
            if (pass == 0) {
                cur = build_layer(il, ip, cur, blocks);
                continue;
            }
            const auto & loop = m.loop_layers[ip - start];
            cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query), &loop);
        }
    }
    if (core) {
        // OptiQ: the state the core leaves, for the carry of the layers after it: the whole block vector of the last pass
        // and the output of its last visit (l_out of the last layer is its first pass: not what the suffix reads)
        for (size_t j = 1; j < blocks.size(); ++j) {
            if (j * size_t(hparams.attn_res_block_size) <= size_t(start)) continue;
            auto * obs = ggml_scale(ctx0, blocks[j], 1.0f);
            ggml_set_name(obs, ("optiq_export_blk" + std::to_string(j)).c_str());
            ggml_build_forward_expand(gf, obs);
        }
        auto * obs = ggml_scale(ctx0, cur, 1.0f);
        ggml_set_name(obs, "optiq_export_out");
        ggml_build_forward_expand(gf, obs);
        if (cut.leave(gf, res, cur)) {
            return;
        }
    }

    for (int il = end; il < m.n_phys; ++il) {
        res->t_layer_inp[visit++] = cur;
        if (suffix && il < cut.first) continue;            // built no further: the slots exist, the tool injects their inputs
        cur = build_layer(il, il, cur, blocks);
        if (suffix && cut.leave(gf, res, cur)) {
            return;
        }
    }
    GGML_ASSERT(visit == n_layer);
    build_output(cur, blocks);
}
