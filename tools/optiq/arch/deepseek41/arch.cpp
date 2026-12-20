// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// DeepSeek V4.1: Engram, lagged mHC, shared compressed KV/top-k sources, grouped
// output LoRA, routed experts and an ungated shared expert. A capture replays the
// prefix: the HC pre-mix and sparse selections are additional inter-layer state.
static const optiq_arch optiq_arch_deepseek41 = {
    { "deepseek41" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "engram_kv" } },
        { { "engram_gate" } },
        { { "hc_attn_fn" } },
        { { "attn_q_a", "attn_kv", "attn_compressor_kv", "attn_compressor_gate", "indexer.proj" } },
        { { "attn_q_b", "indexer.attn_q_b", "indexer.attn_k" } },
        { { "attn_output_a" } },
        { { "attn_output_b" } },
        { { "hc_ffn_fn" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate_exps", "ffn_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
    },
    false, { "hc_attn_post" }, "hc_post",
    {
        { "attn_q_a", "attn_q_a_norm", optiq_norm_layout::channels },
        { "attn_kv", "attn_kv_a_norm", optiq_norm_layout::channels },
        { "indexer.attn_k", "indexer.k_norm", optiq_norm_layout::channels },
    },
    true,
    { { "engram_gate", "engram_gate_inp", 1 } },
    { "attn_output_b" }, { "ffn_down" },
};
