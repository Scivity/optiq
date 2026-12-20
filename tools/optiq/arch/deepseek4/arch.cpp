// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// DeepSeek V4: multi-stream mHC, MLA, raw/CSA/HCA attention and an optional LID
// indexer. Compressor state is per layer: the full HC residual is the cut state.
// APE lookup tables and integer token->expert routing tables are not matmuls.
static const optiq_arch optiq_arch_deepseek4 = {
    { "deepseek4" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "hc_attn_fn" } },
        { { "attn_q_a", "attn_kv", "attn_compressor_kv", "attn_compressor_gate", "indexer.proj", "indexer_compressor_kv", "indexer_compressor_gate" } },
        { { "attn_q_b", "indexer.attn_q_b" } },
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
    },
    false, {}, { "attn_output_b" }, { "ffn_down" },
    { "attn_compressor_ape", "indexer_compressor_ape", "ffn_gate_tid2eid" },
};
