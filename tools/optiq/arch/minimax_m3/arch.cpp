// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// MiniMax M3: dense and MSA block-sparse attention, learned index Q/K branches,
// dense leading FFN layers, and routed+shared MoE. MSA selection is layer-local.
static const optiq_arch optiq_arch_minimax_m3 = {
    { "minimax-m3" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "attn_qkv", "attn_q", "attn_k", "attn_v", "indexer.q_proj", "indexer.k_proj" } },
        { { "attn_output" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
    },
    false, { "ffn_inp" }, "",
    {
        { "attn_q", "attn_q_norm", optiq_norm_layout::query },
        { "attn_k", "attn_k_norm", optiq_norm_layout::key },
        { "attn_qkv", "attn_q_norm", optiq_norm_layout::qkv_qk },
        { "indexer.q_proj", "indexer.q_norm", optiq_norm_layout::headwise },
        { "indexer.k_proj", "indexer.k_norm", optiq_norm_layout::headwise },
    },
};
