// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// GLM5-Next: KDA with separate Q/K/V convs and two-stage F/G gates, nope MLA
// with grouped K/V up-projections, k-pool DSA and mHC. Indexer selections can be
// reused by subsequent layers, so replay the prefix instead of dropping prev_sel.
static const optiq_arch optiq_arch_glm5_next = {
    { "glm5-next" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "hc_attn_fn" } },
        { { "attn_qkv", "attn_q", "attn_k", "attn_v", "ssm_f_a", "ssm_g_a", "ssm_beta", "attn_q_a", "attn_kv_a_mqa", "indexer.attn_k", "indexer_compressor_gate", "indexer.proj" } },
        { { "ssm_f_b", "ssm_g_b", "attn_q_b", "indexer.attn_q_b" } },
        { { "attn_k_b" } },
        { { "attn_v_b" } },
        { { "attn_output" } },
        { { "hc_ffn_fn" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
    },
    false, { "hc_attn_post" }, "hc_post",
    {
        { "attn_q_a", "attn_q_a_norm", optiq_norm_layout::channels },
        { "attn_kv_a_mqa", "attn_kv_a_norm", optiq_norm_layout::channels },
    },
    true, {}, { "attn_output" }, { "ffn_down" },
    { "ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v", "indexer_compressor_ape" },
};
