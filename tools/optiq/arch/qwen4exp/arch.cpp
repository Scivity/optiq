// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// qwen4exp (Qwen3.8 / Qwen4 series): HC hybrid of gated delta net and attention, optional PLE, dense or gated-shared MoE FFN
//
// the residual stream is hc streams wide and enters through hc_init; the hc_* weights are the mixers around each block
// (fused or separate HC down/inject feed HC up, so they are separate stages).
// PLE runs before attention; router logits must be fitted before expert inputs.
static const optiq_arch optiq_arch_qwen4exp = {
    { "qwen4exp" },
    "l_last",
    "hc_init",
    "ffn_moe_weighted",
    "shared_expert_gate_sigmoid",
    {
        { { "ple_key", "ple_value" } },
        { { "hc_attn_down_inject", "hc_attn_down", "hc_attn_inject" } },
        { { "hc_attn_up" } },
        { { "attn_qkv_gate", "attn_qkv", "attn_gate", "attn_q", "attn_k", "attn_v", "ssm_beta_alpha", "ssm_beta", "ssm_alpha", "indexer.q_proj", "indexer.k_proj" } },
        { { "ssm_out", "attn_output" } },
        { { "hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject" } },
        { { "hc_ffn_up" } },
        { { "ffn_gate_inp", "ffn_gate_inp_shexp" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
    },
    false,
    { "hc_combine" },                    // the first of the two per layer: the streams after the attention block
    "hc_post_w",
    {
        { "attn_q", "attn_q_norm", optiq_norm_layout::query_gate },
        { "attn_k", "attn_k_norm", optiq_norm_layout::key },
        { "indexer.q_proj", "indexer.q_norm", optiq_norm_layout::headwise },
        { "indexer.k_proj", "indexer.k_norm", optiq_norm_layout::headwise },
        { "ple_key", "ple_norm_key", optiq_norm_layout::headwise },
    },
    false, {}, { "attn_output", "ssm_out" }, { "ffn_down" },
    { "hc_attn_norm", "hc_ffn_norm", "ssm_conv1d", "ssm_a", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d" },
};
