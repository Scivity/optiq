// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Nemotron-H: each layer is ONE Mamba2, attention or FFN block. Every full-width
// writer therefore closes the layer-input stream, not an attention/FFN midpoint.
// Native conv, SSM scales and grouped norm tensors are not matmul projections.
static const optiq_arch optiq_arch_nemotron_h = {
    { "nemotron_h" }, "nemotron_h_block_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "ssm_in", "attn_qkv", "attn_q", "attn_k", "attn_v", "ffn_gate_inp", "ffn_up", "ffn_latent_down", "ffn_up_shexp" } },
        { { "ssm_out", "attn_output", "ffn_down", "ffn_up_exps" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
        { { "ffn_latent_up" } },
    },
    false, {}, "", {}, false, {},
    { "ssm_out", "attn_output", "ffn_down", "ffn_down_exps", "ffn_latent_up" }, {},
    { "ssm_conv1d", "ssm_norm", "ssm_a", "ssm_d" }, false, true,
};
