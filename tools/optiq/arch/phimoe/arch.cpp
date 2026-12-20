// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Phimoe instantiates Phi3's full/SWA graph with routed SwiGLU experts. Its
// affine norms and attention biases are fixed graph parameters, not projections.
static const optiq_arch optiq_arch_phimoe = {
    { "phimoe" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "attn_qkv", "attn_q", "attn_k", "attn_v" } },
        { { "attn_output" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate_exps", "ffn_up_exps" } },
        { { "ffn_down_exps" }, true },
    },
    false, { "ffn_inp" },
};
