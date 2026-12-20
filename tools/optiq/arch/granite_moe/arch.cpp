// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Granite MoE uses the Granite graph, including optional shared experts and
// residual scaling. Stream pull is converted back to raw projection units.
static const optiq_arch optiq_arch_granite_moe = {
    { "granitemoe" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "attn_qkv", "attn_q", "attn_k", "attn_v" } },
        { { "attn_output" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
    },
    false, { "ffn_inp" }, "", {}, false, {}, { "attn_output" }, { "ffn_down" }, {}, true,
};
