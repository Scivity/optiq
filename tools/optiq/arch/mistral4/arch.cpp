// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Mistral4 delegates to the DeepSeek2 MLA graph. Both absorbed K/V matrix banks
// and the explicit KV-up path are covered, as are fused and separate expert gates.
static const optiq_arch optiq_arch_mistral4 = {
    { "mistral4", "deepseek2" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "attn_q_a", "attn_q", "attn_kv_a_mqa" } },
        { { "attn_q_b", "attn_kv_b" } },
        { { "attn_k_b" } },
        { { "attn_v_b" } },
        { { "attn_output" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
    },
    false, { "ffn_inp" }, "",
    { { "attn_q_a", "attn_q_a_norm", optiq_norm_layout::channels } },
};
