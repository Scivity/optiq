// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Mistral Large4: MLA, shared KV, shared DSA top-k, LeRoPE and SSMax. Indexer
// Q/K LayerNorm and SSMax are not per-head RMSNorm consumers of their projections.
static const optiq_arch optiq_arch_mistral_large4 = {
    { "mistral-large4" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "attn_q", "attn_kv_a_mqa", "indexer.attn_q_b", "indexer.attn_k", "indexer.proj" } },
        { { "attn_k_b" } },
        { { "attn_v_b" } },
        { { "attn_output" } },
        { { "ffn_gate_inp" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
    },
    false, { "ffn_inp" }, "", {}, true,
};
