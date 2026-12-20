// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// HY-V4 Flash: Engram, iHC, gated MLA, pooled sparse indexer and latent routed
// experts. Routed-down is fitted in latent space; routed-up is a later stage,
// and a differently sized shared expert is handled by the group's plain fallback.
static const optiq_arch optiq_arch_hy_v4_flash = {
    { "hy_v4_flash" }, "l_out", "optiq_in", "ffn_moe_weighted", "",
    {
        { { "engram_kv" } },
        { { "engram_gate" } },
        { { "hc_attn_fn" } },
        { { "attn_q_a", "attn_kv_a_mqa", "attn_gate", "indexer.attn_k", "indexer.proj" } },
        { { "attn_q_b", "indexer.attn_q_b", "indexer_compressor_value", "indexer_compressor_gate" } },
        { { "attn_k_b" } },
        { { "attn_v_b" } },
        { { "attn_output" } },
        { { "hc_ffn_fn" } },
        { { "ffn_gate_inp", "ffn_routed_down" } },
        { { "ffn_gate", "ffn_up", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_shexp", "ffn_up_shexp" } },
        { { "ffn_down" } },
        { { "ffn_down_exps", "ffn_down_shexp" }, true },
        { { "ffn_routed_up" } },
    },
    false, { "hc_attn_out" }, "hc_post_gate",
    {
        { "attn_q_a", "attn_q_a_norm", optiq_norm_layout::channels },
        { "indexer.attn_k", "indexer.k_norm", optiq_norm_layout::channels },
    },
    true, { { "engram_gate", "engram_gate_inp", 1 } },
    { "attn_output" }, { "ffn_down", "ffn_routed_up", "ffn_down_shexp" },
    { "engram_kv_b", "engram_lookup_norm", "engram_hc_scale", "indexer_compressor_ape" },
};
