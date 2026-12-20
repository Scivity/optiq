// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Muse Glimmer: normalized embeddings, Q/K norm, attention gate, dense SwiGLU
// and post-projection RMS norms with epsilon=1e-8. Residual distance cannot be
// added in pre-norm output units, so these writers use normalized-ray pull only.
static const optiq_arch optiq_arch_muse_glimmer = {
    { "muse-glimmer" }, "l_out", "optiq_in", "", "",
    {
        { { "attn_qkv", "attn_q", "attn_k", "attn_v", "attn_gate" } },
        { { "attn_output" } },
        { { "ffn_gate", "ffn_up" } },
        { { "ffn_down" } },
    },
    false, { "ffn_inp" }, "",
    {
        { "attn_q", "attn_q_norm", optiq_norm_layout::query },
        { "attn_k", "attn_k_norm", optiq_norm_layout::key },
        { "attn_qkv", "attn_q_norm", optiq_norm_layout::qkv_qk },
        { "attn_output", "attn_post_norm", optiq_norm_layout::channels, 1e-8f },
        { "ffn_down", "ffn_post_norm", optiq_norm_layout::channels, 1e-8f },
    },
    false, {}, {}, {},
};
