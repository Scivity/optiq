// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

// Nemotron (non-hybrid): sequential LayerNorm attention and squared-ReLU FFN.
// LayerNorm is applied to inputs; there is no output RMSNorm/ray correction.
static const optiq_arch optiq_arch_nemotron = {
    { "nemotron" }, "l_out", "optiq_in", "", "",
    {
        { { "attn_qkv", "attn_q", "attn_k", "attn_v" } },
        { { "attn_output" } },
        { { "ffn_up" } },
        { { "ffn_down" } },
    },
    false, { "ffn_inp" },
};
